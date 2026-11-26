"""Phase E: Segmentation Investigation, Audit, Visual Overlays, and Controlled Improvement.

Audits mask encoding, polygon parsing, empty-mask handling, geometric sync,
resizing foreground loss, foreground/background imbalance, SoftDiceLoss,
BatchNorm2d(batch_size=1) collapse, binary thresholds, and HD95 pixel units.
Saves outputs/reports/phase2_segmentation_audit.json and overlay grids.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.annotations import parse_labelme_json, polygons_to_mask
from src.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD, load_image_rgb, normalize_to_tensor
from src.evaluation.metrics import compute_hd95, compute_segmentation_dataset_metrics, compute_segmentation_metrics
from src.segmentation.dataset import BTXRDSegmentationDataset, build_seg_eval_transform, build_seg_train_transform, resize_image_and_mask
from src.segmentation.model import PurePyTorchUNet
from src.segmentation.train import CombinedSegmentationLoss, SoftDiceLoss
from src.utils.reproducibility import set_seed
from src.utils.resource_monitor import ResourceMonitor, atomic_json_save, atomic_torch_save, configure_cpu_environment


class GroupNormDoubleConv(nn.Module):
    """CPU/small-batch-safe DoubleConv using GroupNorm instead of BatchNorm2d."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        g1 = min(4, out_ch)
        while out_ch % g1 != 0 and g1 > 1:
            g1 -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g1, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g1, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GroupNormUNet(nn.Module):
    """Lightweight U-Net with GroupNorm for small-batch CPU segmentation."""

    def __init__(self, in_channels: int = 3, classes: int = 1, base_channels: int = 12) -> None:
        super().__init__()
        b = base_channels
        self.inc = GroupNormDoubleConv(in_channels, b)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), GroupNormDoubleConv(b, b * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), GroupNormDoubleConv(b * 2, b * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), GroupNormDoubleConv(b * 4, b * 8))

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_up1 = GroupNormDoubleConv(b * 8 + b * 4, b * 4)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_up2 = GroupNormDoubleConv(b * 4 + b * 2, b * 2)
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_up3 = GroupNormDoubleConv(b * 2 + b, b)
        self.outc = nn.Conv2d(b, classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4)
        if x.shape[-2:] != x3.shape[-2:]:
            x = F.interpolate(x, size=x3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.conv_up1(torch.cat([x, x3], dim=1))
        x = self.up2(x)
        if x.shape[-2:] != x2.shape[-2:]:
            x = F.interpolate(x, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.conv_up2(torch.cat([x, x2], dim=1))
        x = self.up3(x)
        if x.shape[-2:] != x1.shape[-2:]:
            x = F.interpolate(x, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.conv_up3(torch.cat([x, x1], dim=1))
        return self.outc(x)


def _load_phase1_segmenter(ckpt_path: Path = Path("models/best_segmenter.pth")) -> Tuple[PurePyTorchUNet, Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck.get("model_meta") or {}
    base_ch = int(meta.get("base_channels", 8))
    model = PurePyTorchUNet(
        in_channels=int(ck.get("in_channels", 3)),
        classes=int(ck.get("classes", 1)),
        base_channels=base_ch,
    )
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck


def audit_resizing_and_imbalance(
    val_csv: Path = Path("data/splits/val.csv"),
    raw_dir: Path = Path("data/raw"),
    sizes: Tuple[Tuple[int, int], ...] = ((128, 128), (160, 160), (192, 192), (224, 224)),
) -> Dict[str, Any]:
    """Measure polygon mask foreground fraction and tiny-mask vanishing across resolutions."""
    df = pd.read_csv(val_csv)
    tumor_df = df[df["target_3class"].isin(["Benign", "Malignant"])].reset_index(drop=True)
    raw_fg_ratios: List[float] = []
    res_stats: Dict[str, Dict[str, List[float]]] = {
        f"{h}x{w}": {"fg_pixels": [], "fg_ratio": [], "vanished": []} for h, w in sizes
    }
    sync_max_centroid_shift_px: List[float] = []
    encoding_values_seen = set()

    for _, row in tumor_df.iterrows():
        img_path = raw_dir / str(row["image_rel_path"])
        ann_path = raw_dir / str(row["annotation_rel_path"])
        rgb, (w0, h0), _ = load_image_rgb(img_path)
        ann = parse_labelme_json(ann_path)
        mask0 = polygons_to_mask(ann.shapes, height=h0, width=w0, binary=True, fallback_to_rectangle=False)
        encoding_values_seen.update(int(v) for v in np.unique(mask0))
        raw_fg_ratios.append(float(mask0.sum()) / float(max(1, h0 * w0)))

        # Raw normalized centroid
        ys0, xs0 = np.where(mask0 > 0)
        cx0 = float(xs0.mean() / max(1, w0)) if xs0.size > 0 else 0.5
        cy0 = float(ys0.mean() / max(1, h0)) if ys0.size > 0 else 0.5

        for h, w in sizes:
            key = f"{h}x{w}"
            _, mask_r, _ = resize_image_and_mask(rgb, mask0, target_size=(h, w), keep_aspect_ratio=False)
            fg_px = int((mask_r > 0).sum())
            res_stats[key]["fg_pixels"].append(float(fg_px))
            res_stats[key]["fg_ratio"].append(float(fg_px) / float(h * w))
            res_stats[key]["vanished"].append(1.0 if fg_px == 0 else 0.0)
            if key == "128x128" and fg_px > 0:
                ys1, xs1 = np.where(mask_r > 0)
                dx = abs(float(xs1.mean() / w) - cx0) * w
                dy = abs(float(ys1.mean() / h) - cy0) * h
                sync_max_centroid_shift_px.append(float(np.hypot(dx, dy)))

    summary_res: Dict[str, Any] = {}
    for key, d in res_stats.items():
        px = np.asarray(d["fg_pixels"], dtype=np.float64)
        fr = np.asarray(d["fg_ratio"], dtype=np.float64)
        van = int(sum(d["vanished"]))
        summary_res[key] = {
            "val_tumor_samples": int(len(px)),
            "vanished_to_zero_pixels_count": van,
            "tiny_le_10px_count": int((px <= 10).sum()),
            "fg_pixels_min": int(px.min()),
            "fg_pixels_p10": round(float(np.percentile(px, 10)), 2),
            "fg_pixels_median": round(float(np.median(px)), 2),
            "fg_pixels_mean": round(float(px.mean()), 2),
            "fg_ratio_tumor_only_mean": round(float(fr.mean()), 6),
            "fg_ratio_all_val_mean": round(float(fr.mean() * len(tumor_df) / max(1, len(df))), 6),
        }

    return {
        "mask_encoding_unique_values": sorted(encoding_values_seen),
        "val_total_samples": int(len(df)),
        "val_tumor_samples": int(len(tumor_df)),
        "val_normal_samples": int(len(df) - len(tumor_df)),
        "raw_tumor_fg_ratio_mean": round(float(np.mean(raw_fg_ratios)), 6),
        "raw_tumor_fg_ratio_median": round(float(np.median(raw_fg_ratios)), 6),
        "geometric_sync_128_centroid_shift_px": {
            "mean": round(float(np.mean(sync_max_centroid_shift_px)), 4),
            "p95": round(float(np.percentile(sync_max_centroid_shift_px, 95)), 4),
            "max": round(float(np.max(sync_max_centroid_shift_px)), 4),
        },
        "resolution_sweep": summary_res,
    }


def evaluate_segmenter_detailed(
    model: nn.Module,
    val_csv: Path,
    raw_dir: Path,
    image_size: Tuple[int, int],
    thresholds: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Stream val inference 1-by-1 (tiny RAM) and compute threshold sweep + sample details."""
    ds = BTXRDSegmentationDataset(
        val_csv,
        raw_dir=raw_dir,
        image_size=image_size,
        keep_aspect_ratio=False,
        class_mode="binary",
        classes=1,
        include_normals=True,
        skip_tumor_without_polygons=True,
        fallback_to_rectangle=False,
        transform=build_seg_eval_transform(image_size, keep_aspect_ratio=False),
        return_metadata=True,
    )
    prob_maps: List[np.ndarray] = []
    gt_masks: List[np.ndarray] = []
    sample_records: List[Dict[str, Any]] = []

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        for idx in range(len(ds)):
            img_t, mask_t, meta = ds[idx]
            logits = model(img_t.unsqueeze(0))
            prob = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
            gt = (mask_t.squeeze(0).cpu().numpy() > 0.5).astype(np.uint8)
            prob_maps.append(prob)
            gt_masks.append(gt)
            sample_records.append(
                {
                    "idx": idx,
                    "image_id": str(meta["image_id"]),
                    "target_3class": str(meta["target_3class"]),
                    "has_fg": bool(int(gt.sum()) > 0),
                    "gt_fg_pixels": int(gt.sum()),
                    "prob_mean": float(prob.mean()),
                    "prob_max": float(prob.max()),
                }
            )
            if (idx + 1) % 100 == 0:
                gc.collect()
    elapsed = time.perf_counter() - t0

    tumor_idx = [i for i, r in enumerate(sample_records) if r["has_fg"]]
    normal_idx = [i for i, r in enumerate(sample_records) if not r["has_fg"]]

    sweep: Dict[str, Any] = {}
    for th in thresholds:
        all_m = compute_segmentation_dataset_metrics(prob_maps, gt_masks, threshold=th, spacing=(1.0, 1.0))
        tum_m = compute_segmentation_dataset_metrics(
            [prob_maps[i] for i in tumor_idx], [gt_masks[i] for i in tumor_idx], threshold=th, spacing=(1.0, 1.0)
        )
        # Normal-only empty-mask diagnostics
        norm_fp_imgs = sum(1 for i in normal_idx if bool((prob_maps[i] >= th).any()))
        norm_fp_px_mean = float(np.mean([float((prob_maps[i] >= th).mean()) for i in normal_idx])) if normal_idx else 0.0
        norm_all_zero_rate = float(1.0 - norm_fp_imgs / max(1, len(normal_idx)))
        sweep[f"{th:.1f}"] = {
            "threshold": th,
            "hd95_unit": f"pixels_at_{image_size[0]}x{image_size[1]}",
            "tumor_only": {
                "num_samples": tum_m["num_samples"],
                "dice_mean": round(float(tum_m["dice_mean"]), 4),
                "iou_mean": round(float(tum_m["iou_mean"]), 4),
                "pixel_recall_mean": round(float(tum_m["pixel_recall_mean"]), 4),
                "pixel_precision_mean": round(float(tum_m["pixel_precision_mean"]), 4),
                "micro_dice": round(float(tum_m["micro_dice"]), 4),
                "micro_iou": round(float(tum_m["micro_iou"]), 4),
                "empty_pred_count": tum_m["empty_pred_count"],
                "hd95_mean_px": None if tum_m["hd95_mean"] is None else round(float(tum_m["hd95_mean"]), 3),
                "hd95_median_px": None if tum_m["hd95_median"] is None else round(float(tum_m["hd95_median"]), 3),
                "hd95_undefined_count": tum_m["hd95_undefined_count"],
            },
            "normal_only": {
                "num_samples": len(normal_idx),
                "empty_pred_specificity": round(norm_all_zero_rate, 4),
                "false_positive_images": norm_fp_imgs,
                "mean_fp_pixel_fraction": round(norm_fp_px_mean, 6),
                "dice_both_empty_is_1": round(norm_all_zero_rate, 4),
            },
            "all_samples_policy_both_empty_1": {
                "num_samples": all_m["num_samples"],
                "dice_mean": round(float(all_m["dice_mean"]), 4),
                "iou_mean": round(float(all_m["iou_mean"]), 4),
                "pixel_recall_mean": round(float(all_m["pixel_recall_mean"]), 4),
                "pixel_precision_mean": round(float(all_m["pixel_precision_mean"]), 4),
                "hd95_mean_px": None if all_m["hd95_mean"] is None else round(float(all_m["hd95_mean"]), 3),
                "hd95_undefined_count": all_m["hd95_undefined_count"],
            },
        }

    # Add per-sample dice@0.5 to sample_records
    for i, r in enumerate(sample_records):
        sm = compute_segmentation_metrics(prob_maps[i], gt_masks[i], threshold=0.5, spacing=(1.0, 1.0))
        r["dice_05"] = round(float(sm["dice"]), 4)
        r["iou_05"] = round(float(sm["iou"]), 4)
        r["pred_fg_px_05"] = int((prob_maps[i] >= 0.5).sum())

    return {
        "image_size": list(image_size),
        "inference_ms_per_img": round(elapsed * 1000.0 / max(1, len(ds)), 2),
        "threshold_sweep": sweep,
    }, sample_records


def save_overlay_grid(
    model: nn.Module,
    val_csv: Path,
    raw_dir: Path,
    image_size: Tuple[int, int],
    selected_indices: List[int],
    threshold: float,
    out_png: Path,
    title: str,
) -> None:
    ds = BTXRDSegmentationDataset(
        val_csv,
        raw_dir=raw_dir,
        image_size=image_size,
        keep_aspect_ratio=False,
        class_mode="binary",
        classes=1,
        include_normals=True,
        skip_tumor_without_polygons=True,
        fallback_to_rectangle=False,
        transform=build_seg_eval_transform(image_size, keep_aspect_ratio=False),
        return_metadata=True,
    )
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

    n = len(selected_indices)
    fig, axes = plt.subplots(n, 3, figsize=(9.5, 3.0 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    model.eval()
    with torch.no_grad():
        for row_i, idx in enumerate(selected_indices):
            img_t, mask_t, meta = ds[idx]
            prob = torch.sigmoid(model(img_t.unsqueeze(0))).squeeze(0).squeeze(0).cpu().numpy()
            pred = (prob >= threshold).astype(np.uint8)
            gt = (mask_t.squeeze(0).cpu().numpy() > 0.5).astype(np.uint8)
            rgb = np.clip(img_t.permute(1, 2, 0).cpu().numpy() * std + mean, 0.0, 1.0)
            sm = compute_segmentation_metrics(prob, gt, threshold=threshold, spacing=(1.0, 1.0))

            # Overlay GT (green) + Pred (red)
            ov = rgb.copy()
            ov[gt > 0, 1] = np.clip(ov[gt > 0, 1] * 0.4 + 0.6, 0.0, 1.0)
            ov[pred > 0, 0] = np.clip(ov[pred > 0, 0] * 0.4 + 0.6, 0.0, 1.0)

            axes[row_i, 0].imshow(rgb)
            axes[row_i, 0].set_title(f"{Path(str(meta['image_id'])).stem}\n({meta['target_3class']}, gt_px={int(gt.sum())})", fontsize=8)
            axes[row_i, 0].axis("off")

            axes[row_i, 1].imshow(prob, cmap="magma", vmin=0.0, vmax=1.0)
            axes[row_i, 1].set_title(f"Prob map\nmax={prob.max():.2f} mean={prob.mean():.2f}", fontsize=8)
            axes[row_i, 1].axis("off")

            axes[row_i, 2].imshow(ov)
            axes[row_i, 2].set_title(f"GT(G) vs Pred@{threshold}(R)\nDice={sm['dice']:.3f} pred_px={int(pred.sum())}", fontsize=8)
            axes[row_i, 2].axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def run_phase_e(attempt_training: bool = True) -> Dict[str, Any]:
    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    set_seed(42, deterministic=True)
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=350.0)

    val_csv = Path("data/splits/val.csv")
    train_csv = Path("data/splits/train.csv")
    raw_dir = Path("data/raw")
    seg_dir = Path("outputs/phase2/segmentation")
    seg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect Phase 1 segmenter architecture & BatchNorm state
    p1_model, p1_ck = _load_phase1_segmenter(Path("models/best_segmenter.pth"))
    bn_layers = [m for m in p1_model.modules() if isinstance(m, nn.BatchNorm2d)]
    bn_running_var_max = max(float(m.running_var.max()) for m in bn_layers) if bn_layers else 0.0
    bn_running_var_min = min(float(m.running_var.min()) for m in bn_layers) if bn_layers else 0.0

    # 2. Geometric sync, resizing loss, imbalance audit
    resize_audit = audit_resizing_and_imbalance(val_csv=val_csv, raw_dir=raw_dir)

    # 3. Phase 1 baseline val threshold sweep + sample breakdown
    p1_eval, p1_samples = evaluate_segmenter_detailed(p1_model, val_csv, raw_dir, image_size=(128, 128))

    # Select 8 representative val samples for visual inspection
    tum_recs = sorted([r for r in p1_samples if r["has_fg"]], key=lambda r: r["gt_fg_pixels"])
    norm_recs = sorted([r for r in p1_samples if not r["has_fg"]], key=lambda r: r["pred_fg_px_05"], reverse=True)
    mal_recs = [r for r in tum_recs if r["target_3class"] == "Malignant"]
    ben_recs = [r for r in tum_recs if r["target_3class"] == "Benign"]
    vis_indices = [
        ben_recs[0]["idx"],
        ben_recs[len(ben_recs) // 2]["idx"],
        mal_recs[0]["idx"],
        mal_recs[-1]["idx"],
        max(tum_recs, key=lambda r: r["dice_05"])["idx"],
        min(tum_recs, key=lambda r: r["dice_05"])["idx"],
        norm_recs[0]["idx"],
        norm_recs[-1]["idx"],
    ]
    # Deduplicate preserving order
    vis_indices = list(dict.fromkeys(vis_indices))
    p1_overlay_png = seg_dir / "phase1_baseline_seg_overlays.png"
    save_overlay_grid(
        p1_model,
        val_csv,
        raw_dir,
        (128, 128),
        vis_indices,
        0.5,
        p1_overlay_png,
        "Phase 1 PurePyTorchUNet (bc=8, 128x128, include_normals=False, bs=1 BN) on Val Samples",
    )

    del p1_model
    gc.collect()

    # 4. Controlled CPU-friendly improvement experiment (GroupNormUNet, include_normals=True, bs=4)
    # Respect 85% RAM safety stop strictly!
    chk = rm.check()
    improved_section: Dict[str, Any]
    if attempt_training and not chk.should_stop:
        imp_dir = seg_dir / "groupnorm_unet_128"
        imp_dir.mkdir(parents=True, exist_ok=True)
        imp_ckpt = imp_dir / "best_segmenter_p2.pth"
        train_ds = BTXRDSegmentationDataset(
            train_csv,
            raw_dir=raw_dir,
            image_size=(128, 128),
            keep_aspect_ratio=False,
            class_mode="binary",
            classes=1,
            include_normals=True,
            skip_tumor_without_polygons=True,
            fallback_to_rectangle=False,
            transform=build_seg_train_transform((128, 128), keep_aspect_ratio=False),
            return_metadata=False,
        )
        # Balanced sampling: 50% tumor / 50% normal so model sees normal negatives AND enough tumor positives
        has_fg = [1 if str(r["target_3class"]) in ("Benign", "Malignant") else 0 for _, r in train_ds.df.iterrows()]
        n_pos = max(1, sum(has_fg))
        n_neg = max(1, len(has_fg) - n_pos)
        weights = [1.0 / n_pos if fg else 1.0 / n_neg for fg in has_fg]
        sampler = WeightedRandomSampler(weights=weights, num_samples=800, replacement=True)
        tr_loader = DataLoader(train_ds, batch_size=4, sampler=sampler, num_workers=0, pin_memory=False)

        model = GroupNormUNet(in_channels=3, classes=1, base_channels=12)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([8.0]))
        dice_loss = SoftDiceLoss(smooth=1.0)

        best_val_tum_dice = -1.0
        epochs_run = 0
        stopped_reason = None
        t_start = time.perf_counter()

        for ep in range(1, 5):
            model.train()
            ep_loss = 0.0
            n_b = 0
            for bi, (bx, by) in enumerate(tr_loader):
                if bi % 25 == 0:
                    c2 = rm.check()
                    if c2.should_stop:
                        stopped_reason = c2.reason
                        break
                opt.zero_grad(set_to_none=True)
                out = model(bx)
                loss = 0.5 * bce(out, by) + 0.5 * dice_loss(out, by)
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                n_b += 1
            if stopped_reason:
                break
            epochs_run = ep
            ev, _ = evaluate_segmenter_detailed(model, val_csv, raw_dir, (128, 128), thresholds=(0.5,))
            tum_d = ev["threshold_sweep"]["0.5"]["tumor_only"]["dice_mean"]
            if tum_d > best_val_tum_dice:
                best_val_tum_dice = tum_d
                atomic_torch_save({"model_state_dict": model.state_dict(), "best_epoch": ep, "best_val_tumor_dice": tum_d}, imp_ckpt)

        if imp_ckpt.is_file():
            best_ck = torch.load(imp_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(best_ck["model_state_dict"])
            p2_eval, _ = evaluate_segmenter_detailed(model, val_csv, raw_dir, (128, 128))
            best_th_k = max(
                p2_eval["threshold_sweep"].keys(),
                key=lambda k: p2_eval["threshold_sweep"][k]["tumor_only"]["dice_mean"],
            )
            p2_overlay = seg_dir / "phase2_groupnorm_seg_overlays.png"
            save_overlay_grid(
                model,
                val_csv,
                raw_dir,
                (128, 128),
                vis_indices,
                float(best_th_k),
                p2_overlay,
                f"Phase 2 GroupNormUNet (bc=12, 128x128, include_normals=True, bs=4, th={best_th_k})",
            )
            improved_section = {
                "status": "completed" if not stopped_reason else "stopped_early_with_checkpoint",
                "stopped_reason": stopped_reason,
                "epochs_completed": epochs_run,
                "train_time_sec": round(time.perf_counter() - t_start, 2),
                "checkpoint_path": str(imp_ckpt),
                "overlay_path": str(p2_overlay),
                "best_val_threshold_by_tumor_dice": float(best_th_k),
                "eval": p2_eval,
            }
        else:
            improved_section = {"status": "stopped_before_checkpoint", "stopped_reason": stopped_reason}
        del model
        gc.collect()
    else:
        improved_section = {
            "status": "blocked_by_ram_guard",
            "reason": chk.reason or f"System RAM {chk.snapshot.ram_used_percent:.1f}% >= 85.0% stop limit (available={chk.snapshot.ram_available_gb*1024:.0f} MB, process_rss={chk.snapshot.process_rss_mb:.1f} MB)",
            "ram_snapshot": {
                "system_ram_percent": round(chk.snapshot.ram_used_percent, 2),
                "available_ram_mb": round(chk.snapshot.ram_available_gb * 1024.0, 1),
                "process_rss_mb": round(chk.snapshot.process_rss_mb, 1),
            },
            "planned_design": "GroupNormUNet (base_channels=12, 128x128, include_normals=True, batch_size=4, BCE(pos_weight=8)+SoftDice)",
        }

    # 5. Assemble comprehensive Phase E audit report
    audit_report: Dict[str, Any] = {
        "clinical_disclaimer": "Research/exploratory prototype only; NOT clinical-grade segmentation.",
        "phase1_checkpoint_audit": {
            "path": "models/best_segmenter.pth",
            "architecture": "PurePyTorchUNet(in_channels=3, classes=1, base_channels=8)",
            "image_size": list(p1_ck.get("image_size", [128, 128])),
            "trained_include_normals": False,
            "trained_batch_size": 1,
            "trained_epochs": 3,
            "batchnorm2d_layer_count": len(bn_layers),
            "batchnorm_running_var_range": [round(bn_running_var_min, 5), round(bn_running_var_max, 5)],
            "root_cause_findings": [
                "BatchNorm2d trained with batch_size=1 produces unstable batch statistics during training and severe train/eval running-stat mismatch.",
                "Trained with include_normals=False (1,305 tumor images, 0 normal negative examples), causing massive false positives on normal X-rays (see normal_only empty_pred_specificity at threshold 0.5).",
                "Severe pixel imbalance (median tumor area ~1.35% of image, ~220 px at 128x128) + unweighted SoftDiceLoss(smooth=1e-5) without normal negative masks.",
                "128x128 INTER_NEAREST mask downsampling shrinks tiny lesions severely (see resolution_sweep tiny_le_10px_count).",
            ],
        },
        "data_encoding_and_resize_audit": resize_audit,
        "phase1_val_evaluation": p1_eval,
        "phase1_overlay_grid": str(p1_overlay_png),
        "phase1_visual_sample_indices": vis_indices,
        "phase1_visual_samples_summary": [p1_samples[i] for i in vis_indices],
        "phase2_controlled_experiment": improved_section,
    }
    atomic_json_save(audit_report, Path("outputs/reports/phase2_segmentation_audit.json"))
    p1_05 = p1_eval["threshold_sweep"]["0.5"]
    print(json.dumps(
        {
            "phase1_tumor_05": p1_05["tumor_only"],
            "phase1_normal_05": p1_05["normal_only"],
            "phase1_all_05": p1_05["all_samples_policy_both_empty_1"],
            "phase2_status": improved_section.get("status"),
        },
        indent=2,
    ))
    return audit_report


if __name__ == "__main__":
    run_phase_e(attempt_training=True)
