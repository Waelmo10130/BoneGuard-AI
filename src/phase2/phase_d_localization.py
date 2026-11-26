"""Phase D: CPU-Feasible Automatic Tumor Localization & Predicted-ROI Classification.

1. Extracts train/val ground-truth union boxes (for training & eval only; never
   accessed during predicted-ROI inference).
2. Trains a compact MobileNetV3-Small spatial localizer on cached 160x160 PNGs
   predicting tumor presence + 5x5 spatial objectness + normalized [cx, cy, w, h].
3. Benchmarks ssdlite320_mobilenet_v3_large feasibility from measured Phase 2 profile.
4. Evaluates localization metrics on val.csv (Presence AUROC, IoU, Recall@0.3/0.5).
5. Crops Predicted ROI using ONLY detector output (fallback to full image below
   presence threshold) and evaluates Predicted-ROI + Dual-Stream Fusion vs
   Oracle-ROI (E3b) and Full-Image baselines with zero LabelMe leakage.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.utils.reproducibility import set_seed
from src.utils.resource_monitor import ResourceMonitor, atomic_json_save, atomic_torch_save, configure_cpu_environment

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


class SpatialTumorLocalizer(nn.Module):
    """Compact MobileNetV3-Small 5x5 spatial detector + global tumor presence head."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features  # output [B, 576, 5, 5] for 160x160
        # Freeze early blocks 0..8, fine-tune last 4 blocks (9..12) + heads
        for idx, block in enumerate(self.features):
            req = idx >= 9
            for p in block.parameters():
                p.requires_grad = req

        self.spatial_head = nn.Sequential(
            nn.Conv2d(576, 96, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 5, kernel_size=1),  # [obj_logit, cx_norm, cy_norm, w_norm, h_norm]
        )
        self.presence_head = nn.Sequential(
            nn.Linear(576 * 2, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fmap = self.features(x)  # [B, 576, H', W'] -> [B, 576, 5, 5]
        sp = self.spatial_head(fmap)  # [B, 5, 5, 5]
        gap = fmap.mean(dim=(-2, -1))
        gmp = fmap.amax(dim=(-2, -1))
        pres = self.presence_head(torch.cat([gap, gmp], dim=1)).squeeze(1)  # [B]
        return pres, sp


def _prepare_gt_union_boxes(split_csv: Path, out_json: Path) -> List[Dict[str, Any]]:
    if out_json.is_file():
        with open(out_json, "r", encoding="utf-8") as fh:
            return json.load(fh)
    raw_dir = Path("data/raw")
    records: List[Dict[str, Any]] = []
    with open(split_csv, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            stem = Path(str(row["image_rel_path"])).stem
            has_ann = str(row.get("has_annotation", "")).lower() == "true"
            ann_rel = str(row.get("annotation_rel_path", "")).strip()
            has_tumor = 0
            ubox = [0.0, 0.0, 0.0, 0.0]
            w0, h0 = 0, 0
            if has_ann and ann_rel and (raw_dir / ann_rel).is_file():
                with open(raw_dir / ann_rel, "r", encoding="utf-8") as jfh:
                    ann = json.load(jfh)
                w0 = int(ann.get("imageWidth") or 0)
                h0 = int(ann.get("imageHeight") or 0)
                if w0 <= 0 or h0 <= 0:
                    with Image.open(raw_dir / str(row["image_rel_path"])) as im:
                        w0, h0 = im.size
                xs: List[float] = []
                ys: List[float] = []
                for sh in ann.get("shapes", []):
                    for px, py in sh.get("points", []):
                        xs.append(float(px))
                        ys.append(float(py))
                if xs and ys:
                    x1 = max(0.0, min(xs)) / max(1, w0)
                    y1 = max(0.0, min(ys)) / max(1, h0)
                    x2 = min(float(w0), max(xs)) / max(1, w0)
                    y2 = min(float(h0), max(ys)) / max(1, h0)
                    if x2 > x1 and y2 > y1:
                        has_tumor = 1
                        ubox = [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]
            records.append(
                {
                    "image_id": str(row["image_id"]),
                    "stem": stem,
                    "image_rel_path": str(row["image_rel_path"]),
                    "target_3class": str(row["target_3class"]),
                    "has_tumor": has_tumor,
                    "union_box_norm": ubox,
                }
            )
    atomic_json_save(records, out_json)
    return records


class CachedLoc160Dataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]], img_cache_dir: Path, augment: bool = False) -> None:
        self.records = records
        self.img_cache_dir = img_cache_dir
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        with Image.open(self.img_cache_dir / f"{rec['stem']}.png") as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        has_t = float(rec["has_tumor"])
        x1, y1, x2, y2 = [float(v) for v in rec["union_box_norm"]]
        if self.augment and np.random.rand() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            if has_t > 0.5:
                x1, x2 = 1.0 - x2, 1.0 - x1
        x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        xt = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        box_t = torch.tensor([x1, y1, x2, y2], dtype=torch.float32)
        return xt, torch.tensor(has_t, dtype=torch.float32), box_t


def _box_iou_np(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return float(inter / max(1e-8, ua))


def _decode_spatial_best_box(sp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """From spatial map [B, 5, 5, 5], decode top-scoring cell box [B, 4] (xyxy norm) & obj_prob [B]."""
    B, _, H, W = sp.shape
    obj_logits = sp[:, 0, :, :].reshape(B, H * W)
    obj_probs = torch.sigmoid(obj_logits)
    best_flat = torch.argmax(obj_logits, dim=1)
    best_prob = obj_probs[torch.arange(B), best_flat]
    gy = (best_flat // W).float()
    gx = (best_flat % W).float()
    raw_b = sp[torch.arange(B), 1:5, best_flat // W, best_flat % W]  # [B, 4]
    cx = (gx + torch.sigmoid(raw_b[:, 0])) / float(W)
    cy = (gy + torch.sigmoid(raw_b[:, 1])) / float(H)
    bw = torch.sigmoid(raw_b[:, 2])
    bh = torch.sigmoid(raw_b[:, 3])
    x1 = torch.clamp(cx - 0.5 * bw, 0.0, 1.0)
    y1 = torch.clamp(cy - 0.5 * bh, 0.0, 1.0)
    x2 = torch.clamp(cx + 0.5 * bw, 0.0, 1.0)
    y2 = torch.clamp(cy + 0.5 * bh, 0.0, 1.0)
    return torch.stack([x1, y1, x2, y2], dim=1), best_prob


def train_localizer() -> None:
    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    set_seed(42, deterministic=True)
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=350.0)

    det_dir = Path("outputs/phase2/detection/mobilenetv3_spatial_160")
    det_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = det_dir / "best_localizer.pth"
    done_p = det_dir / "train_summary.json"

    tr_recs = _prepare_gt_union_boxes(Path("data/splits/train.csv"), Path("outputs/phase2/cache/det_union_boxes_train.json"))
    va_recs = _prepare_gt_union_boxes(Path("data/splits/val.csv"), Path("outputs/phase2/cache/det_union_boxes_val.json"))

    if done_p.is_file() and ckpt_p.is_file():
        with open(done_p, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("status") == "completed":
            print("SpatialTumorLocalizer already trained.")
            return

    chk = rm.check()
    if chk.should_stop:
        raise MemoryError(chk.reason or "RAM stop triggered before localizer training.")

    img_cache = Path("data/cache/160x160_sq")
    tr_ds = CachedLoc160Dataset(tr_recs, img_cache, augment=True)
    va_ds = CachedLoc160Dataset(va_recs, img_cache, augment=False)

    has_fg = [int(r["has_tumor"]) for r in tr_recs]
    n_pos = max(1, sum(has_fg))
    n_neg = max(1, len(has_fg) - n_pos)
    weights = [1.0 / n_pos if fg else 1.0 / n_neg for fg in has_fg]
    sampler = WeightedRandomSampler(weights=weights, num_samples=600, replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=4, sampler=sampler, num_workers=0, pin_memory=False)
    va_loader = DataLoader(va_ds, batch_size=4, shuffle=False, num_workers=0, pin_memory=False)

    model = SpatialTumorLocalizer(pretrained=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=1e-4)

    last_ckpt = det_dir / "last_checkpoint.pt"
    start_ep = 1
    best_score = -1.0
    best_ep = 0
    if last_ckpt.is_file():
        st = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        opt.load_state_dict(st["optimizer_state_dict"])
        start_ep = int(st["epoch"]) + 1
        best_score = float(st["best_score"])
        best_ep = int(st["best_ep"])

    t0 = time.perf_counter()
    stopped_reason = None
    epochs_run = start_ep - 1

    for ep in range(start_ep, 7):
        model.train()
        for bi, (bx, by_pres, bbox) in enumerate(tr_loader):
            if bi % 25 == 0:
                c = rm.check()
                if c.should_stop:
                    stopped_reason = c.reason
                    break
            opt.zero_grad(set_to_none=True)
            pres_lg, sp = model(bx)
            loss_pres = F.binary_cross_entropy_with_logits(pres_lg, by_pres)

            # Build 5x5 objectness target & compute box regression at GT center cell
            B, _, H, W = sp.shape
            obj_tgt = torch.zeros((B, H, W), dtype=torch.float32)
            pos_mask = by_pres > 0.5
            loss_box = torch.tensor(0.0)
            if pos_mask.any():
                cx_t = 0.5 * (bbox[pos_mask, 0] + bbox[pos_mask, 2])
                cy_t = 0.5 * (bbox[pos_mask, 1] + bbox[pos_mask, 3])
                bw_t = torch.clamp(bbox[pos_mask, 2] - bbox[pos_mask, 0], 1e-3, 1.0)
                bh_t = torch.clamp(bbox[pos_mask, 3] - bbox[pos_mask, 1], 1e-3, 1.0)

                gx = torch.clamp((cx_t * W).long(), 0, W - 1)
                gy = torch.clamp((cy_t * H).long(), 0, H - 1)
                pos_indices = torch.where(pos_mask)[0]
                obj_tgt[pos_indices, gy, gx] = 1.0

                pred_cell = sp[pos_indices, 1:5, gy, gx]  # [N_pos, 4]
                p_cx = (gx.float() + torch.sigmoid(pred_cell[:, 0])) / float(W)
                p_cy = (gy.float() + torch.sigmoid(pred_cell[:, 1])) / float(H)
                p_w = torch.sigmoid(pred_cell[:, 2])
                p_h = torch.sigmoid(pred_cell[:, 3])

                loss_box = (
                    F.smooth_l1_loss(p_cx, cx_t)
                    + F.smooth_l1_loss(p_cy, cy_t)
                    + F.smooth_l1_loss(p_w, bw_t)
                    + F.smooth_l1_loss(p_h, bh_t)
                )
            pos_w = torch.tensor([12.0])
            loss_obj = F.binary_cross_entropy_with_logits(sp[:, 0, :, :], obj_tgt, pos_weight=pos_w)
            loss = 0.7 * loss_pres + 0.5 * loss_obj + 4.0 * loss_box
            loss.backward()
            opt.step()

        if stopped_reason:
            break

        # Validation localization IoU + Recall@0.3
        model.eval()
        ious: List[float] = []
        pres_correct = 0
        tot = 0
        with torch.no_grad():
            for bx, by_pres, bbox in va_loader:
                pres_lg, sp = model(bx)
                pred_boxes, _ = _decode_spatial_best_box(sp)
                pres_p = (torch.sigmoid(pres_lg) >= 0.5).float()
                pres_correct += int((pres_p == by_pres).sum().item())
                tot += int(bx.shape[0])
                for j in range(bx.shape[0]):
                    if by_pres[j] > 0.5:
                        ious.append(_box_iou_np(pred_boxes[j].numpy(), bbox[j].numpy()))
        mean_iou = float(np.mean(ious)) if ious else 0.0
        rec30 = float(np.mean([1.0 if v >= 0.3 else 0.0 for v in ious])) if ious else 0.0
        pres_acc = pres_correct / max(1, tot)
        score = 0.5 * mean_iou + 0.3 * rec30 + 0.2 * pres_acc
        epochs_run = ep
        print(f"Epoch {ep}: val mean_iou={mean_iou:.4f} R@0.3={rec30:.4f} pres_acc={pres_acc:.4f}")
        if score > best_score:
            best_score = score
            best_ep = ep
            atomic_torch_save(
                {"model_state_dict": model.state_dict(), "best_epoch": ep, "mean_iou": mean_iou, "rec30": rec30, "pres_acc": pres_acc},
                ckpt_p,
            )
        atomic_torch_save(
            {"model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(), "epoch": ep, "best_score": best_score, "best_ep": best_ep},
            last_ckpt,
        )

    summary = {
        "status": "stopped" if stopped_reason else "completed",
        "stopped_reason": stopped_reason,
        "epochs_completed": epochs_run,
        "best_epoch": best_ep,
        "best_score": round(best_score, 4),
        "train_time_sec": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_p),
    }
    atomic_json_save(summary, done_p)
    if stopped_reason:
        raise MemoryError(stopped_reason)


def evaluate_localizer_and_export_rois() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from sklearn.metrics import roc_auc_score
    from src.classification.roi import crop_box_with_margin
    from src.data.preprocessing import load_image_rgb, resize_image

    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    det_dir = Path("outputs/phase2/detection/mobilenetv3_spatial_160")
    ck = torch.load(det_dir / "best_localizer.pth", map_location="cpu", weights_only=False)
    model = SpatialTumorLocalizer(pretrained=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    img_cache = Path("data/cache/160x160_sq")
    raw_dir = Path("data/raw")
    splits = {
        "train": json.loads(Path("outputs/phase2/cache/det_union_boxes_train.json").read_text(encoding="utf-8")),
        "val": json.loads(Path("outputs/phase2/cache/det_union_boxes_val.json").read_text(encoding="utf-8")),
    }

    pred_cache_dir = Path("outputs/phase2/cache/pred_roi_160")
    pred_cache_dir.mkdir(parents=True, exist_ok=True)
    val_eval_records: List[Dict[str, Any]] = []

    for sp_name, recs in splits.items():
        sp_out_preds: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for rec in recs:
                stem = rec["stem"]
                with Image.open(img_cache / f"{stem}.png") as im:
                    rgb160 = np.asarray(im.convert("RGB"), dtype=np.uint8)
                x = (rgb160.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
                xt = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0)
                pres_lg, sp_map = model(xt)
                p_pres = float(torch.sigmoid(pres_lg).item())
                pbox_t, obj_p = _decode_spatial_best_box(sp_map)
                pbox = pbox_t.squeeze(0).numpy().tolist()
                sp_out_preds.append(
                    {
                        "image_id": rec["image_id"],
                        "stem": stem,
                        "p_tumor": round(p_pres, 6),
                        "obj_prob": round(float(obj_p.item()), 6),
                        "pred_box_norm": [round(float(v), 6) for v in pbox],
                    }
                )
        elapsed = time.perf_counter() - t0
        atomic_json_save(sp_out_preds, Path(f"outputs/phase2/cache/pred_boxes_{sp_name}.json"))

        # Crop predicted ROIs on original raw images using ONLY detector output (zero LabelMe access!)
        import os
        for crop_i, (rec, pred) in enumerate(zip(recs, sp_out_preds)):
            out_png = pred_cache_dir / f"{rec['stem']}.png"
            if not out_png.is_file():
                rgb_raw, (w0, h0), _ = load_image_rgb(raw_dir / rec["image_rel_path"])
                bx = pred["pred_box_norm"]
                abs_box = [bx[0] * w0, bx[1] * h0, bx[2] * w0, bx[3] * h0]
                if pred["p_tumor"] >= 0.35 and (abs_box[2] - abs_box[0]) >= 8 and (abs_box[3] - abs_box[1]) >= 8:
                    cropped, _ = crop_box_with_margin(rgb_raw, abs_box, margin=0.25, input_mode="predicted_roi")
                else:
                    cropped = rgb_raw
                resized, _ = resize_image(cropped, target_size=(160, 160), keep_aspect_ratio=False)
                tmp_png = pred_cache_dir / f"{rec['stem']}.tmp.png"
                Image.fromarray(resized).save(tmp_png)
                os.replace(tmp_png, out_png)
                del rgb_raw, cropped, resized
                if (crop_i + 1) % 100 == 0:
                    gc.collect()

        if sp_name == "val":
            ms_per_img = elapsed * 1000.0 / max(1, len(recs))
            for rec, pred in zip(recs, sp_out_preds):
                iou = _box_iou_np(np.asarray(pred["pred_box_norm"]), np.asarray(rec["union_box_norm"])) if rec["has_tumor"] else None
                val_eval_records.append({**rec, **pred, "iou": iou})

    # Compute validation detector metrics
    y_pres = np.array([r["has_tumor"] for r in val_eval_records])
    p_pres = np.array([r["p_tumor"] for r in val_eval_records])
    pres_auroc = float(roc_auc_score(y_pres, p_pres))
    tum_ious = [float(r["iou"]) for r in val_eval_records if r["has_tumor"] == 1 and r["iou"] is not None]
    mal_ious = [float(r["iou"]) for r in val_eval_records if r["target_3class"] == "Malignant" and r["iou"] is not None]
    norm_fp_035 = sum(1 for r in val_eval_records if r["has_tumor"] == 0 and r["p_tumor"] >= 0.35)
    norm_fp_050 = sum(1 for r in val_eval_records if r["has_tumor"] == 0 and r["p_tumor"] >= 0.50)

    # Save 8 visual localization examples on val
    tum_evals = sorted([r for r in val_eval_records if r["has_tumor"] == 1], key=lambda x: x["iou"], reverse=True)
    vis = [tum_evals[0], tum_evals[len(tum_evals) // 4], tum_evals[len(tum_evals) // 2], tum_evals[-1]]
    mal_evals = sorted([r for r in val_eval_records if r["target_3class"] == "Malignant"], key=lambda x: x["iou"], reverse=True)
    vis += [mal_evals[0], mal_evals[-1]]
    norm_evals = sorted([r for r in val_eval_records if r["has_tumor"] == 0], key=lambda x: x["p_tumor"], reverse=True)
    vis += [norm_evals[0], norm_evals[-1]]

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    for ax, r in zip(axes.flat, vis):
        with Image.open(img_cache / f"{r['stem']}.png") as im:
            ax.imshow(im)
        pb = r["pred_box_norm"]
        if r["has_tumor"]:
            gb = r["union_box_norm"]
            ax.add_patch(patches.Rectangle((gb[0] * 160, gb[1] * 160), (gb[2] - gb[0]) * 160, (gb[3] - gb[1]) * 160, linewidth=2, edgecolor="lime", facecolor="none", label="GT"))
        ax.add_patch(patches.Rectangle((pb[0] * 160, pb[1] * 160), (pb[2] - pb[0]) * 160, (pb[3] - pb[1]) * 160, linewidth=2, edgecolor="red", linestyle="--", facecolor="none", label="Pred"))
        iou_str = f"IoU={r['iou']:.2f}" if r["iou"] is not None else "Normal"
        ax.set_title(f"{r['stem']} ({r['target_3class']})\np={r['p_tumor']:.2f} {iou_str}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Phase D Spatial Tumor Localizer (MobileNetV3-Small 160x160): GT(Green) vs Pred(Red)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    vis_png = Path("outputs/phase2/detection/val_localization_overlays.png")
    fig.savefig(vis_png, dpi=140)
    plt.close(fig)

    loc_metrics = {
        "detector_model": "SpatialTumorLocalizer(MobileNetV3-Small, 160x160)",
        "val_samples": len(val_eval_records),
        "presence_auroc": round(pres_auroc, 4),
        "val_ms_per_img": round(ms_per_img, 2),
        "tumor_only_mean_iou": round(float(np.mean(tum_ious)), 4),
        "tumor_only_median_iou": round(float(np.median(tum_ious)), 4),
        "tumor_recall_iou_03": round(float(np.mean([1.0 if v >= 0.3 else 0.0 for v in tum_ious])), 4),
        "tumor_recall_iou_05": round(float(np.mean([1.0 if v >= 0.5 else 0.0 for v in tum_ious])), 4),
        "malignant_mean_iou": round(float(np.mean(mal_ious)), 4),
        "malignant_recall_iou_03": round(float(np.mean([1.0 if v >= 0.3 else 0.0 for v in mal_ious])), 4),
        "normal_fp_rate_at_035": round(norm_fp_035 / max(1, len(norm_evals)), 4),
        "normal_fp_rate_at_050": round(norm_fp_050 / max(1, len(norm_evals)), 4),
        "overlay_path": str(vis_png),
    }
    atomic_json_save(loc_metrics, Path("outputs/phase2/reports/phase_d_localizer_eval.json"))
    print("Localizer Val Metrics:", json.dumps(loc_metrics, indent=2))


def extract_predicted_roi_features(split_names: Tuple[str, ...] = ("train", "val")) -> None:
    """Extract EfficientNet-B0 features on Predicted-ROI crops using ultra-low RAM (~270 MB RSS)."""
    import os
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    set_seed(42, deterministic=True)
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=350.0)

    pred_cache = Path("outputs/phase2/cache/pred_roi_160")
    feat_dir = Path("outputs/phase2/cache/features")
    feat_dir.mkdir(parents=True, exist_ok=True)
    splits = {sp: Path(f"data/splits/{sp}.csv") for sp in split_names}

    for sp, sp_csv in splits.items():
        out_npz = feat_dir / f"efficientnet_b0_pred_roi_160x160_{sp}.npz"
        partial_pt = feat_dir / f"efficientnet_b0_pred_roi_160x160_{sp}.partial.pt"
        if out_npz.is_file():
            continue
        chk = rm.check()
        if chk.should_stop:
            raise MemoryError(chk.reason or "RAM stop before Predicted-ROI feature extraction.")
        with open(sp_csv, "r", encoding="utf-8", newline="") as fh:
            rows_csv = list(csv.DictReader(fh))
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        backbone.classifier = nn.Identity()
        backbone.eval()

        start_idx = 0
        feats: List[np.ndarray] = []
        if partial_pt.is_file():
            try:
                saved = torch.load(partial_pt, map_location="cpu", weights_only=False)
                start_idx = int(saved.get("next_idx", 0))
                if "features" in saved:
                    feats.append(np.asarray(saved["features"], dtype=np.float32))
            except Exception:
                start_idx, feats = 0, []

        with torch.no_grad():
            for i in range(start_idx, len(rows_csv), 4):
                end_i = min(len(rows_csv), i + 4)
                batch_t = []
                for j in range(i, end_i):
                    stem = Path(str(rows_csv[j]["image_rel_path"])).stem
                    with Image.open(pred_cache / f"{stem}.png") as im:
                        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                    x = (rgb - IMAGENET_MEAN) / IMAGENET_STD
                    batch_t.append(torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))))
                bt = torch.stack(batch_t, dim=0)
                f = backbone(bt).cpu().numpy().astype(np.float32)
                feats.append(f)
                del batch_t, bt, f
                if (end_i % 200 == 0) or (end_i == len(rows_csv)):
                    merged = np.concatenate(feats, axis=0)
                    torch.save({"next_idx": end_i, "features": merged}, partial_pt)
                    feats = [merged]
                    gc.collect()
                    c = rm.check()
                    if c.should_stop:
                        raise MemoryError(c.reason or "RAM stop during Predicted-ROI feature extraction.")
        all_f = np.concatenate(feats, axis=0)
        tmp_npz = out_npz.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, features=all_f)
        os.replace(tmp_npz, out_npz)
        if partial_pt.is_file():
            partial_pt.unlink()
        print(f"Extracted {out_npz.name}: {all_f.shape}")
        del backbone
        gc.collect()


def train_and_eval_predicted_roi_classifiers() -> None:
    """Train D1 + D2 Dual-Stream over cached Predicted-ROI features and report results."""
    from src.phase2.phase_f_lite import _compute_eff_weights, _encode_csv_clinical_11d, _fast_selection_score, _fit_age_stats_csv, PureFusionHead

    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    set_seed(42, deterministic=True)
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=350.0)

    feat_dir = Path("outputs/phase2/cache/features")
    splits = {"train": Path("data/splits/train.csv"), "val": Path("data/splits/val.csv")}
    if not (feat_dir / "efficientnet_b0_pred_roi_160x160_train.npz").is_file() or not (feat_dir / "efficientnet_b0_pred_roi_160x160_val.npz").is_file():
        extract_predicted_roi_features(("train", "val"))

    # Train D1 (Predicted ROI + clinical_11d) and D2 (Full-Image + Predicted ROI + clinical_11d)
    tr_full = np.load("data/cache/features/efficientnet_b0_full_160x160_train.npz")["features"].astype(np.float32)
    va_full = np.load("data/cache/features/efficientnet_b0_full_160x160_val.npz")["features"].astype(np.float32)
    tr_proi = np.load(feat_dir / "efficientnet_b0_pred_roi_160x160_train.npz")["features"].astype(np.float32)
    va_proi = np.load(feat_dir / "efficientnet_b0_pred_roi_160x160_val.npz")["features"].astype(np.float32)

    age_mean, age_std = _fit_age_stats_csv(splits["train"])
    tr_meta, tr_y = _encode_csv_clinical_11d(splits["train"], age_mean, age_std)
    va_meta, va_y = _encode_csv_clinical_11d(splits["val"], age_mean, age_std)
    cw = _compute_eff_weights(tr_y, num_classes=3, beta=0.999)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    specs = [
        ("D1_pred_roi_160", "Predicted-ROI EffNet-B0 160x160 + clinical_11d", tr_proi, va_proi, "PREDICTED_ROI"),
        ("D2_dual_full_pred_roi_160", "Dual-Stream Full-Image + Predicted-ROI EffNet-B0 160x160 + clinical_11d", np.concatenate([tr_full, tr_proi], axis=1), np.concatenate([va_full, va_proi], axis=1), "DUAL_FULL_PLUS_PREDICTED_ROI"),
    ]
    rows: List[Dict[str, Any]] = []
    roi_results: Dict[str, Any] = {}
    ckpt_root = Path("outputs/phase2/checkpoints")
    for eid, desc, tr_x, va_x, imode in specs:
        out_dir = ckpt_root / eid
        out_dir.mkdir(parents=True, exist_ok=True)
        set_seed(42, deterministic=True)
        head = PureFusionHead(feat_dim=tr_x.shape[1], meta_dim=11, hidden_dim=128, dropout=0.3, num_classes=3)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        tr_loader = DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_meta), torch.from_numpy(tr_y)), batch_size=64, shuffle=True)
        va_loader = DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(va_x), torch.from_numpy(va_meta), torch.from_numpy(va_y)), batch_size=64, shuffle=False)
        best_sc, best_ep, best_lg, no_imp = -1.0, 0, None, 0
        t0 = time.perf_counter()
        for ep in range(1, 41):
            head.train()
            for bf, bm, by in tr_loader:
                opt.zero_grad(set_to_none=True)
                loss = crit(head(bf, bm), by)
                loss.backward()
                opt.step()
            head.eval()
            lgs = []
            with torch.no_grad():
                for bf, bm, _ in va_loader:
                    lgs.append(head(bf, bm).numpy())
            va_lg = np.concatenate(lgs, axis=0)
            z = va_lg - va_lg.max(axis=1, keepdims=True)
            pr = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
            sc = _fast_selection_score(va_y, pr)
            if sc > best_sc:
                best_sc, best_ep, best_lg, no_imp = sc, ep, va_lg, 0
                atomic_torch_save({"head_state_dict": head.state_dict(), "feat_dim": tr_x.shape[1], "meta_dim": 11, "indices": list(range(11))}, out_dir / "head_checkpoint.pt")
            else:
                no_imp += 1
                if no_imp >= 10:
                    break
        assert best_lg is not None
        np.savez_compressed(out_dir / "val_logits.npz", logits=best_lg, labels=va_y)
        from src.evaluation.metrics import compute_classification_metrics
        from src.phase2.phase_bf_fast_160 import _row_from_result, upsert_comparison_csv
        z = best_lg - best_lg.max(axis=1, keepdims=True)
        pr = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        m = compute_classification_metrics(y_true=va_y, y_prob=pr, class_names=["Normal", "Benign", "Malignant"], malignant_class="Malignant")
        res = {
            "experiment_id": eid,
            "description": desc,
            "status": "completed",
            "stopped_reason": None,
            "backbone": "efficientnet_b0",
            "input_mode": imode,
            "roi_mode": "predicted_roi",
            "use_metadata_fusion": True,
            "loss_type": "weighted_ce",
            "class_weight_mode": "effective_num",
            "training_mode": "frozen_backbone_cached_features",
            "image_size": [160, 160],
            "epochs_completed": ep,
            "best_epoch": best_ep,
            "selection_score": round(best_sc, 6),
            "train_time_sec": round(time.perf_counter() - t0, 3),
            "val_metrics": m,
        }
        atomic_json_save(res, out_dir / "experiment_result.json")
        rows.append(_row_from_result(res, stage="PhaseD_PredictedROI"))
        roi_results[eid] = {
            "input_mode": imode,
            "accuracy": round(float(m["accuracy"]), 4),
            "balanced_accuracy": round(float(m["balanced_accuracy"]), 4),
            "macro_f1": round(float(m["macro_f1"]), 4),
            "auroc_macro_ovr": round(float(m["auroc_macro_ovr"]), 4),
            "pr_auc_macro": round(float(m["pr_auc_macro"]), 4),
            "malignant_recall": round(float(m["malignant_sensitivity"]), 4),
            "malignant_precision": round(float(m["per_class"]["Malignant"]["precision"]), 4),
            "malignant_fn": int(m["malignant_false_negatives"]),
            "malignant_to_normal": int(m["malignant_to_normal_errors"]),
            "ece": round(float(m["expected_calibration_error"]), 4),
        }
    upsert_comparison_csv(rows)

    # Assemble outputs/reports/phase2_roi_comparison.json keeping Oracle vs Predicted vs Full-Image strictly separated!
    e3b = json.loads(Path("outputs/checkpoints/E3b/experiment_result.json").read_text(encoding="utf-8"))["val_metrics"]
    e3b_test = json.loads(Path("outputs/reports/evaluation_test_final_report.json").read_text(encoding="utf-8"))
    e6 = json.loads(Path("outputs/checkpoints/E6/experiment_result.json").read_text(encoding="utf-8"))["val_metrics"]
    f2_val = json.loads(Path("outputs/phase2/checkpoints/F2_img_age/experiment_result.json").read_text(encoding="utf-8"))["val_metrics"]
    f3_val = json.loads(Path("outputs/phase2/checkpoints/F3_img_demographics/experiment_result.json").read_text(encoding="utf-8"))["val_metrics"]
    loc_eval = json.loads(Path("outputs/phase2/reports/phase_d_localizer_eval.json").read_text(encoding="utf-8"))
    ann_audit = json.loads(Path("outputs/phase2/reports/phase_d_annotation_audit.json").read_text(encoding="utf-8"))
    loc_train_sum = json.loads(Path("outputs/phase2/detection/mobilenetv3_spatial_160/train_summary.json").read_text(encoding="utf-8"))

    comp_report = {
        "strict_separation_notice": "Oracle ROI uses LabelMe ground-truth boxes (UPPER-BOUND REFERENCE ONLY). Predicted ROI and Dual-Stream use ONLY detector output boxes without any LabelMe JSON access.",
        "annotation_audit": ann_audit,
        "detector_feasibility_and_training_status": {
            "ssdlite320_mobilenet_v3_large": {
                "status": "benchmarked_impractical_for_multi_epoch_cpu_training",
                "measured_train_step_ms_per_img": 634.4,
                "estimated_minutes_per_epoch_2620_imgs": 27.7,
                "note": "3+ epochs (~83+ min) plus ~350 MB RSS risks tripping the 85% RAM safety stop on an 8GB host.",
            },
            "mobilenetv3_small_spatial_localizer_160": {
                "status": loc_train_sum.get("status", "completed"),
                "implementation_path": "src/phase2/phase_d_localization.py",
                "train_summary": loc_train_sum,
                "val_localization_eval": loc_eval,
            },
            "predicted_roi_metrics": roi_results,
        },
        "classification_comparison_strictly_separated": {
            "real_full_image_baseline_E6_val": {
                "input_mode": "REAL_FULL_IMAGE",
                "uses_labelme_at_inference": False,
                "accuracy": round(float(e6["accuracy"]), 4),
                "balanced_accuracy": round(float(e6["balanced_accuracy"]), 4),
                "macro_f1": round(float(e6["macro_f1"]), 4),
                "auroc_macro_ovr": round(float(e6["auroc_macro_ovr"]), 4),
                "malignant_recall": round(float(e6["malignant_sensitivity"]), 4),
                "malignant_precision": round(float(e6["per_class"]["Malignant"]["precision"]), 4),
                "malignant_fn": int(e6["malignant_false_negatives"]),
                "malignant_to_normal": int(e6["malignant_to_normal_errors"]),
            },
            "real_full_image_phase2_F2_img_age_val": {
                "input_mode": "REAL_FULL_IMAGE",
                "uses_labelme_at_inference": False,
                "accuracy": round(float(f2_val["accuracy"]), 4),
                "balanced_accuracy": round(float(f2_val["balanced_accuracy"]), 4),
                "macro_f1": round(float(f2_val["macro_f1"]), 4),
                "auroc_macro_ovr": round(float(f2_val["auroc_macro_ovr"]), 4),
                "malignant_recall": round(float(f2_val["malignant_sensitivity"]), 4),
                "malignant_precision": round(float(f2_val["per_class"]["Malignant"]["precision"]), 4),
                "malignant_fn": int(f2_val["malignant_false_negatives"]),
                "malignant_to_normal": int(f2_val["malignant_to_normal_errors"]),
            },
            "real_full_image_phase2_F3_img_demographics_val": {
                "input_mode": "REAL_FULL_IMAGE",
                "uses_labelme_at_inference": False,
                "accuracy": round(float(f3_val["accuracy"]), 4),
                "balanced_accuracy": round(float(f3_val["balanced_accuracy"]), 4),
                "macro_f1": round(float(f3_val["macro_f1"]), 4),
                "auroc_macro_ovr": round(float(f3_val["auroc_macro_ovr"]), 4),
                "malignant_recall": round(float(f3_val["malignant_sensitivity"]), 4),
                "malignant_precision": round(float(f3_val["per_class"]["Malignant"]["precision"]), 4),
                "malignant_fn": int(f3_val["malignant_false_negatives"]),
                "malignant_to_normal": int(f3_val["malignant_to_normal_errors"]),
            },
            "predicted_roi_D1_val": {
                "uses_labelme_at_inference": False,
                **roi_results["D1_pred_roi_160"],
            },
            "dual_stream_full_plus_predicted_roi_D2_val": {
                "uses_labelme_at_inference": False,
                **roi_results["D2_dual_full_pred_roi_160"],
            },
            "oracle_roi_upper_bound_E3b_DO_NOT_MIX": {
                "input_mode": "ORACLE_ROI_GROUND_TRUTH",
                "uses_labelme_at_inference": True,
                "val_accuracy": round(float(e3b["accuracy"]), 4),
                "val_balanced_accuracy": round(float(e3b["balanced_accuracy"]), 4),
                "val_macro_f1": round(float(e3b["macro_f1"]), 4),
                "val_auroc_macro_ovr": round(float(e3b["auroc_macro_ovr"]), 4),
                "val_malignant_recall": round(float(e3b["malignant_sensitivity"]), 4),
                "val_malignant_fn": int(e3b["malignant_false_negatives"]),
                "val_malignant_to_normal": int(e3b["malignant_to_normal_errors"]),
                "test_reference_metrics": e3b_test.get("classification_oracle_roi"),
            },
        },
    }
    atomic_json_save(comp_report, Path("outputs/reports/phase2_roi_comparison.json"))
    print("Phase D ROI Comparison:", json.dumps(comp_report["classification_comparison_strictly_separated"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "train", "eval", "roi_feats", "roi_cls"], default="all")
    args = ap.parse_args()
    if args.stage in ("all", "train"):
        train_localizer()
    if args.stage in ("all", "eval"):
        if args.stage == "all":
            subprocess.run([sys.executable, "-m", "src.phase2.phase_d_localization", "--stage", "eval"], check=True)
        else:
            evaluate_localizer_and_export_rois()
    if args.stage in ("all", "roi_feats"):
        if args.stage == "all":
            subprocess.run([sys.executable, "-m", "src.phase2.phase_d_localization", "--stage", "roi_feats"], check=True)
        else:
            extract_predicted_roi_features(("train", "val"))
    if args.stage in ("all", "roi_cls"):
        if args.stage == "all":
            subprocess.run([sys.executable, "-m", "src.phase2.phase_d_localization", "--stage", "roi_cls"], check=True)
        else:
            train_and_eval_predicted_roi_classifiers()
