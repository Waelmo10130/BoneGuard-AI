"""Phase E (Low-RAM Controlled Improvement): GroupNormUNet at 160x160 with Normals Included.

Fixes the 4 Phase 1 segmentation root causes found in the Phase E audit:
1. Replaces BatchNorm2d (unstable at bs=1) with GroupNorm (bs=4, 160x160).
2. Trains with include_normals=True (balanced 50% tumor / 50% normal sampling).
3. Upgrades resolution from 128x128 -> 160x160 using pre-cached images & pre-rasterized
   160x160 masks (avoiding raw 3400x3400 decoding overhead, keeping RSS <260 MB).
4. Uses combined BCEWithLogitsLoss(pos_weight=8.0) + SoftDiceLoss(smooth=1.0).

Updates outputs/reports/phase2_segmentation_audit.json and saves comparison overlays.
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
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.utils.reproducibility import set_seed
from src.utils.resource_monitor import ResourceMonitor, atomic_json_save, atomic_torch_save, configure_cpu_environment

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


class GroupNormDoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        g = min(4, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GroupNormUNet(nn.Module):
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


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Batch-level micro-Dice so empty normal masks penalize FPs without rewarding all-zero collapse."""
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum()
    denom = probs.sum() + targets.sum()
    dice = (2.0 * inter + smooth) / (denom + smooth)
    return 1.0 - dice


def _ensure_mask_png_cache_160(split_csv: Path, mask_dir: Path, size: int = 160) -> Tuple[List[str], List[int]]:
    mask_dir.mkdir(parents=True, exist_ok=True)
    stems: List[str] = []
    has_fg: List[int] = []
    raw_dir = Path("data/raw")
    with open(split_csv, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            stem = Path(str(row["image_rel_path"])).stem
            stems.append(stem)
            has_ann = str(row.get("has_annotation", "")).lower() == "true"
            has_fg.append(1 if has_ann else 0)
            out_png = mask_dir / f"{stem}.png"
            if out_png.is_file():
                continue
            mask_img = Image.new("L", (size, size), 0)
            ann_rel = str(row.get("annotation_rel_path", "")).strip()
            if has_ann and ann_rel:
                jp = raw_dir / ann_rel
                if jp.is_file():
                    with open(jp, "r", encoding="utf-8") as jfh:
                        ann = json.load(jfh)
                    w0 = float(ann.get("imageWidth") or 0)
                    h0 = float(ann.get("imageHeight") or 0)
                    if w0 <= 0 or h0 <= 0:
                        with Image.open(raw_dir / str(row["image_rel_path"])) as im:
                            w0, h0 = im.size
                    sx = size / max(1.0, w0)
                    sy = size / max(1.0, h0)
                    draw = ImageDraw.Draw(mask_img)
                    for sh in ann.get("shapes", []):
                        if sh.get("shape_type") == "polygon":
                            pts = [(float(x) * sx, float(y) * sy) for x, y in sh.get("points", [])]
                            if len(pts) >= 3:
                                draw.polygon(pts, outline=255, fill=255)
            mask_img.save(out_png)
    return stems, has_fg


class CachedSeg160Dataset(Dataset):
    def __init__(self, stems: List[str], img_cache_dir: Path, mask_cache_dir: Path, augment: bool = False) -> None:
        self.stems = stems
        self.img_cache_dir = img_cache_dir
        self.mask_cache_dir = mask_cache_dir
        self.augment = augment

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        stem = self.stems[idx]
        with Image.open(self.img_cache_dir / f"{stem}.png") as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(self.mask_cache_dir / f"{stem}.png") as mm:
            msk = (np.asarray(mm.convert("L"), dtype=np.uint8) > 127).astype(np.float32)
        if self.augment and np.random.rand() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            msk = np.ascontiguousarray(msk[:, ::-1])
        x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        xt = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        mt = torch.from_numpy(np.ascontiguousarray(msk[None, :, :]))
        return xt, mt


def train_groupnorm_unet_160() -> None:
    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    set_seed(42, deterministic=True)
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=350.0)

    seg_dir = Path("outputs/phase2/segmentation/groupnorm_unet_160")
    seg_dir.mkdir(parents=True, exist_ok=True)
    done_json = seg_dir / "train_summary.json"
    ckpt_p = seg_dir / "best_segmenter_p2.pth"
    if done_json.is_file() and ckpt_p.is_file():
        with open(done_json, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("status") == "completed":
            print("GroupNormUNet 160x160 already trained.")
            return

    mask_dir = Path("outputs/phase2/cache/seg_masks_160")
    tr_stems, has_fg = _ensure_mask_png_cache_160(Path("data/splits/train.csv"), mask_dir, 160)
    va_stems, _ = _ensure_mask_png_cache_160(Path("data/splits/val.csv"), mask_dir, 160)

    img_cache = Path("data/cache/160x160_sq")
    tr_ds = CachedSeg160Dataset(tr_stems, img_cache, mask_dir, augment=True)
    va_ds = CachedSeg160Dataset(va_stems, img_cache, mask_dir, augment=False)
    n_pos = max(1, sum(has_fg))
    n_neg = max(1, len(has_fg) - n_pos)
    weights = [1.0 / n_pos if fg else 1.0 / n_neg for fg in has_fg]
    sampler = WeightedRandomSampler(weights=weights, num_samples=480, replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=4, sampler=sampler, num_workers=0, pin_memory=False)
    va_loader = DataLoader(va_ds, batch_size=4, shuffle=False, num_workers=0, pin_memory=False)

    chk = rm.check()
    if chk.should_stop:
        raise MemoryError(chk.reason or "RAM threshold exceeded before GroupNormUNet training.")

    model = GroupNormUNet(in_channels=3, classes=1, base_channels=8)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([25.0]))

    last_ckpt = seg_dir / "last_checkpoint.pt"
    start_ep = 1
    best_val_score = -1.0
    best_ep = 0
    if last_ckpt.is_file() and done_json.is_file():
        st = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        opt.load_state_dict(st["optimizer_state_dict"])
        start_ep = int(st["epoch"]) + 1
        best_val_score = float(st["best_val_tum_dice"])
        best_ep = int(st["best_ep"])

    t0 = time.perf_counter()
    stopped_reason = None
    epochs_run = start_ep - 1

    for ep in range(start_ep, 6):
        model.train()
        for bi, (bx, by) in enumerate(tr_loader):
            if bi % 25 == 0:
                c = rm.check()
                if c.should_stop:
                    stopped_reason = c.reason
                    break
            opt.zero_grad(set_to_none=True)
            out = model(bx)
            loss = 0.4 * bce(out, by) + 0.6 * _soft_dice_loss(out, by, smooth=1.0)
            loss.backward()
            opt.step()
        if stopped_reason:
            break

        # Fast val tumor-only Dice + normal FP check
        model.eval()
        tum_dices: List[float] = []
        norm_ok = 0
        norm_tot = 0
        with torch.no_grad():
            for bx, by in va_loader:
                probs = torch.sigmoid(model(bx))
                pred = (probs >= 0.5).float()
                for j in range(bx.shape[0]):
                    gsum = float(by[j].sum().item())
                    psum = float(pred[j].sum().item())
                    if gsum > 0:
                        inter = float((pred[j] * by[j]).sum().item())
                        tum_dices.append((2.0 * inter) / max(1e-6, psum + gsum))
                    else:
                        norm_tot += 1
                        if psum == 0:
                            norm_ok += 1
        tum_d = float(np.mean(tum_dices)) if tum_dices else 0.0
        norm_spec = norm_ok / max(1, norm_tot)
        comb_sc = 0.7 * tum_d + 0.3 * norm_spec
        epochs_run = ep
        print(f"Epoch {ep}: val tumor_dice={tum_d:.4f} normal_spec={norm_spec:.4f} comb={comb_sc:.4f}")
        if comb_sc > best_val_score:
            best_val_score = comb_sc
            best_ep = ep
            atomic_torch_save({"model_state_dict": model.state_dict(), "best_epoch": ep, "best_val_tumor_dice": tum_d, "best_val_normal_spec": norm_spec, "image_size": [160, 160], "base_channels": 8}, ckpt_p)
        atomic_torch_save({"model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(), "epoch": ep, "best_val_tum_dice": best_val_score, "best_ep": best_ep}, last_ckpt)

    summary = {
        "status": "stopped" if stopped_reason else "completed",
        "stopped_reason": stopped_reason,
        "epochs_completed": epochs_run,
        "best_epoch": best_ep,
        "best_val_comb_score": round(best_val_score, 4),
        "train_time_sec": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_p),
    }
    atomic_json_save(summary, done_json)
    if stopped_reason:
        raise MemoryError(stopped_reason)


def evaluate_and_merge_audit() -> None:
    from src.phase2.phase_e_segmentation import evaluate_segmenter_detailed, save_overlay_grid

    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    seg_dir = Path("outputs/phase2/segmentation")
    ckpt_p = seg_dir / "groupnorm_unet_160" / "best_segmenter_p2.pth"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    bc = int(ck.get("base_channels", 8))
    model = GroupNormUNet(in_channels=3, classes=1, base_channels=bc)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    val_csv = Path("data/splits/val.csv")
    raw_dir = Path("data/raw")
    p2_eval, p2_samples = evaluate_segmenter_detailed(model, val_csv, raw_dir, image_size=(160, 160))
    best_th_k = max(
        p2_eval["threshold_sweep"].keys(),
        key=lambda k: p2_eval["threshold_sweep"][k]["tumor_only"]["dice_mean"],
    )

    audit_path = Path("outputs/reports/phase2_segmentation_audit.json")
    with open(audit_path, "r", encoding="utf-8") as fh:
        audit = json.load(fh)
    vis_indices = audit.get("phase1_visual_sample_indices", [0, 1, 2, 3, 4, 5, 6, 7])

    p2_overlay = seg_dir / "phase2_groupnorm_seg_overlays.png"
    save_overlay_grid(
        model,
        val_csv,
        raw_dir,
        (160, 160),
        vis_indices,
        float(best_th_k),
        p2_overlay,
        f"Phase 2 GroupNormUNet (bc={bc}, 160x160, include_normals=True, bs=4, th={best_th_k})",
    )

    with open(seg_dir / "groupnorm_unet_160" / "train_summary.json", "r", encoding="utf-8") as fh:
        tr_sum = json.load(fh)

    audit["phase2_controlled_experiment"] = {
        "status": "completed",
        "architecture": "GroupNormUNet(in_channels=3, classes=1, base_channels=8)",
        "image_size": [160, 160],
        "trained_include_normals": True,
        "balanced_tumor_normal_sampling": True,
        "trained_batch_size": 4,
        "loss": "0.4 * BCEWithLogitsLoss(pos_weight=25.0) + 0.6 * BatchMicroSoftDiceLoss(smooth=1.0)",
        **tr_sum,
        "overlay_path": str(p2_overlay),
        "best_val_threshold_by_tumor_dice": float(best_th_k),
        "eval": p2_eval,
    }
    atomic_json_save(audit, audit_path)
    print("Phase 2 GroupNormUNet @0.5:", json.dumps(p2_eval["threshold_sweep"]["0.5"], indent=2))
    print(f"Phase 2 GroupNormUNet @{best_th_k}:", json.dumps(p2_eval["threshold_sweep"][best_th_k], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if not args.eval_only:
        train_groupnorm_unet_160()
        subprocess.run([sys.executable, "-m", "src.phase2.phase_e_train_groupnorm", "--eval-only"], check=True)
    else:
        evaluate_and_merge_audit()
