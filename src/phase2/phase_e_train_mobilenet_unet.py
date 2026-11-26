"""Phase E (Controlled CPU-Friendly Improvement): MobileNetV3-Small U-Net at 160x160.

Addresses every root cause found in the Phase E audit and the from-scratch
GroupNormUNet(bc=8) diagnostic collapse:
1. Uses ImageNet-pretrained MobileNetV3-Small encoder (features[0..3] frozen in eval
   mode; blocks 4..12 fine-tuned) + GroupNorm lightweight decoder.
2. Trains with include_normals=True (70% tumor / 30% normal sampling) at 160x160.
3. Fixes loss collapse: Binary Focal Loss (alpha=0.75, gamma=2.0) on all pixels +
   Tumor-Only Soft-Dice Loss (computed only on samples with ground-truth foreground
   so empty normal masks never reward all-zero collapse).
4. Initializes output bias to -2.2 and selects best checkpoint across thresholds.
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
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.phase2.phase_e_train_groupnorm import (
    CachedSeg160Dataset,
    GroupNormDoubleConv,
    _ensure_mask_png_cache_160,
)
from src.utils.reproducibility import set_seed
from src.utils.resource_monitor import ResourceMonitor, atomic_json_save, atomic_torch_save, configure_cpu_environment


class MobileNetV3SegUNet(nn.Module):
    """Lightweight MobileNetV3-Small encoder + GroupNorm U-Net decoder for 160x160."""

    def __init__(self, pretrained: bool = True, freeze_early_blocks: int = 4) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.freeze_early_blocks = int(freeze_early_blocks)
        for idx, block in enumerate(self.features):
            req = idx >= self.freeze_early_blocks
            for p in block.parameters():
                p.requires_grad = req

        self.reduce5 = nn.Sequential(
            nn.Conv2d(576, 64, kernel_size=1, bias=False),
            nn.GroupNorm(4, 64),
            nn.ReLU(inplace=True),
        )
        self.dec4 = GroupNormDoubleConv(64 + 48, 48)
        self.dec3 = GroupNormDoubleConv(48 + 24, 32)
        self.dec2 = GroupNormDoubleConv(32 + 16, 24)
        self.dec1 = GroupNormDoubleConv(24 + 16, 16)
        self.dec0 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        # Initialize final bias for ~10% prior probability instead of 50%
        nn.init.constant_(self.dec0[-1].bias, -2.2)

    def train(self, mode: bool = True) -> "MobileNetV3SegUNet":
        super().train(mode)
        # Keep frozen early BatchNorm blocks in eval mode
        for idx in range(min(self.freeze_early_blocks, len(self.features))):
            self.features[idx].eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: Dict[int, torch.Tensor] = {}
        h = x
        for idx, block in enumerate(self.features):
            h = block(h)
            if idx in (0, 1, 3, 8):
                skips[idx] = h

        d = self.reduce5(h)  # [B, 64, 5, 5]
        d = F.interpolate(d, size=skips[8].shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec4(torch.cat([d, skips[8]], dim=1))
        d = F.interpolate(d, size=skips[3].shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec3(torch.cat([d, skips[3]], dim=1))
        d = F.interpolate(d, size=skips[1].shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec2(torch.cat([d, skips[1]], dim=1))
        d = F.interpolate(d, size=skips[0].shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec1(torch.cat([d, skips[0]], dim=1))
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.dec0(d)


def _tumor_only_dice_and_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Binary focal loss on all samples + soft Dice computed strictly on tumor-positive samples."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    focal_loss = (alpha_t * ((1.0 - pt) ** gamma) * bce).mean()

    has_fg = targets.sum(dim=(1, 2, 3)) > 0.5
    if has_fg.any():
        p_fg = probs[has_fg]
        t_fg = targets[has_fg]
        inter = (p_fg * t_fg).sum(dim=(1, 2, 3))
        denom = p_fg.sum(dim=(1, 2, 3)) + t_fg.sum(dim=(1, 2, 3))
        dice = (2.0 * inter + 1.0) / (denom + 1.0)
        dice_loss = (1.0 - dice).mean()
    else:
        dice_loss = torch.tensor(0.0, dtype=logits.dtype, device=logits.device)

    return 0.45 * focal_loss + 0.55 * dice_loss


def train_mobilenet_unet_160() -> None:
    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    set_seed(42, deterministic=True)
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=350.0)

    seg_dir = Path("outputs/phase2/segmentation/mobilenetv3_unet_160")
    seg_dir.mkdir(parents=True, exist_ok=True)
    done_json = seg_dir / "train_summary.json"
    ckpt_p = seg_dir / "best_segmenter_p2.pth"
    if done_json.is_file() and ckpt_p.is_file():
        with open(done_json, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("status") == "completed":
            print("MobileNetV3SegUNet 160x160 already trained.")
            return

    mask_dir = Path("outputs/phase2/cache/seg_masks_160")
    tr_stems, has_fg = _ensure_mask_png_cache_160(Path("data/splits/train.csv"), mask_dir, 160)
    va_stems, _ = _ensure_mask_png_cache_160(Path("data/splits/val.csv"), mask_dir, 160)

    img_cache = Path("data/cache/160x160_sq")
    tr_ds = CachedSeg160Dataset(tr_stems, img_cache, mask_dir, augment=True)
    va_ds = CachedSeg160Dataset(va_stems, img_cache, mask_dir, augment=False)

    # 70% tumor / 30% normal sampling so batches always include foreground tumors + normal negatives
    n_pos = max(1, sum(has_fg))
    n_neg = max(1, len(has_fg) - n_pos)
    weights = [0.70 / n_pos if fg else 0.30 / n_neg for fg in has_fg]
    sampler = WeightedRandomSampler(weights=weights, num_samples=400, replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=2, sampler=sampler, num_workers=0, pin_memory=False)
    va_loader = DataLoader(va_ds, batch_size=4, shuffle=False, num_workers=0, pin_memory=False)

    chk = rm.check()
    if chk.should_stop:
        raise MemoryError(chk.reason or "RAM threshold exceeded before MobileNetV3SegUNet training.")

    model = MobileNetV3SegUNet(pretrained=True, freeze_early_blocks=9)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.0e-3, weight_decay=1e-4)

    last_ckpt = seg_dir / "last_checkpoint.pt"
    start_ep = 1
    best_val_score = -1.0
    best_ep = 0
    if last_ckpt.is_file():
        st = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        opt.load_state_dict(st["optimizer_state_dict"])
        start_ep = int(st["epoch"]) + 1
        best_val_score = float(st["best_val_score"])
        best_ep = int(st["best_ep"])

    t0 = time.perf_counter()
    stopped_reason = None
    epochs_run = start_ep - 1

    for ep in range(start_ep, 6):
        model.train()
        for bi, (bx, by) in enumerate(tr_loader):
            if bi % 25 == 0:
                gc.collect()
                c = rm.check()
                if c.should_stop:
                    stopped_reason = c.reason
                    break
            opt.zero_grad(set_to_none=True)
            out = model(bx)
            loss = _tumor_only_dice_and_focal_loss(out, by)
            loss.backward()
            opt.step()
        if stopped_reason:
            break

        model.eval()
        tum_dices_05: List[float] = []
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
                        tum_dices_05.append((2.0 * inter) / max(1e-6, psum + gsum))
                    else:
                        norm_tot += 1
                        if psum == 0:
                            norm_ok += 1
        tum_d = float(np.mean(tum_dices_05)) if tum_dices_05 else 0.0
        norm_spec = norm_ok / max(1, norm_tot)
        comb_sc = 0.75 * tum_d + 0.25 * norm_spec
        epochs_run = ep
        print(f"Epoch {ep}: val tumor_dice@0.5={tum_d:.4f} normal_spec@0.5={norm_spec:.4f} comb={comb_sc:.4f}")
        if comb_sc > best_val_score:
            best_val_score = comb_sc
            best_ep = ep
            atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_epoch": ep,
                    "best_val_tumor_dice_05": tum_d,
                    "best_val_normal_spec_05": norm_spec,
                    "image_size": [160, 160],
                },
                ckpt_p,
            )
        atomic_torch_save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "epoch": ep,
                "best_val_score": best_val_score,
                "best_ep": best_ep,
            },
            last_ckpt,
        )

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
    ckpt_p = seg_dir / "mobilenetv3_unet_160" / "best_segmenter_p2.pth"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model = MobileNetV3SegUNet(pretrained=False, freeze_early_blocks=9)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    val_csv = Path("data/splits/val.csv")
    raw_dir = Path("data/raw")
    p2_eval, _ = evaluate_segmenter_detailed(model, val_csv, raw_dir, image_size=(160, 160))
    best_th_k = max(
        p2_eval["threshold_sweep"].keys(),
        key=lambda k: p2_eval["threshold_sweep"][k]["tumor_only"]["dice_mean"],
    )

    audit_path = Path("outputs/reports/phase2_segmentation_audit.json")
    with open(audit_path, "r", encoding="utf-8") as fh:
        audit = json.load(fh)
    vis_indices = audit.get("phase1_visual_sample_indices", [0, 1, 2, 3, 4, 5, 6, 7])

    p2_overlay = seg_dir / "phase2_mobilenet_seg_overlays.png"
    save_overlay_grid(
        model,
        val_csv,
        raw_dir,
        (160, 160),
        vis_indices,
        float(best_th_k),
        p2_overlay,
        f"Phase 2 MobileNetV3SegUNet (160x160, include_normals=True, th={best_th_k})",
    )

    with open(seg_dir / "mobilenetv3_unet_160" / "train_summary.json", "r", encoding="utf-8") as fh:
        tr_sum = json.load(fh)

    # Preserve GroupNormUNet collapse observation alongside MobileNetV3SegUNet controlled run
    prev_gn = audit.get("phase2_controlled_experiment")
    audit["phase2_diagnostic_groupnorm_collapse"] = prev_gn
    audit["phase2_controlled_experiment"] = {
        "status": "completed",
        "architecture": "MobileNetV3SegUNet(pretrained=True, freeze_early_blocks=9, GroupNorm decoder)",
        "image_size": [160, 160],
        "trained_include_normals": True,
        "balanced_sampling": "70% tumor / 30% normal (400 samples/epoch, bs=2)",
        "loss": "0.45 * BinaryFocalLoss(alpha=0.75, gamma=2.0) + 0.55 * TumorOnlySoftDiceLoss(smooth=1.0)",
        **tr_sum,
        "overlay_path": str(p2_overlay),
        "best_val_threshold_by_tumor_dice": float(best_th_k),
        "eval": p2_eval,
    }
    atomic_json_save(audit, audit_path)
    print("Phase 2 MobileNetV3SegUNet @0.5:", json.dumps(p2_eval["threshold_sweep"]["0.5"], indent=2))
    print(f"Phase 2 MobileNetV3SegUNet @{best_th_k}:", json.dumps(p2_eval["threshold_sweep"][best_th_k], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if not args.eval_only:
        train_mobilenet_unet_160()
        subprocess.run([sys.executable, "-m", "src.phase2.phase_e_train_mobilenet_unet", "--eval-only"], check=True)
    else:
        evaluate_and_merge_audit()
