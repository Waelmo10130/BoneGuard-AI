"""Training, evaluation, and GT-vs-Prediction visualization CLI for BoneGuard AI tumor segmentation."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD, denormalize_tensor
from src.segmentation.dataset import (
    BTXRDSegmentationDataset,
    SegmentationDatasetStats,
    build_seg_eval_transform,
    build_seg_train_transform,
)
from src.segmentation.model import build_segmentation_model
from src.utils.device import (
    amp_autocast,
    clear_device_cache,
    create_grad_scaler,
    get_device,
    get_device_info,
    get_device_memory_info,
    is_amp_supported,
    pin_memory_enabled,
    recommend_batch_size,
    recommend_num_workers,
)
from src.utils.logging import configure_logging, get_logger
from src.utils.reproducibility import get_reproducibility_state, get_torch_generator, seed_worker, set_seed
from src.utils.resource_monitor import ResourceMonitor, atomic_json_save, atomic_torch_save

logger = get_logger("boneguard.segmentation.train")


class SoftDiceLoss(nn.Module):
    """Differentiable per-sample Soft Dice loss for binary or multi-class segmentation."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape[1] == 1:
            probs = torch.sigmoid(logits)
            tgt = targets.float()
            if tgt.ndim == 3:
                tgt = tgt.unsqueeze(1)
            probs_flat = probs.flatten(start_dim=1)
            tgt_flat = tgt.flatten(start_dim=1)
            inter = (probs_flat * tgt_flat).sum(dim=1)
            denom = probs_flat.sum(dim=1) + tgt_flat.sum(dim=1)
            dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
            return 1.0 - dice.mean()

        probs = torch.softmax(logits, dim=1)
        num_classes = logits.shape[1]
        tgt_onehot = torch.nn.functional.one_hot(targets.long(), num_classes=num_classes)
        tgt_onehot = tgt_onehot.permute(0, 3, 1, 2).float()
        # Exclude background channel 0 when computing foreground macro dice if present
        start_ch = 1 if num_classes > 1 else 0
        probs_fg = probs[:, start_ch:].flatten(start_dim=2)
        tgt_fg = tgt_onehot[:, start_ch:].flatten(start_dim=2)
        inter = (probs_fg * tgt_fg).sum(dim=2)
        denom = probs_fg.sum(dim=2) + tgt_fg.sum(dim=2)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class CombinedSegmentationLoss(nn.Module):
    """Weighted combination of Soft Dice loss and BCEWithLogitsLoss (or CrossEntropyLoss)."""

    def __init__(
        self,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        classes: int = 1,
    ) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.classes = int(classes)
        self.dice = SoftDiceLoss()
        self.ce: nn.Module = (
            nn.BCEWithLogitsLoss() if self.classes == 1 else nn.CrossEntropyLoss()
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        dice_loss = self.dice(logits, targets)
        if self.classes == 1:
            tgt = targets.float()
            if tgt.ndim == 3:
                tgt = tgt.unsqueeze(1)
            ce_loss = self.ce(logits, tgt)
        else:
            ce_loss = self.ce(logits, targets.long())
        return self.dice_weight * dice_loss + self.bce_weight * ce_loss


def _extract_surface_mask(binary_mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel boundary mask from a 2D binary array."""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    if mask_u8.sum() == 0:
        return mask_u8
    if cv2 is not None:
        kernel = np.ones((3, 3), dtype=np.uint8)
        eroded = cv2.erode(mask_u8, kernel, iterations=1)
    else:
        from scipy.ndimage import binary_erosion  # type: ignore[import-not-found]

        eroded = binary_erosion(mask_u8 > 0, structure=np.ones((3, 3), dtype=bool), border_value=0).astype(
            np.uint8
        )
    border = mask_u8 - eroded
    if border.sum() == 0:
        return mask_u8
    return border


def compute_hd95(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Optional[float]:
    """Compute symmetric 95th-percentile Hausdorff Distance in pixels.

    Returns 0.0 when both masks are empty, and None when exactly one mask is empty.
    """
    pred_bin = pred_mask > 0
    gt_bin = gt_mask > 0
    pred_any = bool(pred_bin.any())
    gt_any = bool(gt_bin.any())

    if not pred_any and not gt_any:
        return 0.0
    if pred_any != gt_any:
        return None

    pred_border = _extract_surface_mask(pred_bin)
    gt_border = _extract_surface_mask(gt_bin)

    try:
        from scipy.ndimage import distance_transform_edt  # type: ignore[import-not-found]

        dt_gt = distance_transform_edt(~(gt_border > 0))
        dt_pred = distance_transform_edt(~(pred_border > 0))
    except ImportError:
        dt_gt = cv2.distanceTransform((1 - gt_border).astype(np.uint8), cv2.DIST_L2, 5)
        dt_pred = cv2.distanceTransform((1 - pred_border).astype(np.uint8), cv2.DIST_L2, 5)

    d_pred_to_gt = dt_gt[pred_border > 0]
    d_gt_to_pred = dt_pred[gt_border > 0]
    all_dists = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    if all_dists.size == 0:
        return 0.0
    return float(np.percentile(all_dists, 95))


def compute_sample_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> Dict[str, Any]:
    """Compute Dice, IoU, Precision, Recall, and HD95 for a single binary mask pair."""
    pred_b = pred_mask > 0
    gt_b = gt_mask > 0

    tp = int(np.logical_and(pred_b, gt_b).sum())
    fp = int(np.logical_and(pred_b, ~gt_b).sum())
    fn = int(np.logical_and(~pred_b, gt_b).sum())

    pred_sum = tp + fp
    gt_sum = tp + fn

    if pred_sum == 0 and gt_sum == 0:
        dice = 1.0
        iou = 1.0
        precision = 1.0
        recall = 1.0
    else:
        dice = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        iou = tp / max(1, tp + fp + fn)
        precision = tp / pred_sum if pred_sum > 0 else 0.0
        recall = tp / gt_sum if gt_sum > 0 else 0.0

    hd95 = compute_hd95(pred_b, gt_b)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "hd95": hd95,
        "gt_non_empty": gt_sum > 0,
        "pred_non_empty": pred_sum > 0,
    }


def _aggregate_metric_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {
            "count": 0,
            "dice": 0.0,
            "iou": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "hd95": None,
            "hd95_undefined_count": 0,
        }
    hd95_vals = [r["hd95"] for r in records if r["hd95"] is not None]
    undef_count = sum(1 for r in records if r["hd95"] is None)
    return {
        "count": len(records),
        "dice": float(np.mean([r["dice"] for r in records])),
        "iou": float(np.mean([r["iou"] for r in records])),
        "precision": float(np.mean([r["precision"] for r in records])),
        "recall": float(np.mean([r["recall"] for r in records])),
        "hd95": float(np.mean(hd95_vals)) if hd95_vals else None,
        "hd95_undefined_count": int(undef_count),
    }


def _logits_to_foreground_probs(logits: torch.Tensor) -> torch.Tensor:
    if logits.shape[1] == 1:
        return torch.sigmoid(logits[:, 0])
    probs = torch.softmax(logits, dim=1)
    return 1.0 - probs[:, 0]


def _targets_to_binary_masks(targets: torch.Tensor) -> np.ndarray:
    arr = targets.detach().cpu().numpy()
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return (arr > 0).astype(np.uint8)


@torch.no_grad()
def evaluate_segmentation(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
    amp_enabled: bool = False,
    max_steps: Optional[int] = None,
    collect_visual_samples: int = 0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate segmentation model on a DataLoader and optionally collect visual samples."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_records: List[Dict[str, Any]] = []
    visual_samples: List[Dict[str, Any]] = []

    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        images, masks = batch[0], batch[1]
        images = images.to(device, non_blocking=True)
        masks_dev = masks.to(device, non_blocking=True)

        with amp_autocast(device=device, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, masks_dev)

        total_loss += float(loss.item())
        num_batches += 1

        probs_np = _logits_to_foreground_probs(logits).detach().cpu().numpy()
        gt_np = _targets_to_binary_masks(masks)
        pred_np = (probs_np >= threshold).astype(np.uint8)

        for i in range(pred_np.shape[0]):
            rec = compute_sample_segmentation_metrics(pred_np[i], gt_np[i])
            all_records.append(rec)

            if collect_visual_samples > 0 and len(visual_samples) < collect_visual_samples:
                # Prioritize tumor samples first so the grid showcases lesion masks
                if rec["gt_non_empty"] or len(visual_samples) >= max(1, collect_visual_samples - 2):
                    visual_samples.append(
                        {
                            "image_tensor": images[i].detach().cpu(),
                            "gt_mask": gt_np[i],
                            "pred_prob": probs_np[i],
                            "pred_mask": pred_np[i],
                            "dice": rec["dice"],
                            "iou": rec["iou"],
                            "gt_non_empty": rec["gt_non_empty"],
                        }
                    )

    tumor_records = [r for r in all_records if r["gt_non_empty"]]
    normal_records = [r for r in all_records if not r["gt_non_empty"]]

    all_agg = _aggregate_metric_records(all_records)
    tumor_agg = _aggregate_metric_records(tumor_records)
    normal_agg = _aggregate_metric_records(normal_records)

    summary = {
        "loss": total_loss / max(1, num_batches),
        "all_samples": all_agg,
        "tumor_only": tumor_agg,
        "normal_only": normal_agg,
        "primary_dice": tumor_agg["dice"] if tumor_agg["count"] > 0 else all_agg["dice"],
    }
    return summary, visual_samples


def save_comparison_grid(
    samples: Sequence[Dict[str, Any]],
    output_path: Path,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> Optional[Path]:
    """Render GT-vs-Prediction comparison grid and save to PNG."""
    if not samples:
        logger.warning("No evaluation samples available to render segmentation comparison grid.")
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.2 * n_rows), squeeze=False)
    col_titles = ["Input X-Ray", "Ground Truth Overlay", "Predicted Overlay", "TP / FP / FN Map"]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=11, fontweight="bold")

    for row_idx, sample in enumerate(samples):
        rgb = denormalize_tensor(sample["image_tensor"], mean=mean, std=std)
        gt = sample["gt_mask"] > 0
        pred = sample["pred_mask"] > 0

        gt_overlay = rgb.copy()
        gt_overlay[gt] = (0.55 * gt_overlay[gt] + 0.45 * np.array([40, 210, 90])).astype(np.uint8)

        pred_overlay = rgb.copy()
        pred_overlay[pred] = (0.55 * pred_overlay[pred] + 0.45 * np.array([230, 60, 60])).astype(np.uint8)

        err_map = rgb.copy()
        tp = np.logical_and(gt, pred)
        fp = np.logical_and(~gt, pred)
        fn = np.logical_and(gt, ~pred)
        err_map[tp] = (0.45 * err_map[tp] + 0.55 * np.array([40, 210, 90])).astype(np.uint8)
        err_map[fp] = (0.45 * err_map[fp] + 0.55 * np.array([235, 60, 60])).astype(np.uint8)
        err_map[fn] = (0.45 * err_map[fn] + 0.55 * np.array([60, 120, 240])).astype(np.uint8)

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 1].imshow(gt_overlay)
        axes[row_idx, 2].imshow(pred_overlay)
        axes[row_idx, 3].imshow(err_map)

        kind = "Tumor" if sample["gt_non_empty"] else "Normal"
        axes[row_idx, 0].set_ylabel(f"{kind}\nDice={sample['dice']:.3f}\nIoU={sample['iou']:.3f}", fontsize=9)
        for col_idx in range(4):
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])

    fig.suptitle(
        "BoneGuard AI Segmentation: GT vs Prediction (Green=TP, Red=FP, Blue=FN)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved segmentation comparison figure to %s", output_path)
    return output_path


def _parse_imgsz(value: Optional[str], fallback: Sequence[int]) -> Tuple[int, int]:
    if value is None:
        return int(fallback[0]), int(fallback[1])
    raw = str(value).strip().lower()
    if "x" in raw:
        parts = raw.split("x", 1)
        return int(parts[0]), int(parts[1])
    if "," in raw:
        parts = raw.split(",", 1)
        return int(parts[0]), int(parts[1])
    side = int(raw)
    return side, side


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _build_subset_loader(
    dataset: BTXRDSegmentationDataset,
    max_samples: Optional[int],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_mem: bool,
    seed: int,
) -> DataLoader:
    ds_target: Any = dataset
    if max_samples is not None and max_samples < len(dataset):
        ds_target = Subset(dataset, list(range(max_samples)))
    generator = get_torch_generator(seed) if shuffle else None
    worker_init = seed_worker if (shuffle and num_workers > 0) else None
    return DataLoader(
        ds_target,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_mem,
        worker_init_fn=worker_init,
        generator=generator,
    )


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    cuda_oom = hasattr(torch.cuda, "OutOfMemoryError") and isinstance(
        exc, torch.cuda.OutOfMemoryError
    )
    return cuda_oom or "out of memory" in msg


def _write_history_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _run_seg_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    grad_accum_steps: int,
    max_steps: Optional[int],
) -> Tuple[float, int]:
    """Run one training epoch; propagates OOM exceptions for batch-size halving recovery."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    steps_done = 0

    for step, (images, masks) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break

        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with amp_autocast(device=device, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, masks)
            scaled_loss = loss / grad_accum_steps

        if amp_enabled:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        running_loss += float(loss.item())
        steps_done += 1

        is_accum_boundary = (
            ((step + 1) % grad_accum_steps == 0)
            or (max_steps is not None and (step + 1) == max_steps)
            or ((step + 1) == len(loader))
        )
        if is_accum_boundary:
            if amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return running_loss / max(1, steps_done), steps_done


def train_segmentation(
    config_path: str = "configs/segmentation.yaml",
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    imgsz_override: Optional[str] = None,
    encoder_override: Optional[str] = None,
    lr_override: Optional[float] = None,
    device_override: Optional[str] = None,
    max_steps: Optional[int] = None,
    subset: Optional[int] = None,
    val_subset: Optional[int] = None,
    output_dir: Optional[str] = None,
    resume_path: Optional[str] = None,
    no_pretrained: bool = False,
    skip_test: bool = False,
    base_channels_override: Optional[int] = None,
    include_normals_override: Optional[bool] = None,
    resource_monitor_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run end-to-end U-Net segmentation training, evaluation, and reporting."""
    cfg = load_config(config_path)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    aug_cfg = cfg.get("augmentation", {})
    train_cfg = cfg["training"]
    paths_cfg = dict(cfg["paths"])

    if output_dir is not None:
        out_root = Path(output_dir)
        paths_cfg["checkpoint_path"] = str(out_root / "best_segmenter.pth")
        paths_cfg["last_checkpoint_path"] = str(out_root / "last_segmenter.pth")
        paths_cfg["config_save_path"] = str(out_root / "segmentation_config.json")
        paths_cfg["metrics_path"] = str(out_root / "segmentation_metrics.json")
        paths_cfg["history_path"] = str(out_root / "segmentation_history.csv")
        paths_cfg["comparison_figure_path"] = str(out_root / "segmentation_comparison.png")
        paths_cfg["log_dir"] = str(out_root)

    configure_logging(log_dir=paths_cfg.get("log_dir", "outputs/logs"), log_filename="segmentation.log")
    seed = int(train_cfg.get("seed", 42))
    set_seed(seed, deterministic=True, warn_only=True)

    device = get_device(device_override or train_cfg.get("device", "auto"))
    dev_info = get_device_info(device)
    mem_info = get_device_memory_info(device)
    logger.info("Hardware info: %s", dev_info.to_dict())
    logger.info("Memory info: %s", mem_info)

    image_size = _parse_imgsz(imgsz_override, data_cfg.get("image_size", [256, 256]))
    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 25))
    cfg_batch = int(batch_size_override if batch_size_override is not None else train_cfg.get("batch_size", 8))
    batch_size = (
        cfg_batch
        if batch_size_override is not None
        else recommend_batch_size(default_gpu_batch=cfg_batch, default_cpu_batch=min(cfg_batch, 8), device=device)
    )
    num_workers = recommend_num_workers(
        max_workers=int(train_cfg.get("num_workers", 0)),
        device=device,
    )
    encoder_name = encoder_override or model_cfg.get("encoder_name", "resnet18")
    encoder_weights = None if no_pretrained else model_cfg.get("encoder_weights", "imagenet")
    in_channels = int(model_cfg.get("in_channels", 3))
    classes = int(model_cfg.get("classes", 1))
    class_mode = str(model_cfg.get("class_mode", "binary"))
    keep_aspect_ratio = bool(data_cfg.get("keep_aspect_ratio", False))
    mean = list(data_cfg.get("mean", list(IMAGENET_MEAN)))
    std = list(data_cfg.get("std", list(IMAGENET_STD)))
    lr = float(lr_override if lr_override is not None else train_cfg.get("learning_rate", 5e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_accum_steps = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    threshold = float(train_cfg.get("threshold", 0.5))
    amp_requested = bool(train_cfg.get("amp", True))
    amp_enabled = amp_requested and is_amp_supported(device)
    logger.info(
        "Training config: encoder=%s, imgsz=%s, batch_size=%d, grad_accum=%d, epochs=%d, lr=%.2e, amp=%s",
        encoder_name,
        image_size,
        batch_size,
        grad_accum_steps,
        epochs,
        lr,
        amp_enabled,
    )

    splits_dir = Path(data_cfg.get("splits_dir", "data/splits"))
    raw_dir = Path(data_cfg.get("raw_dir", "data/raw"))
    binary = classes == 1 or class_mode == "binary"
    train_include_normals = (
        bool(include_normals_override)
        if include_normals_override is not None
        else bool(data_cfg.get("include_normals", True))
    )
    eval_include_normals = bool(data_cfg.get("include_normals", True))
    base_channels = int(
        base_channels_override
        if base_channels_override is not None
        else model_cfg.get("base_channels", 32)
    )

    train_tf = build_seg_train_transform(
        image_size=image_size,
        keep_aspect_ratio=keep_aspect_ratio,
        mean=mean,
        std=std,
        binary=binary,
        horizontal_flip_prob=float(aug_cfg.get("horizontal_flip_prob", 0.5)),
        rotation_limit=int(aug_cfg.get("rotation_limit", 10)),
        scale_limit=float(aug_cfg.get("scale_limit", 0.05)),
        translate_limit=float(aug_cfg.get("translate_limit", 0.03)),
        brightness_contrast_prob=float(aug_cfg.get("brightness_contrast_prob", 0.3)),
    )
    eval_tf = build_seg_eval_transform(
        image_size=image_size,
        keep_aspect_ratio=keep_aspect_ratio,
        mean=mean,
        std=std,
        binary=binary,
    )

    train_ds = BTXRDSegmentationDataset(
        splits_dir / "train.csv",
        raw_dir=raw_dir,
        image_size=image_size,
        keep_aspect_ratio=keep_aspect_ratio,
        class_mode=class_mode,
        classes=classes,
        include_normals=train_include_normals,
        skip_tumor_without_polygons=bool(data_cfg.get("skip_tumor_without_polygons", True)),
        fallback_to_rectangle=bool(data_cfg.get("fallback_to_rectangle", False)),
        transform=train_tf,
        mean=mean,
        std=std,
    )
    val_ds = BTXRDSegmentationDataset(
        splits_dir / "val.csv",
        raw_dir=raw_dir,
        image_size=image_size,
        keep_aspect_ratio=keep_aspect_ratio,
        class_mode=class_mode,
        classes=classes,
        include_normals=eval_include_normals,
        skip_tumor_without_polygons=bool(data_cfg.get("skip_tumor_without_polygons", True)),
        fallback_to_rectangle=bool(data_cfg.get("fallback_to_rectangle", False)),
        transform=eval_tf,
        mean=mean,
        std=std,
    )
    test_ds = BTXRDSegmentationDataset(
        splits_dir / "test.csv",
        raw_dir=raw_dir,
        image_size=image_size,
        keep_aspect_ratio=keep_aspect_ratio,
        class_mode=class_mode,
        classes=classes,
        include_normals=eval_include_normals,
        skip_tumor_without_polygons=bool(data_cfg.get("skip_tumor_without_polygons", True)),
        fallback_to_rectangle=bool(data_cfg.get("fallback_to_rectangle", False)),
        transform=eval_tf,
        mean=mean,
        std=std,
    )

    split_stats: Dict[str, SegmentationDatasetStats] = {
        "train": train_ds.stats,
        "val": val_ds.stats,
        "test": test_ds.stats,
    }
    for name, st in split_stats.items():
        logger.info("Split %-5s stats: %s", name, st)

    resolved_val_subset: Optional[int] = subset if val_subset is None else (None if val_subset <= 0 else val_subset)
    pin_mem = pin_memory_enabled(device)
    train_loader = _build_subset_loader(train_ds, subset, batch_size, True, num_workers, pin_mem, seed)
    val_loader = _build_subset_loader(val_ds, resolved_val_subset, batch_size, False, num_workers, pin_mem, seed)
    test_loader = _build_subset_loader(test_ds, resolved_val_subset, batch_size, False, num_workers, pin_mem, seed)

    model, model_meta = build_segmentation_model(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        base_channels=base_channels,
    )
    model = model.to(device)
    logger.info("Initialized segmentation model: %s", model_meta)

    criterion = CombinedSegmentationLoss(
        dice_weight=float(train_cfg.get("dice_weight", 0.5)),
        bce_weight=float(train_cfg.get("bce_weight", 0.5)),
        classes=classes,
    )

    opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
    if opt_name == "adam":
        optimizer: torch.optim.Optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
    min_lr = float(train_cfg.get("min_lr", 1e-6))
    if sched_name == "plateau":
        scheduler: Any = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2, min_lr=min_lr
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=min_lr
        )

    scaler = create_grad_scaler(device=device, enabled=amp_enabled)
    patience = int(train_cfg.get("early_stopping_patience", 6))
    oom_recovery = bool(train_cfg.get("oom_recovery", True))

    checkpoint_path = Path(paths_cfg.get("checkpoint_path", "models/best_segmenter.pth"))
    last_checkpoint_path = Path(
        paths_cfg.get("last_checkpoint_path", str(checkpoint_path.parent / "last_segmenter.pth"))
    )
    config_save_path = Path(paths_cfg.get("config_save_path", "models/segmentation_config.json"))
    metrics_path = Path(paths_cfg.get("metrics_path", "outputs/reports/segmentation_metrics.json"))
    history_path = Path(paths_cfg.get("history_path", "outputs/logs/segmentation_history.csv"))
    figure_path = Path(paths_cfg.get("comparison_figure_path", "outputs/figures/segmentation_comparison.png"))

    for p in (checkpoint_path, last_checkpoint_path, config_save_path, metrics_path, history_path, figure_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    model_version = (
        f"unet-{model_meta['encoder_name']}-{image_size[0]}x{image_size[1]}"
        f"-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    )

    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    history_rows: List[Dict[str, Any]] = []
    oom_events = 0
    resumed_from: Optional[str] = None
    stopped_reason: Optional[str] = None
    rm_cfg = resource_monitor_cfg if isinstance(resource_monitor_cfg, dict) else cfg.get("resource_monitor")
    has_explicit_rm = isinstance(rm_cfg, dict)
    rm_dict = rm_cfg if isinstance(rm_cfg, dict) else {}
    resource_monitor = ResourceMonitor(
        warn_ram_percent=float(rm_dict.get("warn_ram_percent", 80.0)),
        stop_ram_percent=float(rm_dict.get("stop_ram_percent", 85.0 if has_explicit_rm else 92.0)),
        min_available_ram_mb=float(rm_dict.get("min_available_ram_mb", 350.0)),
    )

    if isinstance(resume_path, str) and resume_path.strip().lower() == "auto":
        resume_path = str(last_checkpoint_path) if last_checkpoint_path.is_file() else None

    if resume_path is not None and str(resume_path).strip():
        resume_file = Path(resume_path)
        if not resume_file.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found at '{resume_file}'")
        resume_ckpt = torch.load(resume_file, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        if resume_ckpt.get("optimizer_state_dict"):
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        if resume_ckpt.get("scheduler_state_dict") and scheduler is not None:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if resume_ckpt.get("scaler_state_dict") and amp_enabled:
            scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
        rng_states = resume_ckpt.get("rng_states") or {}
        try:
            if "python" in rng_states:
                random.setstate(rng_states["python"])
            if "numpy" in rng_states:
                np.random.set_state(rng_states["numpy"])
            if "torch" in rng_states:
                torch.set_rng_state(rng_states["torch"])
        except Exception as exc:
            logger.warning("Failed to restore segmentation RNG state: %s", exc)
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        best_val_dice = float(resume_ckpt.get("best_score", resume_ckpt.get("best_val_dice", -1.0)))
        best_epoch = int(resume_ckpt.get("best_epoch", 0))
        epochs_without_improve = int(resume_ckpt.get("epochs_without_improve", 0))
        history_rows = list(resume_ckpt.get("history", []))
        if resume_ckpt.get("model_version"):
            model_version = str(resume_ckpt["model_version"])
        resumed_from = str(resume_file)
        logger.info(
            "Resumed segmentation training from %s (next_epoch=%d, best_val_tumor_dice=%.4f)",
            resume_file,
            start_epoch,
            best_val_dice,
        )

    def _build_seg_last_payload(ep_num: int) -> Dict[str, Any]:
        return {
            "epoch": ep_num,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if amp_enabled else None,
            "best_score": best_val_dice,
            "best_epoch": best_epoch,
            "epochs_without_improve": epochs_without_improve,
            "history": history_rows,
            "model_meta": model_meta,
            "image_size": list(image_size),
            "keep_aspect_ratio": keep_aspect_ratio,
            "class_mode": class_mode,
            "classes": classes,
            "in_channels": in_channels,
            "mean": mean,
            "std": std,
            "threshold": threshold,
            "model_version": model_version,
            "batch_size": batch_size,
            "rng_states": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            },
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    train_start = time.perf_counter()
    if start_epoch > epochs:
        logger.info(
            "Checkpoint already completed epoch %d >= target epochs=%d; skipping to final evaluation.",
            start_epoch - 1,
            epochs,
        )

    try:
        for epoch in range(start_epoch, epochs + 1):
            res_chk = resource_monitor.check()
            if res_chk.should_stop:
                stopped_reason = res_chk.reason
                atomic_torch_save(_build_seg_last_payload(max(0, epoch - 1)), last_checkpoint_path)
                logger.warning("Stopping segmentation training gracefully before epoch %d: %s", epoch, stopped_reason)
                break
            epoch_start = time.perf_counter()
            while True:
                try:
                    train_loss, _ = _run_seg_train_epoch(
                        model=model,
                        loader=train_loader,
                        criterion=criterion,
                        optimizer=optimizer,
                        scaler=scaler,
                        device=device,
                        amp_enabled=amp_enabled,
                        grad_accum_steps=grad_accum_steps,
                        max_steps=max_steps,
                    )
                    break
                except Exception as exc:
                    if oom_recovery and _is_oom_error(exc) and batch_size > 1:
                        oom_events += 1
                        new_bs = max(1, batch_size // 2)
                        logger.warning(
                            "OOM encountered at epoch %d batch_size=%d (%s). Halving to batch_size=%d and rebuilding loaders.",
                            epoch,
                            batch_size,
                            exc,
                            new_bs,
                        )
                        batch_size = new_bs
                        optimizer.zero_grad(set_to_none=True)
                        clear_device_cache(device)
                        train_loader = _build_subset_loader(
                            train_ds, subset, batch_size, True, num_workers, pin_mem, seed + epoch
                        )
                        val_loader = _build_subset_loader(
                            val_ds, resolved_val_subset, batch_size, False, num_workers, pin_mem, seed
                        )
                        test_loader = _build_subset_loader(
                            test_ds, resolved_val_subset, batch_size, False, num_workers, pin_mem, seed
                        )
                    else:
                        raise

            val_summary, _ = evaluate_segmentation(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                threshold=threshold,
                amp_enabled=amp_enabled,
                max_steps=max_steps,
            )
            val_dice = float(val_summary["primary_dice"])
            val_all_dice = float(val_summary["all_samples"]["dice"])
            val_tumor_iou = float(val_summary["tumor_only"]["iou"])

            if sched_name == "plateau":
                scheduler.step(val_dice)
            else:
                scheduler.step()

            current_lr = float(optimizer.param_groups[0]["lr"])
            epoch_time = time.perf_counter() - epoch_start

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(float(val_summary["loss"]), 6),
                "val_tumor_dice": round(val_dice, 6),
                "val_all_dice": round(val_all_dice, 6),
                "val_tumor_iou": round(val_tumor_iou, 6),
                "batch_size": batch_size,
                "lr": current_lr,
                "epoch_time_sec": round(epoch_time, 2),
            }
            history_rows.append(row)
            _write_history_csv(history_path, history_rows)
            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_tumor_dice=%.4f | val_all_dice=%.4f | bs=%d | lr=%.2e | %.2fs",
                epoch,
                epochs,
                train_loss,
                val_summary["loss"],
                val_dice,
                val_all_dice,
                batch_size,
                current_lr,
                epoch_time,
            )

            improved = val_dice > best_val_dice
            if improved:
                best_val_dice = val_dice
                best_epoch = epoch
                epochs_without_improve = 0
                checkpoint_payload = {
                    "model_state_dict": model.state_dict(),
                    "model_meta": model_meta,
                    "image_size": list(image_size),
                    "keep_aspect_ratio": keep_aspect_ratio,
                    "class_mode": class_mode,
                    "classes": classes,
                    "in_channels": in_channels,
                    "mean": mean,
                    "std": std,
                    "threshold": threshold,
                    "best_epoch": best_epoch,
                    "best_val_dice": best_val_dice,
                    "model_version": model_version,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                atomic_torch_save(checkpoint_payload, checkpoint_path)
                logger.info("Saved best checkpoint to %s (val_tumor_dice=%.4f)", checkpoint_path, best_val_dice)
            else:
                epochs_without_improve += 1

            atomic_torch_save(_build_seg_last_payload(epoch), last_checkpoint_path)

            res_chk_end = resource_monitor.check()
            if res_chk_end.should_stop:
                stopped_reason = res_chk_end.reason
                logger.warning("Stopping segmentation training gracefully after epoch %d: %s", epoch, stopped_reason)
                break

            if not improved and epochs_without_improve >= patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", patience)
                break
    except KeyboardInterrupt:
        completed_ep = history_rows[-1]["epoch"] if history_rows else max(0, start_epoch - 1)
        atomic_torch_save(_build_seg_last_payload(int(completed_ep)), last_checkpoint_path)
        stopped_reason = "KeyboardInterrupt (Ctrl+C)"
        logger.warning("Segmentation interrupted by Ctrl+C. Saved atomic checkpoint to %s", last_checkpoint_path)

    total_train_time = time.perf_counter() - train_start

    # Ensure training history CSV is flushed on disk
    _write_history_csv(history_path, history_rows)

    # Save segmentation_config.json for inference parity
    inference_config = {
        "model_version": model_version,
        "architecture": model_meta["architecture"],
        "backend": model_meta["backend"],
        "encoder_name": model_meta["encoder_name"],
        "in_channels": in_channels,
        "classes": classes,
        "class_mode": class_mode,
        "image_size": list(image_size),
        "keep_aspect_ratio": keep_aspect_ratio,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "checkpoint_path": str(checkpoint_path),
        "best_epoch": best_epoch,
        "best_val_tumor_dice": best_val_dice,
        "modality": "xray",
    }
    atomic_json_save(inference_config, config_save_path)

    # Reload best weights for final validation/test metrics and comparison figure
    if checkpoint_path.is_file():
        best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])

    val_eval_start = time.perf_counter()
    final_val_summary, val_visuals = evaluate_segmentation(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        threshold=threshold,
        amp_enabled=amp_enabled,
        max_steps=max_steps,
        collect_visual_samples=6 if skip_test else 0,
    )
    final_val_eval_sec = time.perf_counter() - val_eval_start

    if skip_test:
        final_test_summary = None
        visual_samples = val_visuals
    else:
        final_test_summary, test_visuals = evaluate_segmentation(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
            amp_enabled=amp_enabled,
            max_steps=max_steps,
            collect_visual_samples=6,
        )
        visual_samples = test_visuals

    saved_figure = save_comparison_grid(visual_samples, figure_path, mean=mean, std=std)

    metrics_payload = {
        "status": "stopped_early_resource_or_interrupt" if stopped_reason else "completed",
        "stopped_reason": stopped_reason,
        "model_version": model_version,
        "model_meta": model_meta,
        "hardware": dev_info.to_dict(),
        "resource_monitor": resource_monitor.summary(),
        "reproducibility": get_reproducibility_state(seed),
        "training_summary": {
            "epochs_configured": epochs,
            "epochs_ran": len(history_rows),
            "best_epoch": best_epoch,
            "best_val_tumor_dice": best_val_dice,
            "total_train_time_sec": round(total_train_time, 2),
            "final_val_eval_time_sec": round(final_val_eval_sec, 2),
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "image_size": list(image_size),
            "threshold": threshold,
            "amp_enabled": amp_enabled,
            "oom_events": oom_events,
            "max_steps_cap": max_steps,
            "subset_cap": subset,
            "val_subset_cap": resolved_val_subset,
            "resumed_from": resumed_from,
        },
        "dataset_stats": {
            split: {
                "total_rows": st.total_rows,
                "included_samples": st.included_samples,
                "normal_samples": st.normal_samples,
                "tumor_samples": st.tumor_samples,
                "skipped_tumor_missing_json": st.skipped_tumor_missing_json,
                "skipped_tumor_no_polygons": st.skipped_tumor_no_polygons,
                "total_polygons": st.total_polygons,
            }
            for split, st in split_stats.items()
        },
        "validation_metrics": final_val_summary,
        "test_metrics": final_test_summary,
        "artifacts": {
            "checkpoint_path": str(checkpoint_path),
            "last_checkpoint_path": str(last_checkpoint_path),
            "config_save_path": str(config_save_path),
            "history_path": str(history_path),
            "comparison_figure_path": str(saved_figure) if saved_figure else None,
        },
    }
    atomic_json_save(metrics_payload, metrics_path)
    logger.info("Saved segmentation metrics report to %s", metrics_path)
    return metrics_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train BoneGuard AI tumor segmentation U-Net.")
    parser.add_argument("--config", type=str, default="configs/segmentation.yaml", help="Path to YAML config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--imgsz", type=str, default=None, help="Override image size (e.g. 256 or 256x256).")
    parser.add_argument("--encoder", type=str, default=None, help="Override U-Net encoder name.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto, cpu, cuda).")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max steps per epoch for smoke tests.")
    parser.add_argument("--subset", type=int, default=None, help="Optional sample limit per split for smoke tests.")
    parser.add_argument("--val-subset", type=int, default=None, help="Optional val/test sample limit (0 = full split).")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory for checkpoints/reports/logs.")
    parser.add_argument("--resume", type=str, default=None, help="Path to last_segmenter.pth or 'auto' to resume.")
    parser.add_argument("--base-channels", type=int, default=None, help="Override PurePyTorchUNet base channels (e.g. 8 or 16).")
    parser.add_argument("--tumor-only-train", action="store_true", help="Train on valid tumor masks only (exclude normals from train).")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained encoder weights.")
    parser.add_argument("--skip-test", action="store_true", help="Skip test split evaluation after training.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    result = train_segmentation(
        config_path=args.config,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        imgsz_override=args.imgsz,
        encoder_override=args.encoder,
        lr_override=args.lr,
        device_override=args.device,
        max_steps=args.max_steps,
        subset=args.subset,
        val_subset=args.val_subset,
        output_dir=args.output_dir,
        resume_path=args.resume,
        no_pretrained=args.no_pretrained,
        skip_test=args.skip_test,
        base_channels_override=args.base_channels,
        include_normals_override=False if args.tumor_only_train else None,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "model_version": result["model_version"],
                "best_val_tumor_dice": result["training_summary"]["best_val_tumor_dice"],
                "total_train_time_sec": result["training_summary"]["total_train_time_sec"],
                "artifacts": result["artifacts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
