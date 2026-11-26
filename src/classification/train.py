"""Training pipeline and CLI for BoneGuard AI radiograph classification."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Subset

from src.classification.fusion import MetadataEncoder, MetadataFusionClassifier
from src.classification.model import (
    GRADCAM_TARGET_LAYER_DOCS,
    BoneTumorClassifier,
    build_classifier,
)
from src.classification.roi import crop_oracle_roi
from src.data.annotations import (
    CLASS_3_NAMES,
    SUBTYPE_NAMES,
    extract_detection_boxes,
    parse_labelme_json,
)
from src.data.dataset import (
    BTXRDClassificationDataset,
    compute_class_weights,
    create_weighted_sampler,
)
from src.data.preprocessing import (
    DEFAULT_IMAGE_SIZE,
    build_eval_transform,
    build_train_transform,
    load_image_rgb,
    resize_image,
)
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
from src.utils.logging import get_logger
from src.utils.reproducibility import (
    get_reproducibility_state,
    get_torch_generator,
    seed_worker,
    set_seed,
)
from src.utils.resource_monitor import (
    ResourceMonitor,
    atomic_json_save,
    atomic_torch_save,
    configure_cpu_environment,
)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights and label smoothing."""

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        with torch.no_grad():
            pt = torch.softmax(logits, dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)
            pt = torch.clamp(pt, min=1e-6, max=1.0)
        focal_factor = (1.0 - pt) ** self.gamma
        return (focal_factor * ce).mean()


def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML training configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return dict(data)


def resolve_class_names(task: str) -> List[str]:
    """Return ordered class label names for the requested classification task."""
    if task == "3class":
        return list(CLASS_3_NAMES)
    if task == "binary":
        return ["Normal", "Tumor"]
    if task == "subtype":
        return list(SUBTYPE_NAMES) + ["normal"]
    raise ValueError(f"Unsupported classification task: {task!r}")


def compute_smoothed_class_weights(
    labels: Sequence[int],
    num_classes: int,
    mode: str = "sqrt",
    beta: float = 0.999,
) -> Optional[torch.Tensor]:
    """Compute normalized class weights supporting ``sqrt``, ``effective_num``, ``inverse``, or ``none``."""
    resolved = mode.strip().lower()
    if resolved == "none":
        return None
    if resolved == "inverse":
        return compute_class_weights(labels, num_classes=num_classes)
    if resolved == "sqrt":
        arr = np.asarray(labels, dtype=np.int64)
        counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        weights = np.sqrt(len(arr) / counts)
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)
    if resolved in ("effective_num", "cb"):
        arr = np.asarray(labels, dtype=np.int64)
        counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        b = float(np.clip(beta, 0.5, 0.99999))
        effective = (1.0 - np.power(b, counts)) / (1.0 - b)
        weights = 1.0 / np.maximum(effective, 1e-12)
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)
    raise ValueError(
        f"Unsupported class_weight_mode {mode!r}. Use 'sqrt', 'effective_num', 'inverse', or 'none'."
    )


def crop_roi_from_annotation(
    rgb: np.ndarray,
    ann_path: Path,
    padding: float = 0.15,
) -> np.ndarray:
    """Crop union lesion bounding box with fractional padding; falls back to full image if absent."""
    if not ann_path.is_file():
        return rgb
    try:
        ann = parse_labelme_json(ann_path)
        boxes = extract_detection_boxes(ann, prefer_rectangles=True)
    except Exception:
        return rgb
    if not boxes:
        return rgb

    h, w = rgb.shape[:2]
    x1 = min(float(b["bbox_xyxy"][0]) for b in boxes)
    y1 = min(float(b["bbox_xyxy"][1]) for b in boxes)
    x2 = max(float(b["bbox_xyxy"][2]) for b in boxes)
    y2 = max(float(b["bbox_xyxy"][3]) for b in boxes)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = bw * float(max(0.0, padding))
    pad_y = bh * float(max(0.0, padding))

    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(w, int(math.ceil(x2 + pad_x)))
    cy2 = min(h, int(math.ceil(y2 + pad_y)))
    if cx2 - cx1 < 8 or cy2 - cy1 < 8:
        return rgb
    return np.ascontiguousarray(rgb[cy1:cy2, cx1:cx2])


def _cache_subdir(
    cache_dir: Path,
    image_size: Tuple[int, int],
    keep_aspect_ratio: bool,
) -> Path:
    tag = "ar" if keep_aspect_ratio else "sq"
    return cache_dir / f"{int(image_size[0])}x{int(image_size[1])}_{tag}"


def prepare_resized_cache(
    split_csvs: Sequence[Union[str, Path]],
    raw_dir: Union[str, Path],
    cache_dir: Union[str, Path],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    keep_aspect_ratio: bool = False,
) -> Path:
    """Pre-resize split images once to fast PNG files to avoid repeated high-res JPEG decoding."""
    import pandas as pd

    target_root = _cache_subdir(Path(cache_dir), image_size=image_size, keep_aspect_ratio=keep_aspect_ratio)
    target_root.mkdir(parents=True, exist_ok=True)
    raw_path = Path(raw_dir)

    seen_rel: set[str] = set()
    for csv_path in split_csvs:
        p = Path(csv_path)
        if not p.is_file():
            continue
        df = pd.read_csv(p)
        for rel in df["image_rel_path"].astype(str):
            if rel in seen_rel:
                continue
            seen_rel.add(rel)
            out_png = target_root / f"{Path(rel).stem}.png"
            if out_png.is_file():
                continue
            rgb, _, _ = load_image_rgb(raw_path / rel)
            resized, _ = resize_image(rgb, target_size=image_size, keep_aspect_ratio=keep_aspect_ratio)
            bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_png), bgr)

    return target_root


class CachedResizedClassificationDataset(BTXRDClassificationDataset):
    """Dataset supporting pre-resized PNG caching and optional ROI-guided box crops."""

    def __init__(
        self,
        split_source: Union[str, Path],
        cache_subdir: Optional[Union[str, Path]] = None,
        raw_dir: Union[str, Path] = "data/raw",
        task: str = "3class",
        transform: Optional[Callable[[np.ndarray], torch.Tensor]] = None,
        return_metadata: bool = False,
        roi_mode: str = "none",
        roi_padding: float = 0.15,
        roi_jitter: float = 0.10,
        normal_center_fraction: float = 0.80,
        is_train: bool = False,
    ) -> None:
        super().__init__(
            split_source=split_source,
            raw_dir=raw_dir,
            task=task,
            transform=transform,
            return_metadata=return_metadata,
        )
        self.cache_subdir = Path(cache_subdir) if cache_subdir is not None else None
        self.roi_mode = roi_mode.strip().lower()
        self.roi_padding = float(roi_padding)
        self.roi_jitter = float(roi_jitter)
        self.normal_center_fraction = float(normal_center_fraction)
        self.is_train = bool(is_train)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        rel = str(row["image_rel_path"])

        if self.roi_mode in ("box_crop", "oracle_roi"):
            ann_rel = row.get("annotation_rel_path")
            ann_path = (
                self.raw_dir / str(ann_rel)
                if ann_rel is not None and str(ann_rel).strip()
                else self.raw_dir / "Annotations" / f"{Path(rel).stem}.json"
            )
            if self.roi_mode == "oracle_roi":
                use_static_cache = (
                    self.cache_subdir is not None
                    and not (self.is_train and self.roi_jitter > 0.0)
                )
                if use_static_cache and self.cache_subdir is not None:
                    cached_png = self.cache_subdir / f"{Path(rel).stem}.png"
                    if cached_png.is_file():
                        bgr = cv2.imread(str(cached_png), cv2.IMREAD_COLOR)
                        if bgr is not None:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            orig_h, orig_w = rgb.shape[:2]
                            orig_mode = "RGB"
                        else:
                            rgb, (orig_w, orig_h), orig_mode = load_image_rgb(self.raw_dir / rel)
                            rgb, _ = crop_oracle_roi(
                                rgb,
                                ann_path,
                                base_margin=self.roi_padding,
                                jitter=self.roi_jitter,
                                is_train=self.is_train,
                                normal_center_fraction=self.normal_center_fraction,
                            )
                    else:
                        rgb, (orig_w, orig_h), orig_mode = load_image_rgb(self.raw_dir / rel)
                        rgb, _ = crop_oracle_roi(
                            rgb,
                            ann_path,
                            base_margin=self.roi_padding,
                            jitter=self.roi_jitter,
                            is_train=self.is_train,
                            normal_center_fraction=self.normal_center_fraction,
                        )
                else:
                    rgb, (orig_w, orig_h), orig_mode = load_image_rgb(self.raw_dir / rel)
                    rgb, _ = crop_oracle_roi(
                        rgb,
                        ann_path,
                        base_margin=self.roi_padding,
                        jitter=self.roi_jitter,
                        is_train=self.is_train,
                        normal_center_fraction=self.normal_center_fraction,
                    )
            else:
                rgb, (orig_w, orig_h), orig_mode = load_image_rgb(self.raw_dir / rel)
                rgb = crop_roi_from_annotation(rgb, ann_path, padding=self.roi_padding)
        elif self.cache_subdir is not None:
            cached_png = self.cache_subdir / f"{Path(rel).stem}.png"
            if cached_png.is_file():
                bgr = cv2.imread(str(cached_png), cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    orig_h, orig_w = rgb.shape[:2]
                    orig_mode = "RGB"
                else:
                    rgb, (orig_w, orig_h), orig_mode = load_image_rgb(self.raw_dir / rel)
            else:
                rgb, (orig_w, orig_h), orig_mode = load_image_rgb(self.raw_dir / rel)
        else:
            rgb, (orig_w, orig_h), orig_mode = load_image_rgb(self.raw_dir / rel)

        tensor = self.transform(rgb)
        label = int(self.labels[idx])
        if not self.return_metadata:
            return tensor, label

        meta: Dict[str, object] = {
            "image_id": str(row["image_id"]),
            "image_path": str(self.raw_dir / rel),
            "target_3class": str(row["target_3class"]),
            "primary_subtype": str(row["primary_subtype"]),
            "anatomical_region": str(row["anatomical_region"]),
            "anatomical_site": str(row["anatomical_site"]),
            "view_type": str(row["view_type"]),
            "center": int(row["center"]),
            "age": float(row["age"]),
            "gender": str(row["gender"]),
            "orig_width": orig_w,
            "orig_height": orig_h,
            "orig_mode": orig_mode,
        }
        return tensor, label, meta


def _build_datasets(
    splits_dir: Path,
    raw_dir: Path,
    task: str,
    image_size: Tuple[int, int],
    keep_aspect_ratio: bool,
    subset: Optional[int] = None,
    cache_resized_dir: Optional[Union[str, Path]] = None,
    roi_mode: str = "none",
    roi_padding: float = 0.15,
    return_metadata: bool = False,
) -> Tuple[Any, Any, np.ndarray]:
    """Build train and validation datasets, supporting cache, ROI crops, metadata, or subsets."""
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    if not train_csv.is_file() or not val_csv.is_file():
        raise FileNotFoundError(
            f"Expected split CSVs in '{splits_dir}' (train.csv and val.csv). "
            "Run the data splitting pipeline before training."
        )

    train_tf = build_train_transform(image_size=image_size, keep_aspect_ratio=keep_aspect_ratio)
    eval_tf = build_eval_transform(image_size=image_size, keep_aspect_ratio=keep_aspect_ratio)
    resolved_roi = roi_mode.strip().lower()
    if resolved_roi not in ("none", "box_crop", "oracle_roi"):
        raise ValueError(f"Unsupported roi_mode {roi_mode!r}. Use 'none', 'box_crop', or 'oracle_roi'.")

    cache_sub: Optional[Path] = None
    if resolved_roi == "none" and cache_resized_dir is not None and str(cache_resized_dir).strip():
        cache_sub = prepare_resized_cache(
            split_csvs=[train_csv, val_csv],
            raw_dir=raw_dir,
            cache_dir=Path(cache_resized_dir),
            image_size=image_size,
            keep_aspect_ratio=keep_aspect_ratio,
        )

    if cache_sub is not None or resolved_roi in ("box_crop", "oracle_roi"):
        train_ds: Any = CachedResizedClassificationDataset(
            train_csv,
            cache_subdir=cache_sub,
            raw_dir=raw_dir,
            task=task,
            transform=train_tf,
            return_metadata=return_metadata,
            roi_mode=resolved_roi,
            roi_padding=roi_padding,
            is_train=True,
        )
        val_ds: Any = CachedResizedClassificationDataset(
            val_csv,
            cache_subdir=cache_sub,
            raw_dir=raw_dir,
            task=task,
            transform=eval_tf,
            return_metadata=return_metadata,
            roi_mode=resolved_roi,
            roi_padding=roi_padding,
            is_train=False,
        )
    else:
        train_ds = BTXRDClassificationDataset(
            train_csv, raw_dir=raw_dir, task=task, transform=train_tf, return_metadata=return_metadata
        )
        val_ds = BTXRDClassificationDataset(
            val_csv, raw_dir=raw_dir, task=task, transform=eval_tf, return_metadata=return_metadata
        )

    if subset is not None and subset > 0:
        n_train = min(int(subset), len(train_ds))
        n_val = min(max(1, int(subset) // 2), len(val_ds))
        train_indices = list(range(n_train))
        val_indices = list(range(n_val))
        train_labels = train_ds.labels[:n_train]
        train_out: Any = Subset(train_ds, train_indices)
        val_out: Any = Subset(val_ds, val_indices)
        return train_out, val_out, train_labels

    return train_ds, val_ds, train_ds.labels


def _build_loaders(
    train_ds: Any,
    val_ds: Any,
    train_labels: np.ndarray,
    batch_size: int,
    num_workers: int,
    use_weighted_sampler: bool,
    device: torch.device,
    seed: int,
) -> Tuple[DataLoader, DataLoader]:
    """Build train and val DataLoaders for the current batch size."""
    sampler = create_weighted_sampler(train_labels) if use_weighted_sampler else None
    pin_mem = pin_memory_enabled(device)
    gen = get_torch_generator(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_mem,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=gen if sampler is None else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )
    return train_loader, val_loader


def _build_loss(
    loss_type: str,
    class_weights: Optional[torch.Tensor],
    focal_gamma: float,
    label_smoothing: float,
    device: torch.device,
) -> nn.Module:
    """Instantiate classification loss function."""
    weight_tensor = class_weights.to(device) if class_weights is not None else None
    mode = loss_type.strip().lower()
    if mode == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if mode == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)
    if mode == "focal":
        return FocalLoss(weight=weight_tensor, gamma=focal_gamma, label_smoothing=label_smoothing)
    raise ValueError(f"Unsupported loss_type: {loss_type!r}")


def _build_optimizer(
    model: nn.Module,
    name: str,
    lr: float,
    weight_decay: float,
    backbone_lr_scale: float = 1.0,
) -> torch.optim.Optimizer:
    head_param_ids: set[int] = set()
    if hasattr(model, "get_head_modules"):
        for head in model.get_head_modules():
            for p in head.parameters():
                head_param_ids.add(id(p))

    head_params = [p for p in model.parameters() if p.requires_grad and id(p) in head_param_ids]
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids]

    param_groups: List[Dict[str, Any]] = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": float(lr) * float(backbone_lr_scale)})
    if head_params:
        param_groups.append({"params": head_params, "lr": float(lr)})
    if not param_groups:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": float(lr)}]

    opt_name = name.strip().lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    if opt_name == "adam":
        return torch.optim.Adam(param_groups, lr=lr, weight_decay=weight_decay)
    if opt_name == "sgd":
        return torch.optim.SGD(param_groups, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name!r}")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: Dict[str, Any],
    epochs: int,
) -> Tuple[Optional[Any], str]:
    name = str(cfg.get("name", "cosine")).strip().lower()
    if name == "cosine":
        t_max = max(1, int(cfg.get("t_max", epochs) or epochs))
        min_lr = float(cfg.get("min_lr", 1e-6))
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=min_lr), "cosine"
    if name == "plateau":
        factor = float(cfg.get("plateau_factor", 0.5))
        patience = int(cfg.get("plateau_patience", 3))
        min_lr = float(cfg.get("min_lr", 1e-6))
        return (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=factor, patience=patience, min_lr=min_lr
            ),
            "plateau",
        )
    if name in ("none", "off", ""):
        return None, "none"
    raise ValueError(f"Unsupported scheduler: {name!r}")


def _compute_validation_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, float]:
    """Compute validation metrics prioritizing clinical safety alongside macro-F1 & AUROC."""
    y_pred = np.argmax(y_probs, axis=1)
    num_classes = len(class_names)
    labels_range = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels_range, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels_range, average="weighted", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, labels=labels_range, average="macro", zero_division=0))

    # Malignant sensitivity / recall and false negatives
    if "Malignant" in class_names:
        mal_idx = list(class_names).index("Malignant")
        mal_mask = y_true == mal_idx
        mal_total = int(mal_mask.sum())
        if mal_total > 0:
            mal_tp = int(((y_true == mal_idx) & (y_pred == mal_idx)).sum())
            mal_fn = int(mal_total - mal_tp)
            mal_recall = float(mal_tp / mal_total)
        else:
            mal_fn = 0
            mal_recall = 0.0
    else:
        mal_fn = 0
        mal_recall = macro_recall

    # Multi-class AUROC (OvR) with safe fallback if subset misses a class
    auroc = 0.0
    present_classes = np.unique(y_true)
    if len(present_classes) >= 2:
        try:
            if num_classes == 2:
                auroc = float(roc_auc_score(y_true, y_probs[:, 1]))
            elif len(present_classes) == num_classes:
                auroc = float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro"))
            else:
                per_class_aucs = []
                for c in present_classes:
                    bin_true = (y_true == c).astype(np.int64)
                    if 0 < bin_true.sum() < len(bin_true):
                        per_class_aucs.append(float(roc_auc_score(bin_true, y_probs[:, c])))
                if per_class_aucs:
                    auroc = float(np.mean(per_class_aucs))
        except ValueError:
            auroc = 0.0

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_recall": macro_recall,
        "malignant_recall": mal_recall,
        "malignant_fn": float(mal_fn),
        "auroc": auroc,
    }


def _compute_monitor_score(metrics: Dict[str, float], es_cfg: Dict[str, Any]) -> float:
    monitor = str(es_cfg.get("monitor", "composite")).strip().lower()
    if monitor == "val_macro_f1":
        return float(metrics["macro_f1"])
    if monitor == "val_malignant_recall":
        return float(metrics["malignant_recall"])
    if monitor == "val_auroc":
        return float(metrics["auroc"])

    weights = es_cfg.get("weights", {})
    w_f1 = float(weights.get("macro_f1", 0.45))
    w_mal = float(weights.get("malignant_recall", 0.35))
    w_auc = float(weights.get("macro_auroc", weights.get("auroc", 0.20)))
    total_w = max(1e-8, w_f1 + w_mal + w_auc)
    return float(
        (w_f1 * metrics["macro_f1"] + w_mal * metrics["malignant_recall"] + w_auc * metrics["auroc"])
        / total_w
    )


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    cuda_oom = hasattr(torch.cuda, "OutOfMemoryError") and isinstance(
        exc, torch.cuda.OutOfMemoryError
    )
    return cuda_oom or "out of memory" in msg


def _batch_meta_to_tensor(
    meta: Dict[str, Any],
    batch_size: int,
    encoder: MetadataEncoder,
    device: torch.device,
) -> torch.Tensor:
    rows: List[Dict[str, Any]] = []
    for i in range(batch_size):
        row = {
            k: (v[i].item() if hasattr(v[i], "item") else v[i])
            for k, v in meta.items()
        }
        rows.append(row)
    return encoder.encode_batch(rows).to(device, non_blocking=True)


def _run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    grad_accum_steps: int,
    grad_clip_norm: float,
    max_steps: Optional[int],
    track_first_step: bool = False,
    metadata_encoder: Optional[MetadataEncoder] = None,
) -> Tuple[float, float, int, Optional[Dict[str, Any]]]:
    model.train()
    running_loss = 0.0
    total_samples = 0
    steps = 0
    param_check: Optional[Dict[str, Any]] = None
    optimizer.zero_grad(set_to_none=True)
    t0 = time.perf_counter()

    for step_idx, batch in enumerate(loader):
        if max_steps is not None and step_idx >= max_steps:
            break

        if len(batch) == 3:
            images, targets, meta = batch
        else:
            images, targets = batch
            meta = None

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        meta_tensor = (
            _batch_meta_to_tensor(meta, int(images.shape[0]), metadata_encoder, device)
            if (metadata_encoder is not None and meta is not None)
            else None
        )

        with amp_autocast(device=device, enabled=amp_enabled):
            logits = model(images, metadata=meta_tensor) if meta_tensor is not None else model(images)
            raw_loss = criterion(logits, targets)
            loss = raw_loss / float(grad_accum_steps)

        if amp_enabled:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        is_accum_boundary = ((step_idx + 1) % grad_accum_steps == 0) or (
            max_steps is not None and (step_idx + 1) == max_steps
        ) or ((step_idx + 1) == len(loader))

        if is_accum_boundary:
            tracked_pairs: List[Tuple[str, torch.Tensor, torch.Tensor]] = []
            if track_first_step and param_check is None:
                for pname, p in model.named_parameters():
                    if p.requires_grad:
                        tracked_pairs.append((pname, p, p.detach().clone()))

            if amp_enabled:
                if grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                grad_norm_val = (
                    max((float(p.grad.detach().norm().item()) for _, p, _ in tracked_pairs if p.grad is not None), default=0.0)
                    if tracked_pairs
                    else None
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                grad_norm_val = (
                    max((float(p.grad.detach().norm().item()) for _, p, _ in tracked_pairs if p.grad is not None), default=0.0)
                    if tracked_pairs
                    else None
                )
                optimizer.step()

            if tracked_pairs and param_check is None:
                max_delta = 0.0
                max_name = tracked_pairs[0][0]
                for pname, p, before in tracked_pairs:
                    delta = float((p.detach() - before).abs().max().item())
                    if delta >= max_delta:
                        max_delta = delta
                        max_name = pname
                param_check = {
                    "checked_at_step": step_idx + 1,
                    "tracked_trainable_tensors": len(tracked_pairs),
                    "max_grad_norm": round(float(grad_norm_val or 0.0), 8),
                    "max_param_delta": float(max_delta),
                    "max_delta_param_name": max_name,
                    "weights_updated": bool(max_delta > 0.0),
                }

            optimizer.zero_grad(set_to_none=True)

        bs = int(images.shape[0])
        running_loss += float(raw_loss.item()) * bs
        total_samples += bs
        steps += 1

    elapsed = time.perf_counter() - t0
    avg_loss = running_loss / max(1, total_samples)
    return avg_loss, elapsed, steps, param_check


@torch.no_grad()
def _run_val_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    class_names: Sequence[str],
    max_steps: Optional[int],
    metadata_encoder: Optional[MetadataEncoder] = None,
) -> Tuple[float, Dict[str, float], float]:
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    t0 = time.perf_counter()

    for step_idx, batch in enumerate(loader):
        if max_steps is not None and step_idx >= max_steps:
            break

        if len(batch) == 3:
            images, targets, meta = batch
        else:
            images, targets = batch
            meta = None

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        meta_tensor = (
            _batch_meta_to_tensor(meta, int(images.shape[0]), metadata_encoder, device)
            if (metadata_encoder is not None and meta is not None)
            else None
        )

        with amp_autocast(device=device, enabled=amp_enabled):
            logits = model(images, metadata=meta_tensor) if meta_tensor is not None else model(images)
            loss = criterion(logits, targets)
            probs = torch.softmax(logits, dim=1)

        bs = int(images.shape[0])
        running_loss += float(loss.item()) * bs
        total_samples += bs
        all_targets.append(targets.detach().cpu().numpy())
        all_probs.append(probs.detach().cpu().numpy())

    elapsed = time.perf_counter() - t0
    avg_loss = running_loss / max(1, total_samples)
    y_true = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0,), dtype=np.int64)
    y_probs = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, len(class_names)), dtype=np.float32)
    metrics = _compute_validation_metrics(y_true, y_probs, class_names=class_names)
    return avg_loss, metrics, elapsed


def _write_history_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_classifier(cfg: Dict[str, Any], cli_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run full supervised classification training with hardware inspection & checkpointing."""
    overrides = cli_overrides or {}

    exp_cfg = cfg.get("experiment", {})
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    imb_cfg = cfg.get("imbalance", {})
    sched_cfg = cfg.get("scheduler", {})
    es_cfg = cfg.get("early_stopping", {})
    out_cfg = cfg.get("outputs", {})

    seed = int(overrides.get("seed") or exp_cfg.get("seed", 42))
    deterministic = bool(exp_cfg.get("deterministic", True))
    set_seed(seed=seed, deterministic=deterministic)

    output_dir = Path(overrides["output_dir"]) if overrides.get("output_dir") else None
    log_file = (
        output_dir / "classification_train.log"
        if output_dir is not None
        else Path(out_cfg.get("log_file", "outputs/logs/classification_train.log"))
    )
    logger = get_logger("boneguard.classification.train", log_file=log_file)

    # Hardware inspection
    device = get_device(overrides.get("device"))
    device_info = get_device_info(device)
    mem_info = get_device_memory_info(device)
    logger.info("Hardware inspection: %s", json.dumps(device_info.to_dict()))
    logger.info("Memory inspection: %s", json.dumps(mem_info))

    task = str(data_cfg.get("task", "3class"))
    class_names = resolve_class_names(task)
    num_classes = len(class_names)

    raw_size = overrides.get("image_size") or data_cfg.get("image_size", list(DEFAULT_IMAGE_SIZE))
    if isinstance(raw_size, int):
        image_size = (raw_size, raw_size)
    elif isinstance(raw_size, (list, tuple)) and len(raw_size) == 1:
        image_size = (int(raw_size[0]), int(raw_size[0]))
    else:
        image_size = (int(raw_size[0]), int(raw_size[1]))

    keep_aspect_ratio = bool(data_cfg.get("keep_aspect_ratio", False))
    splits_dir = Path(data_cfg.get("splits_dir", "data/splits"))
    raw_dir = Path(data_cfg.get("raw_dir", "data/raw"))

    epochs = int(overrides.get("epochs") or train_cfg.get("epochs", 25))
    configured_bs = int(overrides.get("batch_size") or train_cfg.get("batch_size", 16))
    if overrides.get("batch_size") is None and bool(train_cfg.get("auto_adjust_batch_size", True)):
        batch_size = recommend_batch_size(
            default_gpu_batch=configured_bs,
            default_cpu_batch=min(configured_bs, 8),
            device=device,
        )
    else:
        batch_size = configured_bs

    num_workers = int(
        data_cfg.get("num_workers")
        if data_cfg.get("num_workers") is not None
        else recommend_num_workers(device=device)
    )
    if device.type == "cpu":
        num_workers = min(num_workers, recommend_num_workers(device=device))

    requested_amp = bool(train_cfg.get("use_amp", True))
    if overrides.get("no_amp"):
        requested_amp = False
    amp_enabled = bool(requested_amp and is_amp_supported(device))
    logger.info(
        "AMP status: requested=%s, hardware_supported=%s, active=%s",
        requested_amp,
        is_amp_supported(device),
        amp_enabled,
    )

    subset = overrides.get("subset")
    max_steps = overrides.get("max_steps")
    cache_resized_dir = overrides.get("cache_resized_dir")
    if cache_resized_dir is None:
        cache_resized_dir = data_cfg.get("cache_resized_dir")
    roi_mode = str(overrides.get("roi_mode") or data_cfg.get("roi_mode", "none"))
    roi_padding = float(
        overrides.get("roi_padding")
        if overrides.get("roi_padding") is not None
        else data_cfg.get("roi_padding", 0.15)
    )
    use_metadata_fusion = bool(
        overrides.get("use_metadata_fusion")
        if overrides.get("use_metadata_fusion") is not None
        else model_cfg.get("use_metadata_fusion", False)
    )
    metadata_mode = str(overrides.get("metadata_mode") or model_cfg.get("metadata_mode", "clinical_11d"))
    metadata_encoder: Optional[MetadataEncoder] = None
    if use_metadata_fusion:
        train_df_for_meta = pd.read_csv(splits_dir / "train.csv")
        metadata_encoder = MetadataEncoder.fit_from_dataframe(train_df_for_meta, mode=metadata_mode)

    train_ds, val_ds, train_labels = _build_datasets(
        splits_dir=splits_dir,
        raw_dir=raw_dir,
        task=task,
        image_size=image_size,
        keep_aspect_ratio=keep_aspect_ratio,
        subset=subset,
        cache_resized_dir=cache_resized_dir,
        roi_mode=roi_mode,
        roi_padding=roi_padding,
        return_metadata=use_metadata_fusion,
    )
    logger.info(
        "Dataset loaded (task=%s, train=%d, val=%d, image_size=%s, subset=%s, roi_mode=%s, metadata_fusion=%s, cache=%s)",
        task,
        len(train_ds),
        len(val_ds),
        image_size,
        subset,
        roi_mode,
        use_metadata_fusion,
        cache_resized_dir,
    )

    backbone_name = str(overrides.get("backbone") or model_cfg.get("backbone", "efficientnet_b0"))
    backend = str(model_cfg.get("backend", "torchvision"))
    pretrained = (
        bool(overrides["pretrained"])
        if overrides.get("pretrained") is not None
        else bool(model_cfg.get("pretrained", True))
    )
    dropout = float(model_cfg.get("dropout", 0.3))
    head_hidden_dim = int(
        overrides.get("head_hidden_dim")
        if overrides.get("head_hidden_dim") is not None
        else model_cfg.get("head_hidden_dim", 0)
    )
    partial_finetune_blocks = int(
        overrides.get("partial_finetune_blocks")
        if overrides.get("partial_finetune_blocks") is not None
        else model_cfg.get("partial_finetune_blocks", 0)
    )
    freeze_backbone_epochs = int(
        overrides.get("freeze_backbone_epochs")
        if overrides.get("freeze_backbone_epochs") is not None
        else model_cfg.get("freeze_backbone_epochs", 0)
    )
    mura_backbone_path = overrides.get("mura_backbone_path")
    if mura_backbone_path is None:
        mura_backbone_path = model_cfg.get("mura_backbone_path")

    model: Any
    if use_metadata_fusion and metadata_encoder is not None:
        model = MetadataFusionClassifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            metadata_dim=metadata_encoder.output_dim,
            pretrained=pretrained,
            dropout=dropout,
            backend=backend,
            metadata_mode=metadata_encoder.mode,
        ).to(device)
    else:
        model = build_classifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            backend=backend,
            head_hidden_dim=head_hidden_dim,
        ).to(device)

    mura_transfer_info: Optional[Dict[str, Any]] = None
    if mura_backbone_path is not None and str(mura_backbone_path).strip():
        mura_transfer_info = model.load_mura_backbone(str(mura_backbone_path), strict=False)
        mura_transfer_info = {k: v for k, v in mura_transfer_info.items() if k != "loaded_keys"}

    logger.info(
        "Built classifier backbone=%s backend=%s pretrained_loaded=%s mura_loaded=%s fusion=%s gradcam_target=%s",
        model.backbone_name,
        model.backend,
        model.pretrained_loaded,
        mura_transfer_info is not None,
        use_metadata_fusion,
        model.target_layer_doc,
    )

    use_weighted_sampler = bool(imb_cfg.get("use_weighted_sampler", False))
    use_class_weights = bool(imb_cfg.get("use_class_weights", True))
    class_weight_mode = str(
        overrides.get("class_weight_mode")
        or imb_cfg.get("class_weight_mode", "sqrt" if use_class_weights else "none")
    )
    effective_num_beta = float(
        overrides.get("effective_num_beta")
        if overrides.get("effective_num_beta") is not None
        else imb_cfg.get("effective_num_beta", 0.999)
    )
    loss_type = str(imb_cfg.get("loss_type", "weighted_ce"))
    focal_gamma = float(imb_cfg.get("focal_gamma", 2.0))
    label_smoothing = float(
        overrides.get("label_smoothing")
        if overrides.get("label_smoothing") is not None
        else imb_cfg.get("label_smoothing", 0.0)
    )

    class_weights: Optional[torch.Tensor] = None
    allow_double_weighting = bool(imb_cfg.get("allow_double_weighting", False))
    if (use_class_weights or loss_type in ("weighted_ce", "focal")) and class_weight_mode.strip().lower() != "none":
        if use_weighted_sampler and not allow_double_weighting:
            logger.warning(
                "Double-imbalance guard triggered: use_weighted_sampler=True AND class weights requested. "
                "Disabling loss class_weights so WeightedRandomSampler alone balances batches "
                "(set imbalance.allow_double_weighting=true to override)."
            )
        else:
            class_weights = compute_smoothed_class_weights(
                train_labels, num_classes=num_classes, mode=class_weight_mode, beta=effective_num_beta
            )
            if class_weights is not None:
                logger.info(
                    "Class weights (mode=%s, classes=%s): %s",
                    class_weight_mode,
                    class_names,
                    [round(float(w), 4) for w in class_weights],
                )

    criterion = _build_loss(
        loss_type=loss_type,
        class_weights=class_weights,
        focal_gamma=focal_gamma,
        label_smoothing=label_smoothing,
        device=device,
    )

    lr = float(overrides.get("lr") or train_cfg.get("learning_rate", 3e-4))
    head_warmup_lr = float(
        overrides.get("head_warmup_lr")
        if overrides.get("head_warmup_lr") is not None
        else train_cfg.get("head_warmup_lr", lr)
    )
    backbone_lr_scale = float(
        overrides.get("backbone_lr_scale")
        if overrides.get("backbone_lr_scale") is not None
        else train_cfg.get("backbone_lr_scale", 0.25)
    )
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    optimizer_name = str(train_cfg.get("optimizer", "adamw"))
    grad_accum_steps = max(1, int(overrides.get("grad_accum_steps") or train_cfg.get("grad_accum_steps", 1)))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))
    oom_recovery = bool(train_cfg.get("oom_recovery", True))

    init_from_ckpt = overrides.get("init_from_checkpoint") or model_cfg.get("init_from_checkpoint")
    if init_from_ckpt is not None and str(init_from_ckpt).strip():
        init_path = Path(str(init_from_ckpt))
        if init_path.is_file():
            init_payload = torch.load(init_path, map_location=device, weights_only=False)
            init_sd = init_payload.get("model_state_dict", init_payload) if isinstance(init_payload, dict) else init_payload
            model.load_state_dict(init_sd, strict=True)
            logger.info("Initialized classifier weights from %s", init_path)

    if freeze_backbone_epochs > 0:
        model.set_backbone_trainable(False)
        logger.info(
            "Stage 1: Freezing backbone for first %d epoch(s) (head_warmup_lr=%.2e).",
            freeze_backbone_epochs,
            head_warmup_lr,
        )
        optimizer = _build_optimizer(
            model, optimizer_name, lr=head_warmup_lr, weight_decay=weight_decay, backbone_lr_scale=1.0
        )
        scheduler, sched_kind = _build_scheduler(
            optimizer, sched_cfg, epochs=max(1, freeze_backbone_epochs)
        )
    else:
        if partial_finetune_blocks > 0 and hasattr(model, "set_partial_finetune"):
            trainable_params = model.set_partial_finetune(partial_finetune_blocks)
            logger.info(
                "Partial Fine-Tune: Unfroze last %d block(s) + head (%d trainable params).",
                partial_finetune_blocks,
                trainable_params,
            )
        eff_scale = backbone_lr_scale if model.pretrained_loaded else 1.0
        optimizer = _build_optimizer(
            model, optimizer_name, lr=lr, weight_decay=weight_decay, backbone_lr_scale=eff_scale
        )
        scheduler, sched_kind = _build_scheduler(optimizer, sched_cfg, epochs=epochs)
    scaler = create_grad_scaler(device=device, enabled=amp_enabled)

    best_model_path = Path(
        overrides.get("checkpoint_path")
        or (output_dir / "best_classifier.pth" if output_dir is not None else out_cfg.get("best_model_path", "models/best_classifier.pth"))
    )
    last_model_path = Path(
        output_dir / "last_classifier.pth"
        if output_dir is not None
        else out_cfg.get("last_model_path", best_model_path.parent / "last_classifier.pth")
    )
    classifier_config_path = Path(
        output_dir / "classifier_config.json"
        if output_dir is not None
        else out_cfg.get("classifier_config_path", "models/classifier_config.json")
    )
    class_mapping_path = Path(
        output_dir / "class_mapping.json"
        if output_dir is not None
        else out_cfg.get("class_mapping_path", "models/class_mapping.json")
    )
    history_path = Path(
        output_dir / "training_history.csv"
        if output_dir is not None
        else out_cfg.get("training_history_path", "outputs/logs/training_history.csv")
    )

    best_model_path.parent.mkdir(parents=True, exist_ok=True)
    last_model_path.parent.mkdir(parents=True, exist_ok=True)
    classifier_config_path.parent.mkdir(parents=True, exist_ok=True)
    class_mapping_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    model_version = f"{model.backbone_name}-v{exp_cfg.get('model_version', '1.0.0')}"

    # Persist class mapping and classifier config up front
    class_mapping_payload = {
        "task": task,
        "class_names": class_names,
        "class_to_idx": {name: idx for idx, name in enumerate(class_names)},
        "idx_to_class": {str(idx): name for idx, name in enumerate(class_names)},
    }
    atomic_json_save(class_mapping_payload, class_mapping_path)

    eval_cfg = cfg.get("evaluation", {})
    infer_cfg = cfg.get("inference", {})
    tta_enabled = bool(infer_cfg.get("tta", eval_cfg.get("tta", True)))

    saved_config_payload = {
        "backbone": model.backbone_name,
        "backend": model.backend,
        "task": task,
        "num_classes": num_classes,
        "class_names": class_names,
        "image_size": list(image_size),
        "keep_aspect_ratio": keep_aspect_ratio,
        "roi_mode": roi_mode,
        "roi_padding": roi_padding,
        "use_metadata_fusion": use_metadata_fusion,
        "metadata_mode": metadata_encoder.mode if metadata_encoder is not None else None,
        "metadata_dim": metadata_encoder.output_dim if metadata_encoder is not None else 0,
        "metadata_encoder": metadata_encoder.to_dict() if metadata_encoder is not None else None,
        "head_hidden_dim": head_hidden_dim,
        "partial_finetune_blocks": partial_finetune_blocks,
        "dropout": dropout,
        "pretrained_requested": pretrained,
        "pretrained_loaded": model.pretrained_loaded,
        "mura_backbone_path": str(mura_backbone_path) if mura_backbone_path else None,
        "mura_transfer_info": mura_transfer_info,
        "tta": tta_enabled,
        "model_version": model_version,
        "gradcam_target_layer": GRADCAM_TARGET_LAYER_DOCS[model.backbone_name],
        "training": {
            "epochs": epochs,
            "initial_batch_size": batch_size,
            "learning_rate": lr,
            "head_warmup_lr": head_warmup_lr,
            "backbone_lr_scale": backbone_lr_scale,
            "freeze_backbone_epochs": freeze_backbone_epochs,
            "weight_decay": weight_decay,
            "optimizer": optimizer_name,
            "scheduler": sched_kind,
            "loss_type": loss_type,
            "class_weight_mode": class_weight_mode,
            "effective_num_beta": effective_num_beta,
            "label_smoothing": label_smoothing,
            "use_weighted_sampler": use_weighted_sampler,
            "grad_accum_steps": grad_accum_steps,
            "amp_enabled": amp_enabled,
            "seed": seed,
        },
        "hardware": device_info.to_dict(),
    }
    atomic_json_save(saved_config_payload, classifier_config_path)

    patience = int(es_cfg.get("patience", 7))
    min_delta = float(es_cfg.get("min_delta", 0.001))
    best_score = -math.inf
    best_epoch = 0
    best_metrics: Dict[str, float] = {}
    epochs_without_improvement = 0
    history_rows: List[Dict[str, Any]] = []
    parameter_update_check: Optional[Dict[str, Any]] = None
    start_epoch = 1
    global_step = 0

    rm_cfg = cfg.get("resource_monitor")
    has_explicit_rm = isinstance(rm_cfg, dict) or any(
        k in overrides for k in ("warn_ram_percent", "stop_ram_percent", "min_available_ram_mb")
    )
    rm_dict = rm_cfg if isinstance(rm_cfg, dict) else {}
    resource_monitor = ResourceMonitor(
        warn_ram_percent=float(overrides.get("warn_ram_percent") or rm_dict.get("warn_ram_percent", 80.0)),
        stop_ram_percent=float(
            overrides.get("stop_ram_percent")
            or rm_dict.get("stop_ram_percent", 85.0 if has_explicit_rm else 92.0)
        ),
        min_available_ram_mb=float(
            overrides.get("min_available_ram_mb") or rm_dict.get("min_available_ram_mb", 350.0)
        ),
    )

    resume_from = overrides.get("resume_from") or train_cfg.get("resume_from")
    if isinstance(resume_from, str) and resume_from.strip().lower() == "auto":
        resume_from = str(last_model_path) if last_model_path.is_file() else None

    if resume_from is not None and str(resume_from).strip():
        resume_path = Path(str(resume_from))
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_payload = torch.load(resume_path, map_location=device, weights_only=False)
        last_ep = int(resume_payload.get("epoch", 0))
        if freeze_backbone_epochs > 0 and last_ep > freeze_backbone_epochs:
            if partial_finetune_blocks > 0 and hasattr(model, "set_partial_finetune"):
                model.set_partial_finetune(partial_finetune_blocks)
            else:
                model.set_backbone_trainable(True)
            eff_scale = backbone_lr_scale if model.pretrained_loaded else 1.0
            optimizer = _build_optimizer(
                model, optimizer_name, lr=lr, weight_decay=weight_decay, backbone_lr_scale=eff_scale
            )
            rem_epochs = max(1, epochs - freeze_backbone_epochs)
            stage2_sched_cfg = dict(sched_cfg)
            if str(stage2_sched_cfg.get("name", "cosine")).strip().lower() == "cosine":
                stage2_sched_cfg["t_max"] = rem_epochs
            scheduler, sched_kind = _build_scheduler(optimizer, stage2_sched_cfg, epochs=rem_epochs)

        model.load_state_dict(resume_payload["model_state_dict"])
        if "optimizer_state_dict" in resume_payload and resume_payload["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        if scheduler is not None and resume_payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
        if resume_payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(resume_payload["scaler_state_dict"])
        rng_states = resume_payload.get("rng_states") or {}
        try:
            if "python" in rng_states:
                random.setstate(rng_states["python"])
            if "numpy" in rng_states:
                np.random.set_state(rng_states["numpy"])
            if "torch" in rng_states:
                torch.set_rng_state(rng_states["torch"])
        except Exception as exc:
            logger.warning("Failed to restore RNG state cleanly: %s", exc)

        best_score = float(resume_payload.get("best_score", -math.inf))
        best_epoch = int(resume_payload.get("best_epoch", 0))
        best_metrics = dict(resume_payload.get("best_metrics", {}))
        epochs_without_improvement = int(resume_payload.get("epochs_without_improvement", 0))
        history_rows = list(resume_payload.get("history", []))
        parameter_update_check = resume_payload.get("parameter_update_check")
        global_step = int(resume_payload.get("global_step", 0))
        start_epoch = last_ep + 1
        logger.info(
            "Resumed training from '%s' (completed_epoch=%d -> start_epoch=%d, global_step=%d, best_score=%.4f)",
            resume_path,
            last_ep,
            start_epoch,
            global_step,
            best_score,
        )

    if max_steps is not None and subset is None and batch_size > 0:
        val_cap = min(len(val_ds), int(max_steps) * int(batch_size))
        if val_cap < len(val_ds):
            val_indices = np.linspace(0, len(val_ds) - 1, num=val_cap, dtype=int).tolist()
            val_ds = Subset(val_ds, val_indices)

    train_loader, val_loader = _build_loaders(
        train_ds=train_ds,
        val_ds=val_ds,
        train_labels=train_labels,
        batch_size=batch_size,
        num_workers=num_workers,
        use_weighted_sampler=use_weighted_sampler,
        device=device,
        seed=seed,
    )

    def _build_last_payload(ep_num: int) -> Dict[str, Any]:
        return {
            "epoch": ep_num,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history_rows,
            "parameter_update_check": parameter_update_check,
            "config": saved_config_payload,
            "class_names": class_names,
            "metadata_encoder": metadata_encoder.to_dict() if metadata_encoder is not None else None,
            "rng_states": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            },
            "reproducibility": get_reproducibility_state(seed),
        }

    stopped_reason: Optional[str] = None
    try:
        for epoch in range(start_epoch, epochs + 1):
            res_chk = resource_monitor.check()
            if res_chk.should_stop:
                stopped_reason = res_chk.reason
                atomic_torch_save(_build_last_payload(max(0, epoch - 1)), last_model_path)
                logger.warning("Stopping training gracefully before epoch %d: %s", epoch, stopped_reason)
                break

            if freeze_backbone_epochs > 0 and epoch == freeze_backbone_epochs + 1:
                if partial_finetune_blocks > 0 and hasattr(model, "set_partial_finetune"):
                    trainable_params = model.set_partial_finetune(partial_finetune_blocks)
                    logger.info(
                        "Stage 2 (Partial Fine-Tune): Unfroze last %d block(s) + head (%d trainable params).",
                        partial_finetune_blocks,
                        trainable_params,
                    )
                else:
                    model.set_backbone_trainable(True)
                eff_scale = backbone_lr_scale if model.pretrained_loaded else 1.0
                optimizer = _build_optimizer(
                    model,
                    optimizer_name,
                    lr=lr,
                    weight_decay=weight_decay,
                    backbone_lr_scale=eff_scale,
                )
                rem_epochs = max(1, epochs - freeze_backbone_epochs)
                stage2_sched_cfg = dict(sched_cfg)
                if str(stage2_sched_cfg.get("name", "cosine")).strip().lower() == "cosine":
                    stage2_sched_cfg["t_max"] = rem_epochs
                scheduler, sched_kind = _build_scheduler(optimizer, stage2_sched_cfg, epochs=rem_epochs)
                logger.info(
                    "Stage 2 optimizer ready at epoch %d (head_lr=%.2e, backbone_lr=%.2e, rem_epochs=%d).",
                    epoch,
                    lr,
                    lr * eff_scale,
                    rem_epochs,
                )

            # Train epoch with OOM recovery
            while True:
                try:
                    train_loss, train_sec, train_steps, step_param_check = _run_train_epoch(
                        model=model,
                        loader=train_loader,
                        criterion=criterion,
                        optimizer=optimizer,
                        scaler=scaler,
                        device=device,
                        amp_enabled=amp_enabled,
                        grad_accum_steps=grad_accum_steps,
                        grad_clip_norm=grad_clip_norm,
                        max_steps=max_steps,
                        track_first_step=(parameter_update_check is None),
                        metadata_encoder=metadata_encoder,
                    )
                    global_step += train_steps
                    if step_param_check is not None and parameter_update_check is None:
                        parameter_update_check = step_param_check
                        logger.info("Parameter update check: %s", json.dumps(parameter_update_check))
                    break
                except Exception as exc:
                    if oom_recovery and _is_oom_error(exc) and batch_size > 1:
                        new_bs = max(1, batch_size // 2)
                        logger.warning(
                            "OOM detected at batch_size=%d (%s). Recovering with batch_size=%d.",
                            batch_size,
                            exc,
                            new_bs,
                        )
                        batch_size = new_bs
                        optimizer.zero_grad(set_to_none=True)
                        clear_device_cache(device)
                        train_loader, val_loader = _build_loaders(
                            train_ds=train_ds,
                            val_ds=val_ds,
                            train_labels=train_labels,
                            batch_size=batch_size,
                            num_workers=num_workers,
                            use_weighted_sampler=use_weighted_sampler,
                            device=device,
                            seed=seed + epoch,
                        )
                    else:
                        raise

            val_loss, val_metrics, val_sec = _run_val_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                amp_enabled=amp_enabled,
                class_names=class_names,
                max_steps=max_steps,
                metadata_encoder=metadata_encoder,
            )

            monitor_score = _compute_monitor_score(val_metrics, es_cfg)
            current_lr = float(optimizer.param_groups[0]["lr"])

            if scheduler is not None:
                if sched_kind == "plateau":
                    scheduler.step(monitor_score)
                else:
                    scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_accuracy": round(val_metrics["accuracy"], 6),
                "val_macro_f1": round(val_metrics["macro_f1"], 6),
                "val_weighted_f1": round(val_metrics["weighted_f1"], 6),
                "val_malignant_recall": round(val_metrics["malignant_recall"], 6),
                "val_malignant_fn": int(val_metrics["malignant_fn"]),
                "val_auroc": round(val_metrics["auroc"], 6),
                "monitor_score": round(monitor_score, 6),
                "lr": current_lr,
                "batch_size": batch_size,
                "train_sec": round(train_sec, 3),
                "val_sec": round(val_sec, 3),
                "train_steps": train_steps,
            }
            history_rows.append(row)
            _write_history_csv(history_path, history_rows)

            sec_per_step = train_sec / max(1, train_steps)
            logger.info(
                "Epoch %d/%d | train_loss=%.4f val_loss=%.4f acc=%.4f macro_f1=%.4f "
                "mal_recall=%.4f mal_fn=%d auroc=%.4f monitor=%.4f lr=%.2e | %.2fs (%.3fs/step)",
                epoch,
                epochs,
                train_loss,
                val_loss,
                val_metrics["accuracy"],
                val_metrics["macro_f1"],
                val_metrics["malignant_recall"],
                int(val_metrics["malignant_fn"]),
                val_metrics["auroc"],
                monitor_score,
                current_lr,
                train_sec + val_sec,
                sec_per_step,
            )

            stopped_early = False
            if monitor_score > best_score + min_delta:
                best_score = monitor_score
                best_epoch = epoch
                best_metrics = dict(val_metrics)
                epochs_without_improvement = 0
                checkpoint_payload = {
                    "model_state_dict": model.state_dict(),
                    "config": saved_config_payload,
                    "class_names": class_names,
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_score": best_score,
                    "val_metrics": val_metrics,
                    "metadata_encoder": metadata_encoder.to_dict() if metadata_encoder is not None else None,
                    "reproducibility": get_reproducibility_state(seed),
                }
                atomic_torch_save(checkpoint_payload, best_model_path)
                logger.info("Saved new best checkpoint to %s (monitor_score=%.4f)", best_model_path, best_score)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    stopped_early = True

            # Persist atomic resumable last_classifier.pth at the end of every epoch
            atomic_torch_save(_build_last_payload(epoch), last_model_path)

            res_chk_end = resource_monitor.check()
            if res_chk_end.should_stop:
                stopped_reason = res_chk_end.reason
                logger.warning("Stopping training gracefully after epoch %d: %s", epoch, stopped_reason)
                break

            if stopped_early:
                logger.info(
                    "Early stopping triggered at epoch %d (best_epoch=%d, best_score=%.4f).",
                    epoch,
                    best_epoch,
                    best_score,
                )
                break
    except KeyboardInterrupt:
        completed_ep = history_rows[-1]["epoch"] if history_rows else max(0, start_epoch - 1)
        atomic_torch_save(_build_last_payload(int(completed_ep)), last_model_path)
        stopped_reason = "KeyboardInterrupt (Ctrl+C)"
        logger.warning("Training interrupted by Ctrl+C. Saved atomic checkpoint to %s", last_model_path)

    train_counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=num_classes)
    train_dist = {
        class_names[i]: {
            "count": int(train_counts[i]),
            "proportion": round(float(train_counts[i] / max(1, len(train_labels))), 6),
        }
        for i in range(num_classes)
    }
    train_diag_path = history_path.parent / "training_diagnostics.json"
    train_diag_payload = {
        "backbone": model.backbone_name,
        "pretrained_loaded": model.pretrained_loaded,
        "train_num_samples": int(len(train_labels)),
        "train_class_distribution": train_dist,
        "use_weighted_sampler": use_weighted_sampler,
        "class_weight_mode": class_weight_mode,
        "class_weights": [round(float(w), 6) for w in class_weights] if class_weights is not None else None,
        "label_smoothing": label_smoothing,
        "parameter_update_check": parameter_update_check,
        "best_epoch": best_epoch,
        "best_score": round(best_score, 6) if best_score > -math.inf else None,
        "epochs_completed": len(history_rows),
    }
    with open(train_diag_path, "w", encoding="utf-8") as fh:
        json.dump(train_diag_payload, fh, indent=2)

    return {
        "best_model_path": str(best_model_path),
        "last_model_path": str(last_model_path),
        "classifier_config_path": str(classifier_config_path),
        "class_mapping_path": str(class_mapping_path),
        "training_history_path": str(history_path),
        "training_diagnostics_path": str(train_diag_path),
        "parameter_update_check": parameter_update_check,
        "best_epoch": best_epoch,
        "best_score": round(best_score, 6) if best_score > -math.inf else None,
        "best_val_metrics": best_metrics,
        "epochs_completed": len(history_rows),
        "history": history_rows,
        "stopped_reason": stopped_reason,
        "resource_monitor": resource_monitor.summary(),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train BoneGuard AI Radiograph Classifier")
    parser.add_argument("--config", type=str, default="configs/classification.yaml")
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        help="mobilenet_v3_small | efficientnet_b0 | efficientnet_v2_s | resnet50 | convnext_tiny | densenet121",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--image-size", type=int, nargs="+", default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Cap batches per epoch for smoke tests.")
    parser.add_argument("--subset", type=int, default=None, help="Limit train samples (val=subset//2) for smoke tests.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, help="auto | cpu | cuda")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP even on CUDA.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained ImageNet weights.")
    parser.add_argument("--mura-backbone", type=str, default=None, help="Path to MURA-pretrained backbone weights.")
    parser.add_argument("--roi-mode", type=str, default=None, choices=["none", "box_crop", "oracle_roi"])
    parser.add_argument("--roi-padding", type=float, default=None)
    parser.add_argument("--use-metadata-fusion", action="store_true", default=None)
    parser.add_argument("--checkpoint-path", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Path to last_classifier.pth to resume training.")
    parser.add_argument("--output-dir", type=str, default=None, help="Redirect all training outputs to this directory.")
    parser.add_argument("--cache-resized-dir", type=str, default=None, help="Directory to cache pre-resized PNGs.")
    parser.add_argument(
        "--class-weight-mode",
        type=str,
        default=None,
        choices=["sqrt", "effective_num", "inverse", "none"],
    )
    parser.add_argument("--effective-num-beta", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=None)
    parser.add_argument("--backbone-lr-scale", type=float, default=None)
    parser.add_argument("--head-warmup-lr", type=float, default=None)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    cfg = load_yaml_config(Path(args.config))
    overrides: Dict[str, Any] = {
        "backbone": args.backbone,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "image_size": args.image_size,
        "grad_accum_steps": args.grad_accum_steps,
        "max_steps": args.max_steps,
        "subset": args.subset,
        "seed": args.seed,
        "device": args.device,
        "no_amp": args.no_amp,
        "pretrained": False if args.no_pretrained else None,
        "mura_backbone_path": args.mura_backbone,
        "roi_mode": args.roi_mode,
        "roi_padding": args.roi_padding,
        "use_metadata_fusion": args.use_metadata_fusion,
        "checkpoint_path": args.checkpoint_path,
        "resume_from": args.resume,
        "output_dir": args.output_dir,
        "cache_resized_dir": args.cache_resized_dir,
        "class_weight_mode": args.class_weight_mode,
        "effective_num_beta": args.effective_num_beta,
        "label_smoothing": args.label_smoothing,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "backbone_lr_scale": args.backbone_lr_scale,
        "head_warmup_lr": args.head_warmup_lr,
    }
    summary = train_classifier(cfg, cli_overrides=overrides)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
