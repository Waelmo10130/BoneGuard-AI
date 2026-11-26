"""PyTorch Dataset and DataLoader utilities for BTXRD radiograph classification."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.data.annotations import CLASS_3_TO_IDX, SUBTYPE_TO_IDX
from src.data.preprocessing import (
    DEFAULT_IMAGE_SIZE,
    build_eval_transform,
    build_train_transform,
    load_image_rgb,
)


class BTXRDClassificationDataset(Dataset):
    """PyTorch Dataset for BTXRD bone tumor classification.

    Supports:
    - task="3class": Normal (0), Benign (1), Malignant (2)
    - task="binary": Normal (0), Tumor (1)
    - task="subtype": 9 tumor subtypes + Normal (0..9) or tumor-only 9 subtypes
    """

    def __init__(
        self,
        split_source: Union[str, Path, pd.DataFrame],
        raw_dir: Union[str, Path] = "data/raw",
        task: str = "3class",
        transform: Optional[Callable[[np.ndarray], torch.Tensor]] = None,
        return_metadata: bool = False,
        tumor_only_for_subtype: bool = False,
    ) -> None:
        if isinstance(split_source, pd.DataFrame):
            df = split_source.copy()
        else:
            df = pd.read_csv(split_source)

        self.raw_dir = Path(raw_dir)
        self.task = task
        self.transform = transform or build_eval_transform(DEFAULT_IMAGE_SIZE)
        self.return_metadata = return_metadata

        if task == "subtype" and tumor_only_for_subtype:
            df = df[df["target_binary"].astype(int) == 1].reset_index(drop=True)

        self.df = df.reset_index(drop=True)
        self.labels = self._build_labels()

    def _build_labels(self) -> np.ndarray:
        if self.task == "3class":
            return self.df["target_3class"].map(CLASS_3_TO_IDX).to_numpy(dtype=np.int64)
        if self.task == "binary":
            return self.df["target_binary"].to_numpy(dtype=np.int64)
        if self.task == "subtype":
            mapping = {**SUBTYPE_TO_IDX, "normal": len(SUBTYPE_TO_IDX)}
            return self.df["primary_subtype"].map(mapping).to_numpy(dtype=np.int64)
        raise ValueError(f"Unsupported task: {self.task!r}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.raw_dir / str(row["image_rel_path"])
        rgb, (orig_w, orig_h), orig_mode = load_image_rgb(img_path)
        tensor = self.transform(rgb)
        label = int(self.labels[idx])

        if not self.return_metadata:
            return tensor, label

        meta: Dict[str, object] = {
            "image_id": str(row["image_id"]),
            "image_path": str(img_path),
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


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights normalized to mean 1.0."""
    arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = len(arr) / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def create_weighted_sampler(labels: Sequence[int]) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler inversely proportional to class frequency."""
    arr = np.asarray(labels, dtype=np.int64)
    num_classes = int(arr.max()) + 1 if len(arr) > 0 else 1
    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    sample_weights = 1.0 / counts[arr]
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(arr),
        replacement=True,
    )


def create_dataloaders(
    splits_dir: Union[str, Path] = "data/splits",
    raw_dir: Union[str, Path] = "data/raw",
    task: str = "3class",
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    keep_aspect_ratio: bool = False,
    batch_size: int = 16,
    num_workers: int = 0,
    use_weighted_sampler: bool = False,
    return_metadata: bool = False,
) -> Dict[str, DataLoader]:
    """Create train, val, and test DataLoaders using identical eval preprocessing."""
    splits_path = Path(splits_dir)
    train_tf = build_train_transform(
        image_size=image_size, keep_aspect_ratio=keep_aspect_ratio
    )
    eval_tf = build_eval_transform(
        image_size=image_size, keep_aspect_ratio=keep_aspect_ratio
    )

    train_ds = BTXRDClassificationDataset(
        splits_path / "train.csv",
        raw_dir=raw_dir,
        task=task,
        transform=train_tf,
        return_metadata=return_metadata,
    )
    val_ds = BTXRDClassificationDataset(
        splits_path / "val.csv",
        raw_dir=raw_dir,
        task=task,
        transform=eval_tf,
        return_metadata=return_metadata,
    )
    test_ds = BTXRDClassificationDataset(
        splits_path / "test.csv",
        raw_dir=raw_dir,
        task=task,
        transform=eval_tf,
        return_metadata=return_metadata,
    )

    sampler = create_weighted_sampler(train_ds.labels) if use_weighted_sampler else None
    pin_mem = torch.cuda.is_available()

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_mem,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
        ),
    }
