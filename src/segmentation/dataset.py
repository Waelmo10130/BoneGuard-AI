"""PyTorch Dataset, synchronized image-mask transforms, and DataLoaders for tumor segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional until OpenCV is installed
    cv2 = None  # type: ignore[assignment]

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.annotations import (
    SUBTYPE_TO_IDX,
    SUBTYPE_TO_SUPERCLASS,
    parse_labelme_json,
    polygons_to_mask,
)
from src.data.preprocessing import (
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResizeTransformMeta,
    load_image_rgb,
    normalize_to_tensor,
    resize_image,
)
from src.utils.device import pin_memory_enabled
from src.utils.logging import get_logger
from src.utils.reproducibility import get_torch_generator, seed_worker

logger = get_logger("boneguard.segmentation.dataset")

SUPERCLASS_MASK_MAP: Dict[str, int] = {
    name: (1 if super_cls == "Benign" else 2)
    for name, super_cls in SUBTYPE_TO_SUPERCLASS.items()
}
SUBTYPE_MASK_MAP: Dict[str, int] = {name: idx + 1 for name, idx in SUBTYPE_TO_IDX.items()}


@dataclass(frozen=True)
class SegmentationDatasetStats:
    """Summary of split sample filtering and polygon availability."""

    total_rows: int
    included_samples: int
    normal_samples: int
    tumor_samples: int
    skipped_tumor_missing_json: int
    skipped_tumor_no_polygons: int
    total_polygons: int


def _resize_mask_nearest(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a 2D mask to (width, height) using nearest-neighbor interpolation."""
    if cv2 is not None:
        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    pil_mask = Image.fromarray(mask)
    resized = pil_mask.resize((width, height), resample=Image.NEAREST)
    return np.asarray(resized, dtype=mask.dtype)


def resize_mask(
    mask: np.ndarray,
    meta: ResizeTransformMeta,
    pad_value: int = 0,
) -> np.ndarray:
    """Apply the exact ResizeTransformMeta geometry to a 2D mask using nearest-neighbor interpolation."""
    if meta.keep_aspect_ratio:
        resized = _resize_mask_nearest(mask, meta.resized_width, meta.resized_height)
        canvas = np.full(
            (meta.target_height, meta.target_width),
            fill_value=pad_value,
            dtype=mask.dtype,
        )
        canvas[
            meta.pad_top : meta.pad_top + meta.resized_height,
            meta.pad_left : meta.pad_left + meta.resized_width,
        ] = resized
        return canvas

    return _resize_mask_nearest(mask, meta.target_width, meta.target_height)


def resize_image_and_mask(
    image: np.ndarray,
    mask: np.ndarray,
    target_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    keep_aspect_ratio: bool = False,
    image_pad_value: int = 0,
    mask_pad_value: int = 0,
) -> Tuple[np.ndarray, np.ndarray, ResizeTransformMeta]:
    """Resize an RGB image and 2D mask with identical spatial mapping."""
    resized_img, meta = resize_image(
        image,
        target_size=target_size,
        keep_aspect_ratio=keep_aspect_ratio,
        pad_value=image_pad_value,
    )
    resized_mask = resize_mask(mask, meta=meta, pad_value=mask_pad_value)
    return resized_img, resized_mask, meta


def _mask_to_tensor(mask: np.ndarray, binary: bool = True) -> torch.Tensor:
    """Convert 2D mask (H, W) to tensor: float32 (1, H, W) if binary, else int64 (H, W)."""
    if binary:
        binary_arr = (mask > 0).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(binary_arr)).unsqueeze(0)
    return torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64)))


def build_seg_eval_transform(
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    keep_aspect_ratio: bool = False,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    binary: bool = True,
) -> Callable[[np.ndarray, np.ndarray], Tuple[torch.Tensor, torch.Tensor]]:
    """Deterministic synchronized evaluation transform for (image, mask)."""

    def _transform(image: np.ndarray, mask: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        resized_img, resized_mask, _ = resize_image_and_mask(
            image,
            mask,
            target_size=image_size,
            keep_aspect_ratio=keep_aspect_ratio,
        )
        img_tensor = normalize_to_tensor(resized_img, mean=mean, std=std)
        mask_tensor = _mask_to_tensor(resized_mask, binary=binary)
        return img_tensor, mask_tensor

    return _transform


def build_seg_train_transform(
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    keep_aspect_ratio: bool = False,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    binary: bool = True,
    horizontal_flip_prob: float = 0.5,
    rotation_limit: int = 10,
    scale_limit: float = 0.05,
    translate_limit: float = 0.03,
    brightness_contrast_prob: float = 0.3,
) -> Callable[[np.ndarray, np.ndarray], Tuple[torch.Tensor, torch.Tensor]]:
    """Synchronized training augmentation preserving exact image-mask pixel alignment."""
    try:
        import albumentations as A
    except ImportError:
        A = None

    if A is not None and cv2 is not None:
        aug = A.Compose(
            [
                A.HorizontalFlip(p=horizontal_flip_prob),
                A.Affine(
                    scale=(1.0 - scale_limit, 1.0 + scale_limit),
                    translate_percent=(-translate_limit, translate_limit),
                    rotate=(-rotation_limit, rotation_limit),
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.1,
                    contrast_limit=0.1,
                    p=brightness_contrast_prob,
                ),
            ],
            additional_targets={"seg_mask": "mask"},
        )

        def _transform_albu(image: np.ndarray, mask: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
            resized_img, resized_mask, _ = resize_image_and_mask(
                image,
                mask,
                target_size=image_size,
                keep_aspect_ratio=keep_aspect_ratio,
            )
            augmented = aug(image=resized_img, mask=resized_mask)
            img_tensor = normalize_to_tensor(augmented["image"], mean=mean, std=std)
            mask_tensor = _mask_to_tensor(augmented["mask"], binary=binary)
            return img_tensor, mask_tensor

        return _transform_albu

    rng = np.random.default_rng()

    def _transform_fallback(image: np.ndarray, mask: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        resized_img, resized_mask, _ = resize_image_and_mask(
            image,
            mask,
            target_size=image_size,
            keep_aspect_ratio=keep_aspect_ratio,
        )
        if rng.random() < horizontal_flip_prob:
            resized_img = np.ascontiguousarray(resized_img[:, ::-1, :])
            resized_mask = np.ascontiguousarray(resized_mask[:, ::-1])

        if rotation_limit > 0 and rng.random() < 0.5:
            angle = float(rng.uniform(-rotation_limit, rotation_limit))
            scale = float(rng.uniform(1.0 - scale_limit, 1.0 + scale_limit))
            if cv2 is not None:
                h, w = resized_img.shape[:2]
                mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
                resized_img = cv2.warpAffine(
                    resized_img,
                    mat,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                resized_mask = cv2.warpAffine(
                    resized_mask,
                    mat,
                    (w, h),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
            else:
                pil_img = Image.fromarray(resized_img, mode="RGB").rotate(
                    angle, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0)
                )
                pil_msk = Image.fromarray(resized_mask).rotate(
                    angle, resample=Image.NEAREST, expand=False, fillcolor=0
                )
                resized_img = np.asarray(pil_img, dtype=np.uint8)
                resized_mask = np.asarray(pil_msk, dtype=resized_mask.dtype)

        img_tensor = normalize_to_tensor(resized_img, mean=mean, std=std)
        mask_tensor = _mask_to_tensor(resized_mask, binary=binary)
        return img_tensor, mask_tensor

    return _transform_fallback


def _resolve_class_map(class_mode: str, classes: int) -> Tuple[bool, Optional[Dict[str, int]]]:
    mode = (class_mode or "binary").strip().lower()
    if classes == 1 or mode == "binary":
        return True, None
    if mode == "superclass":
        return False, SUPERCLASS_MASK_MAP
    if mode == "subtype":
        return False, SUBTYPE_MASK_MAP
    raise ValueError(f"Unsupported segmentation class_mode={class_mode!r} for classes={classes}")


class BTXRDSegmentationDataset(Dataset):
    """PyTorch Dataset for BTXRD bone tumor segmentation from LabelMe polygons."""

    def __init__(
        self,
        split_source: Union[str, Path, pd.DataFrame],
        raw_dir: Union[str, Path] = "data/raw",
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        keep_aspect_ratio: bool = False,
        class_mode: str = "binary",
        classes: int = 1,
        include_normals: bool = True,
        skip_tumor_without_polygons: bool = True,
        fallback_to_rectangle: bool = False,
        transform: Optional[Callable[[np.ndarray, np.ndarray], Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_metadata: bool = False,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        if isinstance(split_source, pd.DataFrame):
            raw_df = split_source.copy()
        else:
            raw_df = pd.read_csv(split_source)

        self.raw_dir = Path(raw_dir)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.keep_aspect_ratio = bool(keep_aspect_ratio)
        self.class_mode = class_mode
        self.classes = int(classes)
        self.binary, self.class_map = _resolve_class_map(class_mode, self.classes)
        self.include_normals = bool(include_normals)
        self.skip_tumor_without_polygons = bool(skip_tumor_without_polygons)
        self.fallback_to_rectangle = bool(fallback_to_rectangle)
        self.return_metadata = bool(return_metadata)
        self.transform = transform or build_seg_eval_transform(
            image_size=self.image_size,
            keep_aspect_ratio=self.keep_aspect_ratio,
            mean=mean,
            std=std,
            binary=self.binary,
        )

        self.records: List[Dict[str, object]] = []
        skipped_missing_json = 0
        skipped_no_polygons = 0
        normal_count = 0
        tumor_count = 0
        total_polygons = 0

        for _, row in raw_df.iterrows():
            image_id = str(row["image_id"])
            is_tumor = int(row.get("target_binary", row.get("tumor", 0))) == 1

            if not is_tumor and not self.include_normals:
                continue

            img_rel = str(row.get("image_rel_path") or (Path("images") / image_id))
            ann_rel = str(
                row.get("annotation_rel_path") or (Path("Annotations") / f"{Path(image_id).stem}.json")
            )
            ann_path = self.raw_dir / ann_rel

            if not is_tumor:
                normal_count += 1
                self.records.append(
                    {
                        "image_id": image_id,
                        "image_path": self.raw_dir / img_rel,
                        "annotation_path": None,
                        "is_tumor": False,
                        "target_3class": str(row.get("target_3class", "Normal")),
                        "primary_subtype": str(row.get("primary_subtype", "normal")),
                        "num_polygons": 0,
                    }
                )
                continue

            if not ann_path.is_file():
                skipped_missing_json += 1
                logger.warning(
                    "Tumor image %s missing LabelMe annotation JSON at %s; skipping (never fabricating mask).",
                    image_id,
                    ann_path,
                )
                if self.skip_tumor_without_polygons:
                    continue

            poly_count = 0
            if ann_path.is_file():
                ann = parse_labelme_json(ann_path)
                valid_polys = [s for s in ann.shapes if s.shape_type == "polygon" and len(s.points) >= 3]
                poly_count = len(valid_polys)
                if poly_count == 0 and not self.fallback_to_rectangle:
                    skipped_no_polygons += 1
                    logger.warning(
                        "Tumor image %s has 0 valid polygon shapes in %s; skipping rather than fabricating mask.",
                        image_id,
                        ann_path,
                    )
                    if self.skip_tumor_without_polygons:
                        continue

            tumor_count += 1
            total_polygons += poly_count
            self.records.append(
                {
                    "image_id": image_id,
                    "image_path": self.raw_dir / img_rel,
                    "annotation_path": ann_path if ann_path.is_file() else None,
                    "is_tumor": True,
                    "target_3class": str(row.get("target_3class", "Tumor")),
                    "primary_subtype": str(row.get("primary_subtype", "unknown")),
                    "num_polygons": poly_count,
                }
            )

        self.stats = SegmentationDatasetStats(
            total_rows=len(raw_df),
            included_samples=len(self.records),
            normal_samples=normal_count,
            tumor_samples=tumor_count,
            skipped_tumor_missing_json=skipped_missing_json,
            skipped_tumor_no_polygons=skipped_no_polygons,
            total_polygons=total_polygons,
        )

    def __len__(self) -> int:
        return len(self.records)

    def _build_mask(self, record: Dict[str, object], orig_w: int, orig_h: int) -> np.ndarray:
        ann_path = record["annotation_path"]
        if ann_path is None:
            return np.zeros((orig_h, orig_w), dtype=np.uint8)

        ann = parse_labelme_json(ann_path)  # type: ignore[arg-type]
        mask_w = ann.image_width if ann.image_width > 0 else orig_w
        mask_h = ann.image_height if ann.image_height > 0 else orig_h

        mask = polygons_to_mask(
            shapes=ann.shapes,
            height=mask_h,
            width=mask_w,
            class_map=self.class_map,
            binary=self.binary,
            fallback_to_rectangle=self.fallback_to_rectangle,
        )
        if mask_w != orig_w or mask_h != orig_h:
            mask = _resize_mask_nearest(mask, orig_w, orig_h)
        return mask

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = rec["image_path"]
        rgb, (orig_w, orig_h), orig_mode = load_image_rgb(img_path)  # type: ignore[arg-type]
        mask = self._build_mask(rec, orig_w=orig_w, orig_h=orig_h)

        img_tensor, mask_tensor = self.transform(rgb, mask)

        if not self.return_metadata:
            return img_tensor, mask_tensor

        meta = {
            "image_id": str(rec["image_id"]),
            "image_path": str(img_path),
            "is_tumor": bool(rec["is_tumor"]),
            "target_3class": str(rec["target_3class"]),
            "primary_subtype": str(rec["primary_subtype"]),
            "num_polygons": int(rec["num_polygons"]),  # type: ignore[arg-type]
            "orig_width": orig_w,
            "orig_height": orig_h,
            "orig_mode": orig_mode,
        }
        return img_tensor, mask_tensor, meta


def create_segmentation_dataloaders(
    splits_dir: Union[str, Path] = "data/splits",
    raw_dir: Union[str, Path] = "data/raw",
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    keep_aspect_ratio: bool = False,
    class_mode: str = "binary",
    classes: int = 1,
    include_normals: bool = True,
    batch_size: int = 8,
    num_workers: int = 0,
    seed: int = 42,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    horizontal_flip_prob: float = 0.5,
    rotation_limit: int = 10,
    scale_limit: float = 0.05,
    translate_limit: float = 0.03,
    brightness_contrast_prob: float = 0.3,
    return_metadata: bool = False,
) -> Tuple[Dict[str, DataLoader], Dict[str, SegmentationDatasetStats]]:
    """Create train, val, and test DataLoaders with synchronized image-mask transforms."""
    splits_path = Path(splits_dir)
    binary = classes == 1 or class_mode == "binary"

    train_tf = build_seg_train_transform(
        image_size=image_size,
        keep_aspect_ratio=keep_aspect_ratio,
        mean=mean,
        std=std,
        binary=binary,
        horizontal_flip_prob=horizontal_flip_prob,
        rotation_limit=rotation_limit,
        scale_limit=scale_limit,
        translate_limit=translate_limit,
        brightness_contrast_prob=brightness_contrast_prob,
    )
    eval_tf = build_seg_eval_transform(
        image_size=image_size,
        keep_aspect_ratio=keep_aspect_ratio,
        mean=mean,
        std=std,
        binary=binary,
    )

    datasets = {
        "train": BTXRDSegmentationDataset(
            splits_path / "train.csv",
            raw_dir=raw_dir,
            image_size=image_size,
            keep_aspect_ratio=keep_aspect_ratio,
            class_mode=class_mode,
            classes=classes,
            include_normals=include_normals,
            transform=train_tf,
            return_metadata=return_metadata,
            mean=mean,
            std=std,
        ),
        "val": BTXRDSegmentationDataset(
            splits_path / "val.csv",
            raw_dir=raw_dir,
            image_size=image_size,
            keep_aspect_ratio=keep_aspect_ratio,
            class_mode=class_mode,
            classes=classes,
            include_normals=include_normals,
            transform=eval_tf,
            return_metadata=return_metadata,
            mean=mean,
            std=std,
        ),
        "test": BTXRDSegmentationDataset(
            splits_path / "test.csv",
            raw_dir=raw_dir,
            image_size=image_size,
            keep_aspect_ratio=keep_aspect_ratio,
            class_mode=class_mode,
            classes=classes,
            include_normals=include_normals,
            transform=eval_tf,
            return_metadata=return_metadata,
            mean=mean,
            std=std,
        ),
    }

    pin_mem = pin_memory_enabled()
    generator = get_torch_generator(seed)
    worker_init = seed_worker if num_workers > 0 else None

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            worker_init_fn=worker_init,
            generator=generator,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
        ),
    }
    stats = {split: ds.stats for split, ds in datasets.items()}
    return loaders, stats
