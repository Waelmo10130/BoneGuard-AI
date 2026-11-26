"""ROI-guided cropping utilities separating Oracle ROI benchmarking from real inference modes."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.data.annotations import extract_detection_boxes, parse_labelme_json

ORACLE_ROI_LABEL = "ORACLE_ROI — GROUND_TRUTH_ANNOTATIONS_AVAILABLE"
REAL_MODE_FULL_IMAGE = "full_image"
REAL_MODE_USER_ROI = "user_roi"
REAL_MODE_AUTO_DETECTOR_ROI = "auto_detector_roi"


@dataclass(frozen=True)
class ROICropMeta:
    """Coordinate transformation record from original radiograph to ROI crop."""

    orig_width: int
    orig_height: int
    crop_x1: int
    crop_y1: int
    crop_x2: int
    crop_y2: int
    input_mode: str
    margin_fraction: float
    boxes_merged: int = 0
    is_center_crop_fallback: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def merge_boxes_union(boxes_xyxy: Sequence[Sequence[float]]) -> Optional[Tuple[float, float, float, float]]:
    """Merge one or more ``[x1, y1, x2, y2]`` boxes into a single enclosing lesion ROI."""
    valid: List[Tuple[float, float, float, float]] = []
    for box in boxes_xyxy:
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        nx1, nx2 = min(x1, x2), max(x1, x2)
        ny1, ny2 = min(y1, y2), max(y1, y2)
        if nx2 > nx1 and ny2 > ny1:
            valid.append((nx1, ny1, nx2, ny2))
    if not valid:
        return None
    return (
        min(b[0] for b in valid),
        min(b[1] for b in valid),
        max(b[2] for b in valid),
        max(b[3] for b in valid),
    )


def crop_box_with_margin(
    rgb: np.ndarray,
    box_xyxy: Sequence[float],
    margin: float = 0.25,
    input_mode: str = REAL_MODE_USER_ROI,
    boxes_merged: int = 1,
    min_side_px: int = 16,
) -> Tuple[np.ndarray, ROICropMeta]:
    """Safely crop ``box_xyxy`` with fractional contextual margin clamped to image bounds."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    eff_margin = float(max(0.0, margin))
    pad_x = bw * eff_margin
    pad_y = bh * eff_margin

    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(w, int(math.ceil(x2 + pad_x)))
    cy2 = min(h, int(math.ceil(y2 + pad_y)))

    if (cx2 - cx1) < min_side_px or (cy2 - cy1) < min_side_px:
        return np.ascontiguousarray(rgb), ROICropMeta(
            orig_width=w,
            orig_height=h,
            crop_x1=0,
            crop_y1=0,
            crop_x2=w,
            crop_y2=h,
            input_mode=input_mode,
            margin_fraction=eff_margin,
            boxes_merged=boxes_merged,
            is_center_crop_fallback=False,
        )

    cropped = np.ascontiguousarray(rgb[cy1:cy2, cx1:cx2])
    return cropped, ROICropMeta(
        orig_width=w,
        orig_height=h,
        crop_x1=cx1,
        crop_y1=cy1,
        crop_x2=cx2,
        crop_y2=cy2,
        input_mode=input_mode,
        margin_fraction=eff_margin,
        boxes_merged=boxes_merged,
        is_center_crop_fallback=False,
    )


def center_crop_fraction(
    rgb: np.ndarray,
    fraction: float = 0.80,
    input_mode: str = ORACLE_ROI_LABEL,
) -> Tuple[np.ndarray, ROICropMeta]:
    """Consistent central-field crop for unannotated Normal radiographs in Oracle ROI experiments."""
    h, w = rgb.shape[:2]
    frac = float(np.clip(fraction, 0.4, 1.0))
    cw = max(16, int(round(w * frac)))
    ch = max(16, int(round(h * frac)))
    cx1 = max(0, (w - cw) // 2)
    cy1 = max(0, (h - ch) // 2)
    cx2 = min(w, cx1 + cw)
    cy2 = min(h, cy1 + ch)
    cropped = np.ascontiguousarray(rgb[cy1:cy2, cx1:cx2])
    return cropped, ROICropMeta(
        orig_width=w,
        orig_height=h,
        crop_x1=cx1,
        crop_y1=cy1,
        crop_x2=cx2,
        crop_y2=cy2,
        input_mode=input_mode,
        margin_fraction=0.0,
        boxes_merged=0,
        is_center_crop_fallback=True,
    )


def crop_oracle_roi(
    rgb: np.ndarray,
    ann_path: Optional[Path],
    base_margin: float = 0.25,
    jitter: float = 0.10,
    is_train: bool = False,
    normal_center_fraction: float = 0.80,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, ROICropMeta]:
    """Oracle ROI crop using ground-truth LabelMe annotations (never for real inference).

    - Tumor images with valid boxes: merges all valid lesion boxes, adds 25% contextual
      margin (+-10% jitter during training only), clamps safely to image boundaries.
    - Normal / unannotated images: applies deterministic 80% center crop (or slight
      training jitter on fraction if ``is_train=True``).
    """
    gen = rng if rng is not None else np.random.default_rng()
    boxes_xyxy: List[List[float]] = []

    if ann_path is not None and ann_path.is_file():
        try:
            ann = parse_labelme_json(ann_path)
            parsed = extract_detection_boxes(ann, prefer_rectangles=True)
            boxes_xyxy = [list(b["bbox_xyxy"]) for b in parsed]  # type: ignore[arg-type]
        except Exception:
            boxes_xyxy = []

    merged = merge_boxes_union(boxes_xyxy)
    if merged is not None:
        eff_margin = float(base_margin)
        if is_train and jitter > 0.0:
            eff_margin = max(0.0, eff_margin + float(gen.uniform(-jitter, jitter)))
        return crop_box_with_margin(
            rgb=rgb,
            box_xyxy=merged,
            margin=eff_margin,
            input_mode=ORACLE_ROI_LABEL,
            boxes_merged=len(boxes_xyxy),
        )

    eff_frac = float(normal_center_fraction)
    if is_train and jitter > 0.0:
        eff_frac = float(np.clip(eff_frac + gen.uniform(-0.05, 0.05), 0.65, 0.95))
    return center_crop_fraction(rgb, fraction=eff_frac, input_mode=ORACLE_ROI_LABEL)
