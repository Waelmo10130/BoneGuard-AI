"""BTXRD metadata and LabelMe JSON annotation parser, validator, and converters."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:  # pragma: no cover - PIL fallback when OpenCV is absent
    cv2 = None

CLASS_3_NAMES: Tuple[str, ...] = ("Normal", "Benign", "Malignant")
CLASS_3_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_3_NAMES)}
IDX_TO_CLASS_3: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_3_NAMES)}

SUBTYPE_NAMES: Tuple[str, ...] = (
    "osteochondroma",
    "multiple osteochondromas",
    "simple bone cyst",
    "giant cell tumor",
    "osteofibroma",
    "synovial osteochondroma",
    "other bt",
    "osteosarcoma",
    "other mt",
)
SUBTYPE_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(SUBTYPE_NAMES)}
SUBTYPE_TO_SUPERCLASS: Dict[str, str] = {
    "osteochondroma": "Benign",
    "multiple osteochondromas": "Benign",
    "simple bone cyst": "Benign",
    "giant cell tumor": "Benign",
    "osteofibroma": "Benign",
    "synovial osteochondroma": "Benign",
    "other bt": "Benign",
    "osteosarcoma": "Malignant",
    "other mt": "Malignant",
}

ANATOMICAL_SITE_COLUMNS: Tuple[str, ...] = (
    "hand",
    "ulna",
    "radius",
    "humerus",
    "foot",
    "tibia",
    "fibula",
    "femur",
    "hip bone",
    "ankle-joint",
    "knee-joint",
    "hip-joint",
    "wrist-joint",
    "elbow-joint",
    "shoulder-joint",
)
ANATOMICAL_REGION_COLUMNS: Tuple[str, ...] = ("upper limb", "lower limb", "pelvis")
VIEW_COLUMNS: Tuple[str, ...] = ("frontal", "lateral", "oblique")


@dataclass(frozen=True)
class AnnotationShape:
    """Single LabelMe annotation shape (rectangle, polygon, etc.)."""

    label: str
    shape_type: str
    points: List[Tuple[float, float]]
    group_id: Optional[int] = None
    flags: Dict[str, object] = field(default_factory=dict)

    @property
    def superclass(self) -> str:
        return SUBTYPE_TO_SUPERCLASS.get(self.label, "Unknown")


@dataclass(frozen=True)
class ImageAnnotation:
    """Parsed LabelMe annotation file for a single radiograph."""

    json_path: str
    image_path: str
    image_width: int
    image_height: int
    shapes: List[AnnotationShape]
    version: str = ""
    has_image_data: bool = False

    @property
    def rectangles(self) -> List[AnnotationShape]:
        return [s for s in self.shapes if s.shape_type == "rectangle"]

    @property
    def polygons(self) -> List[AnnotationShape]:
        return [s for s in self.shapes if s.shape_type == "polygon"]

    @property
    def labels(self) -> List[str]:
        return sorted({s.label for s in self.shapes})


def _resolve_active_flags(row: pd.Series, columns: Sequence[str], default: str = "none") -> str:
    active = [col for col in columns if int(row.get(col, 0) or 0) == 1]
    return ";".join(active) if active else default


def load_metadata_table(raw_dir: Union[str, Path] = "data/raw") -> pd.DataFrame:
    """Load `dataset.xlsx` (or `.csv` fallback) and add canonical target/path columns.

    Ignores Office temporary lockfiles (`~$*`).
    """
    raw_path = Path(raw_dir)
    xlsx_candidates = [
        p for p in sorted(raw_path.glob("*.xlsx")) if not p.name.startswith("~$")
    ]
    csv_candidates = [
        p for p in sorted(raw_path.glob("*.csv")) if not p.name.startswith("~$")
    ]

    if xlsx_candidates:
        df = pd.read_excel(xlsx_candidates[0], sheet_name=0)
    elif csv_candidates:
        df = pd.read_csv(csv_candidates[0])
    else:
        raise FileNotFoundError(f"No dataset.xlsx or CSV metadata file found in {raw_path}")

    df = df.copy()
    df["image_id"] = df["image_id"].astype(str).str.strip()

    # Derive canonical 3-class target (Normal / Benign / Malignant)
    conditions = [
        (df["tumor"].astype(int) == 0),
        (df["benign"].astype(int) == 1) & (df["malignant"].astype(int) == 0),
        (df["malignant"].astype(int) == 1),
    ]
    choices = ["Normal", "Benign", "Malignant"]
    df["target_3class"] = np.select(conditions, choices, default="Unknown")
    df["target_3class_idx"] = df["target_3class"].map(CLASS_3_TO_IDX).fillna(-1).astype(int)
    df["target_binary"] = df["tumor"].astype(int)

    # Derive subtype and anatomical summaries
    active_subtypes_list: List[str] = []
    primary_subtype_list: List[str] = []
    anat_site_list: List[str] = []
    anat_region_list: List[str] = []
    view_list: List[str] = []

    for _, row in df.iterrows():
        sub_active = [c for c in SUBTYPE_NAMES if int(row.get(c, 0) or 0) == 1]
        active_subtypes_list.append(";".join(sub_active) if sub_active else "normal")
        primary_subtype_list.append(sub_active[0] if sub_active else "normal")
        anat_site_list.append(_resolve_active_flags(row, ANATOMICAL_SITE_COLUMNS, default="unspecified"))
        anat_region_list.append(_resolve_active_flags(row, ANATOMICAL_REGION_COLUMNS, default="unspecified"))
        view_list.append(_resolve_active_flags(row, VIEW_COLUMNS, default="unspecified"))

    df["all_subtypes"] = active_subtypes_list
    df["primary_subtype"] = primary_subtype_list
    df["anatomical_site"] = anat_site_list
    df["anatomical_region"] = anat_region_list
    df["view_type"] = view_list

    # Resolve image & annotation relative paths
    images_dir = raw_path / "images"
    ann_dir = raw_path / "Annotations"
    df["image_rel_path"] = df["image_id"].apply(lambda x: str(Path("images") / x))
    df["image_exists"] = df["image_id"].apply(lambda x: (images_dir / x).is_file())
    df["annotation_rel_path"] = df["image_id"].apply(
        lambda x: str(Path("Annotations") / f"{Path(x).stem}.json")
    )
    df["has_annotation"] = df["image_id"].apply(
        lambda x: (ann_dir / f"{Path(x).stem}.json").is_file()
    )
    return df


def parse_labelme_json(json_path: Union[str, Path]) -> ImageAnnotation:
    """Parse a LabelMe JSON annotation file cleanly."""
    p = Path(json_path)
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    shapes: List[AnnotationShape] = []
    for raw_shape in data.get("shapes", []) or []:
        pts_raw = raw_shape.get("points", []) or []
        points = [(float(pt[0]), float(pt[1])) for pt in pts_raw if len(pt) >= 2]
        shapes.append(
            AnnotationShape(
                label=str(raw_shape.get("label", "")).strip(),
                shape_type=str(raw_shape.get("shape_type", "")).strip().lower(),
                points=points,
                group_id=raw_shape.get("group_id"),
                flags=dict(raw_shape.get("flags") or {}),
            )
        )

    return ImageAnnotation(
        json_path=str(p),
        image_path=str(data.get("imagePath", "")),
        image_width=int(data.get("imageWidth", 0) or 0),
        image_height=int(data.get("imageHeight", 0) or 0),
        shapes=shapes,
        version=str(data.get("version", "")),
        has_image_data=data.get("imageData") is not None,
    )


def _clamp_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[float, float, float, float]:
    nx1, nx2 = (min(x1, x2), max(x1, x2))
    ny1, ny2 = (min(y1, y2), max(y1, y2))
    if width is not None:
        nx1 = float(np.clip(nx1, 0.0, float(width)))
        nx2 = float(np.clip(nx2, 0.0, float(width)))
    if height is not None:
        ny1 = float(np.clip(ny1, 0.0, float(height)))
        ny2 = float(np.clip(ny2, 0.0, float(height)))
    return float(nx1), float(ny1), float(nx2), float(ny2)


def polygon_to_bbox(
    points: Sequence[Sequence[float]],
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[float, float, float, float]:
    """Convert polygon vertex coordinates into [x1, y1, x2, y2] bounding box."""
    if not points:
        raise ValueError("Cannot compute bbox from empty points sequence")
    xs = [float(pt[0]) for pt in points]
    ys = [float(pt[1]) for pt in points]
    return _clamp_bbox(min(xs), min(ys), max(xs), max(ys), width=width, height=height)


def rectangle_to_bbox(
    points: Sequence[Sequence[float]],
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[float, float, float, float]:
    """Convert a 2-point LabelMe rectangle into ordered [x1, y1, x2, y2]."""
    if len(points) < 2:
        raise ValueError(f"Rectangle requires at least 2 points, got {len(points)}")
    return polygon_to_bbox(points[:2], width=width, height=height)


def shape_to_bbox(
    shape: AnnotationShape,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[float, float, float, float]:
    """Convert any AnnotationShape (rectangle or polygon) to [x1, y1, x2, y2]."""
    if shape.shape_type == "rectangle":
        return rectangle_to_bbox(shape.points, width=width, height=height)
    return polygon_to_bbox(shape.points, width=width, height=height)


def bbox_to_yolo(
    bbox: Sequence[float],
    width: int,
    height: int,
) -> Tuple[float, float, float, float]:
    """Convert pixel [x1, y1, x2, y2] to normalized YOLO [x_center, y_center, w, h]."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}")
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return xc / width, yc / height, bw / width, bh / height


def polygons_to_mask(
    shapes: Sequence[AnnotationShape],
    height: int,
    width: int,
    class_map: Optional[Dict[str, int]] = None,
    binary: bool = True,
    fallback_to_rectangle: bool = False,
) -> np.ndarray:
    """Rasterize LabelMe polygon annotations into a 2D segmentation mask (H, W).

    Args:
        shapes: Sequence of AnnotationShape objects.
        height: Output mask height.
        width: Output mask width.
        class_map: Optional mapping from shape.label -> integer class ID (>0).
        binary: If True, returns uint8 mask with values {0, 1}.
        fallback_to_rectangle: If True and no polygons exist, fills rectangles.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    polygons = [s for s in shapes if s.shape_type == "polygon" and len(s.points) >= 3]

    if polygons:
        if cv2 is not None:
            for shape in polygons:
                value = 1 if binary else int((class_map or {}).get(shape.label, 1))
                pts = np.round(np.asarray(shape.points, dtype=np.float32)).astype(np.int32)
                pts[:, 0] = np.clip(pts[:, 0], 0, max(0, width - 1))
                pts[:, 1] = np.clip(pts[:, 1], 0, max(0, height - 1))
                cv2.fillPoly(mask, [pts], color=value)
            return mask

        pil_mask = Image.fromarray(mask, mode="L")
        draw = ImageDraw.Draw(pil_mask)
        for shape in polygons:
            value = 1 if binary else int((class_map or {}).get(shape.label, 1))
            pts = [
                (
                    int(np.clip(round(x), 0, max(0, width - 1))),
                    int(np.clip(round(y), 0, max(0, height - 1))),
                )
                for x, y in shape.points
            ]
            draw.polygon(pts, fill=value)
        return np.asarray(pil_mask, dtype=np.uint8)

    if fallback_to_rectangle:
        if cv2 is not None:
            for shape in shapes:
                if shape.shape_type == "rectangle" and len(shape.points) >= 2:
                    x1, y1, x2, y2 = rectangle_to_bbox(shape.points, width=width, height=height)
                    value = 1 if binary else int((class_map or {}).get(shape.label, 1))
                    cv2.rectangle(
                        mask,
                        (int(round(x1)), int(round(y1))),
                        (int(round(x2)), int(round(y2))),
                        color=value,
                        thickness=-1,
                    )
            return mask

        pil_mask = Image.fromarray(mask, mode="L")
        draw = ImageDraw.Draw(pil_mask)
        for shape in shapes:
            if shape.shape_type == "rectangle" and len(shape.points) >= 2:
                x1, y1, x2, y2 = rectangle_to_bbox(shape.points, width=width, height=height)
                value = 1 if binary else int((class_map or {}).get(shape.label, 1))
                draw.rectangle([round(x1), round(y1), round(x2), round(y2)], fill=value)
        return np.asarray(pil_mask, dtype=np.uint8)
    return mask


def extract_detection_boxes(
    ann: ImageAnnotation,
    prefer_rectangles: bool = True,
    class_map: Optional[Dict[str, int]] = None,
) -> List[Dict[str, object]]:
    """Extract clean bounding box records from an ImageAnnotation.

    When both rectangles and polygons are present, prefers `rectangle` shapes
    (or `polygon` derived boxes if rectangles are absent/missing) so lesions are
    not double-counted as two overlapping boxes per lesion.
    """
    rects = [s for s in ann.shapes if s.shape_type == "rectangle" and len(s.points) >= 2]
    polys = [s for s in ann.shapes if s.shape_type == "polygon" and len(s.points) >= 3]

    chosen = rects if (prefer_rectangles and rects) else (polys if polys else rects)
    boxes: List[Dict[str, object]] = []
    for shape in chosen:
        x1, y1, x2, y2 = shape_to_bbox(
            shape,
            width=ann.image_width if ann.image_width > 0 else None,
            height=ann.image_height if ann.image_height > 0 else None,
        )
        if x2 <= x1 or y2 <= y1:
            continue
        cls_id = (
            class_map.get(shape.label, -1)
            if class_map is not None
            else SUBTYPE_TO_IDX.get(shape.label, -1)
        )
        boxes.append(
            {
                "label": shape.label,
                "superclass": shape.superclass,
                "class_id": cls_id,
                "shape_type": shape.shape_type,
                "bbox_xyxy": [x1, y1, x2, y2],
            }
        )
    return boxes


def validate_annotation(
    ann: ImageAnnotation,
    actual_width: Optional[int] = None,
    actual_height: Optional[int] = None,
) -> List[str]:
    """Validate a parsed ImageAnnotation and return human-readable warning strings."""
    warnings: List[str] = []
    if ann.image_width <= 0 or ann.image_height <= 0:
        warnings.append(f"Invalid declared dimensions: {ann.image_width}x{ann.image_height}")
    if actual_width is not None and actual_height is not None:
        if ann.image_width != actual_width or ann.image_height != actual_height:
            warnings.append(
                f"Dimension mismatch: JSON={ann.image_width}x{ann.image_height} "
                f"vs image={actual_width}x{actual_height}"
            )
    if not ann.shapes:
        warnings.append("No shapes found in annotation")

    w_bound = actual_width or ann.image_width
    h_bound = actual_height or ann.image_height
    for idx, shape in enumerate(ann.shapes):
        if shape.label not in SUBTYPE_TO_IDX:
            warnings.append(f"Shape[{idx}] unknown label: {shape.label!r}")
        if shape.shape_type == "rectangle" and len(shape.points) < 2:
            warnings.append(f"Shape[{idx}] rectangle has <2 points")
        elif shape.shape_type == "polygon" and len(shape.points) < 3:
            warnings.append(f"Shape[{idx}] polygon has <3 points")
        elif shape.shape_type not in ("rectangle", "polygon"):
            warnings.append(f"Shape[{idx}] unexpected shape_type: {shape.shape_type!r}")
        if shape.points and w_bound > 0 and h_bound > 0:
            xs = [p[0] for p in shape.points]
            ys = [p[1] for p in shape.points]
            if min(xs) < -1.0 or min(ys) < -1.0 or max(xs) > w_bound + 1.0 or max(ys) > h_bound + 1.0:
                warnings.append(
                    f"Shape[{idx}] coordinates out of bounds [0,{w_bound}]x[0,{h_bound}]"
                )
            x1, y1, x2, y2 = shape_to_bbox(shape, width=w_bound, height=h_bound)
            if x2 <= x1 or y2 <= y1:
                warnings.append(f"Shape[{idx}] degenerates to zero-area bbox")
    return warnings
