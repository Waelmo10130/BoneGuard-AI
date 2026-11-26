"""Shared pytest fixtures for BoneGuard AI test suite.

All fixtures operate exclusively inside pytest's ``tmp_path`` and never mutate
``data/raw/``, ``models/``, or ``outputs/``.
"""

from __future__ import annotations

import gc
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, ImageDraw

from src.classification.model import build_classifier
from src.data.annotations import ANATOMICAL_REGION_COLUMNS, ANATOMICAL_SITE_COLUMNS, CLASS_3_NAMES, SUBTYPE_NAMES, VIEW_COLUMNS
from src.data.splitting import run_splitting_pipeline
from src.segmentation.model import build_segmentation_model


def make_synthetic_radiograph(
    width: int = 128,
    height: int = 96,
    mode: str = "RGB",
    seed: int = 42,
    lesion_box: Optional[Tuple[int, int, int, int]] = (36, 28, 84, 68),
) -> Image.Image:
    """Create a deterministic synthetic radiograph-like PIL Image."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    # Vertical bone shaft gradient + subtle noise
    bone = np.exp(-((xx - width * 0.5) / max(6.0, width * 0.18)) ** 2) * 140.0
    bg = 35.0 + bone + rng.normal(0.0, 6.0, size=(height, width))
    if lesion_box is not None:
        x1, y1, x2, y2 = lesion_box
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rx, ry = max(4.0, (x2 - x1) / 2.0), max(4.0, (y2 - y1) / 2.0)
        blob = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)) * 85.0
        bg += blob
    gray = np.clip(bg, 0, 255).astype(np.uint8)

    if mode == "L":
        return Image.fromarray(gray, mode="L")
    if mode == "RGBA":
        rgb = np.stack([gray, gray, gray], axis=-1)
        alpha = np.full((height, width), 255, dtype=np.uint8)
        return Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")
    if mode == "I;16":
        arr16 = gray.astype(np.uint16) * 257
        return Image.fromarray(arr16)
    rgb = np.stack([gray, gray, gray], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def pil_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    """Serialize a PIL Image into encoded bytes."""
    buf = io.BytesIO()
    save_img = img.convert("RGB") if fmt.upper() in ("JPEG", "JPG") and img.mode not in ("RGB", "L") else img
    save_img.save(buf, format=fmt)
    return buf.getvalue()


def make_labelme_json(
    image_filename: str,
    width: int,
    height: int,
    shapes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Construct a LabelMe-compatible annotation dictionary."""
    return {
        "version": "5.2.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_filename,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }


def build_btxrd_row(
    image_id: str,
    center: int,
    age: int,
    gender: str,
    target_3class: str,
    subtype: Optional[str] = None,
    site: str = "tibia",
    region: str = "lower limb",
    view: str = "frontal",
) -> Dict[str, Any]:
    """Build a single 37-column row matching BTXRD dataset.xlsx schema."""
    row: Dict[str, Any] = {
        "image_id": image_id,
        "center": center,
        "age": age,
        "gender": gender,
        "tumor": 0 if target_3class == "Normal" else 1,
        "benign": 1 if target_3class == "Benign" else 0,
        "malignant": 1 if target_3class == "Malignant" else 0,
    }
    for sub in SUBTYPE_NAMES:
        row[sub] = 1 if (subtype is not None and sub == subtype) else 0
    for col in ANATOMICAL_SITE_COLUMNS:
        row[col] = 1 if col == site else 0
    for col in ANATOMICAL_REGION_COLUMNS:
        row[col] = 1 if col == region else 0
    for col in VIEW_COLUMNS:
        row[col] = 1 if col == view else 0
    return row


@pytest.fixture()
def sample_rgb_bytes() -> bytes:
    """Valid 128x96 RGB PNG bytes."""
    return pil_to_bytes(make_synthetic_radiograph(128, 96, mode="RGB", seed=10), fmt="PNG")


@pytest.fixture()
def sample_jpeg_bytes() -> bytes:
    """Valid 128x96 RGB JPEG bytes."""
    return pil_to_bytes(make_synthetic_radiograph(128, 96, mode="RGB", seed=11), fmt="JPEG")


@pytest.fixture()
def sample_gray_bytes() -> bytes:
    """Valid 128x96 grayscale PNG bytes."""
    return pil_to_bytes(make_synthetic_radiograph(128, 96, mode="L", seed=12), fmt="PNG")


@pytest.fixture()
def synthetic_btxrd_workspace(tmp_path: Path) -> Dict[str, Path]:
    """Create a complete synthetic BTXRD raw + splits workspace inside ``tmp_path``.

    Includes:
    - Exact SHA-256 duplicate pair (`IMG0001.png` == `IMG0002.png`)
    - Consecutive multi-view series (`IMG0003.png` frontal + `IMG0004.png` lateral)
    - Normal, Benign (`osteochondroma`, `simple bone cyst`), and Malignant (`osteosarcoma`) samples
    - LabelMe JSONs with rectangle + polygon shapes (and one polygon-only file)
    - An Office lockfile `~$dataset.xlsx` that must be ignored
    """
    raw_dir = tmp_path / "data" / "raw"
    images_dir = raw_dir / "images"
    ann_dir = raw_dir / "Annotations"
    splits_dir = tmp_path / "data" / "splits"
    images_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        # Exact duplicate pair (Normal)
        ("IMG0001.png", 1, 20, "M", "Normal", None, "tibia", "lower limb", "frontal", 101, False, "RGB"),
        ("IMG0002.png", 2, 35, "F", "Normal", None, "femur", "lower limb", "frontal", 101, False, "RGB"),
        # Consecutive multi-view series sharing (center, age, gender, target_3class, anatomical_region)
        ("IMG0003.png", 1, 14, "M", "Benign", "osteochondroma", "tibia", "lower limb", "frontal", 201, True, "L"),
        ("IMG0004.png", 1, 14, "M", "Benign", "osteochondroma", "tibia", "lower limb", "lateral", 202, True, "RGB"),
        # Distinct Benign samples
        ("IMG0005.png", 2, 19, "F", "Benign", "simple bone cyst", "humerus", "upper limb", "frontal", 203, True, "RGB"),
        ("IMG0006.png", 3, 28, "M", "Benign", "osteochondroma", "femur", "lower limb", "oblique", 204, True, "RGB"),
        ("IMG0007.png", 1, 22, "F", "Benign", "giant cell tumor", "radius", "upper limb", "frontal", 205, True, "RGB"),
        # Distinct Malignant samples
        ("IMG0008.png", 1, 16, "M", "Malignant", "osteosarcoma", "femur", "lower limb", "frontal", 301, True, "RGB"),
        ("IMG0009.png", 2, 17, "F", "Malignant", "osteosarcoma", "tibia", "lower limb", "lateral", 302, True, "RGB"),
        ("IMG0010.png", 3, 45, "M", "Malignant", "other mt", "hip bone", "pelvis", "frontal", 303, True, "RGB"),
        # Extra Normal samples
        ("IMG0011.png", 2, 30, "F", "Normal", None, "hand", "upper limb", "frontal", 401, False, "L"),
        ("IMG0012.png", 3, 50, "M", "Normal", None, "foot", "lower limb", "lateral", 402, False, "RGB"),
    ]

    rows: List[Dict[str, Any]] = []
    for idx, (img_id, center, age, gender, cls3, subtype, site, region, view, seed, has_ann, mode) in enumerate(specs):
        w, h = (128, 96) if idx % 2 == 0 else (112, 112)
        lesion = (30, 24, 78, 68) if cls3 != "Normal" else None
        img = make_synthetic_radiograph(w, h, mode=mode, seed=seed, lesion_box=lesion)
        img_path = images_dir / img_id
        img.save(img_path)

        # Ensure IMG0001 and IMG0002 are byte-identical SHA-256 duplicates
        if img_id == "IMG0002.png":
            img_path.write_bytes((images_dir / "IMG0001.png").read_bytes())

        rows.append(
            build_btxrd_row(
                image_id=img_id,
                center=center,
                age=age,
                gender=gender,
                target_3class=cls3,
                subtype=subtype,
                site=site,
                region=region,
                view=view,
            )
        )

        if has_ann and subtype is not None:
            shapes: List[Dict[str, Any]] = []
            # Make IMG0010 polygon-only to exercise polygon fallback path
            if img_id != "IMG0010.png":
                shapes.append(
                    {
                        "label": subtype,
                        "points": [[28.0, 22.0], [80.0, 70.0]],
                        "group_id": None,
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                )
            shapes.append(
                {
                    "label": subtype,
                    "points": [[30.0, 24.0], [78.0, 24.0], [78.0, 68.0], [30.0, 68.0]],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                }
            )
            payload = make_labelme_json(img_id, width=w, height=h, shapes=shapes)
            (ann_dir / f"{Path(img_id).stem}.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )

    df = pd.DataFrame(rows)
    df.to_excel(raw_dir / "dataset.xlsx", index=False)
    # Write a fake Office lockfile that load_metadata_table must skip
    (raw_dir / "~$dataset.xlsx").write_bytes(b"lockfile")

    split_summary = run_splitting_pipeline(
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        dhash_threshold=4,
        group_strategy="duplicate_and_series",
        ratios=(0.60, 0.20, 0.20),
        seed=42,
    )

    return {
        "root": tmp_path,
        "raw_dir": raw_dir,
        "images_dir": images_dir,
        "ann_dir": ann_dir,
        "splits_dir": splits_dir,
        "split_summary": split_summary,
    }


@pytest.fixture()
def synthetic_models_dir(tmp_path: Path) -> Path:
    """Create lightweight trained-format classifier + segmenter checkpoints in ``tmp_path``."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Classifier (efficientnet_b0, pretrained=False, 64x64 for fast CPU tests)
    torch.manual_seed(42)
    cls_model = build_classifier(
        backbone_name="efficientnet_b0",
        num_classes=3,
        pretrained=False,
        dropout=0.1,
        backend="torchvision",
    )
    cls_cfg = {
        "backbone": "efficientnet_b0",
        "backend": "torchvision",
        "num_classes": 3,
        "dropout": 0.1,
        "image_size": [64, 64],
        "keep_aspect_ratio": False,
        "class_names": list(CLASS_3_NAMES),
        "model_version": "efficientnet_b0-test-v1",
    }
    ckpt_path = models_dir / "best_classifier.pth"
    torch.save(
        {
            "model_state_dict": cls_model.state_dict(),
            "config": cls_cfg,
            "class_names": list(CLASS_3_NAMES),
        },
        ckpt_path,
    )
    (models_dir / "classifier_config.json").write_text(json.dumps(cls_cfg, indent=2), encoding="utf-8")
    (models_dir / "class_mapping.json").write_text(
        json.dumps(
            {
                "task": "3class",
                "class_names": list(CLASS_3_NAMES),
                "class_to_idx": {name: i for i, name in enumerate(CLASS_3_NAMES)},
                "idx_to_class": {str(i): name for i, name in enumerate(CLASS_3_NAMES)},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Segmenter (PurePyTorchUNet with small base_channels=8 for fast CPU tests)
    seg_model, seg_meta = build_segmentation_model(
        encoder_name="pure_pytorch_unet",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        force_fallback=True,
        base_channels=8,
    )
    seg_cfg = {
        "model_version": "unet-pure-test-v1",
        "architecture": seg_meta["architecture"],
        "backend": seg_meta["backend"],
        "encoder_name": seg_meta["encoder_name"],
        "in_channels": 3,
        "classes": 1,
        "image_size": [64, 64],
        "keep_aspect_ratio": False,
        "threshold": 0.5,
    }
    torch.save(
        {
            "model_state_dict": seg_model.state_dict(),
            "model_meta": seg_meta,
            "image_size": [64, 64],
            "keep_aspect_ratio": False,
            "classes": 1,
            "in_channels": 3,
            "threshold": 0.5,
            "model_version": "unet-pure-test-v1",
        },
        models_dir / "best_segmenter.pth",
    )
    (models_dir / "segmentation_config.json").write_text(json.dumps(seg_cfg, indent=2), encoding="utf-8")

    return models_dir


class StubDetectionPredictor:
    """Lightweight deterministic detector stub matching DetectionPredictor's public contract."""

    def __init__(self, available: bool = True, model_version: str = "yolov8n-stub-v1") -> None:
        self._available = available
        self.model_version = model_version if available else None
        self.unavailable_reason = None if available else "Stub detector disabled"

    @property
    def is_available(self) -> bool:
        return self._available

    @property
    def available(self) -> bool:
        return self._available

    def predict(
        self,
        source: Any,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        save_vis_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        if not self._available:
            return {
                "status": "unavailable",
                "modality": "xray",
                "detections": [],
                "num_detections": 0,
                "model_version": None,
                "inference_time_ms": 0.0,
                "annotated_image_path": None,
                "warnings": [self.unavailable_reason or "Detector unavailable."],
            }

        annotated_path: Optional[str] = None
        if save_vis_path is not None:
            out = Path(save_vis_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            canvas = Image.new("RGB", (128, 96), color=(0, 0, 0))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([28, 22, 80, 70], outline=(40, 200, 90), width=2)
            canvas.save(out)
            annotated_path = str(out)

        return {
            "status": "ok",
            "modality": "xray",
            "detections": [
                {
                    "bbox_xyxy": [28.0, 22.0, 80.0, 70.0],
                    "bbox_xyxy_norm": [28.0 / 128.0, 22.0 / 96.0, 80.0 / 128.0, 70.0 / 96.0],
                    "confidence": 0.87,
                    "class_id": 0,
                    "label": "Benign",
                }
            ],
            "num_detections": 1,
            "top_label": "Benign",
            "top_confidence": 0.87,
            "image_size": [128, 96],
            "model_version": self.model_version,
            "inference_time_ms": 1.25,
            "annotated_image_path": annotated_path,
            "warnings": [],
        }


@pytest.fixture()
def stub_detector() -> StubDetectionPredictor:
    """Return an available deterministic detector stub."""
    return StubDetectionPredictor(available=True)


@pytest.fixture(autouse=True)
def _collect_garbage_after_test() -> Any:
    """Reclaim PyTorch tensors/models between tests on 8 GB Windows hosts."""
    yield
    gc.collect()
