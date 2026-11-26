"""BoneGuard AI tumor detection package (YOLOv8 data preparation, training, and inference)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.detection.predict import DetectionPredictor
    from src.detection.prepare_data import CLASS_MODES, get_class_mapping, prepare_yolo_dataset
    from src.detection.train import load_detection_config, train_detector

__all__ = [
    "CLASS_MODES",
    "DetectionPredictor",
    "get_class_mapping",
    "load_detection_config",
    "prepare_yolo_dataset",
    "train_detector",
]


def __getattr__(name: str) -> Any:
    if name == "DetectionPredictor":
        from src.detection.predict import DetectionPredictor

        return DetectionPredictor
    if name in ("CLASS_MODES", "get_class_mapping", "prepare_yolo_dataset"):
        from src.detection import prepare_data

        return getattr(prepare_data, name)
    if name in ("load_detection_config", "train_detector"):
        from src.detection import train

        return getattr(train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
