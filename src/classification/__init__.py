"""Bone tumor radiograph classification package for BoneGuard AI (lazy PEP 562 exports)."""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    # model.py
    "BoneTumorClassifier": ("src.classification.model", "BoneTumorClassifier"),
    "GRADCAM_TARGET_LAYER_DOCS": ("src.classification.model", "GRADCAM_TARGET_LAYER_DOCS"),
    "PRETRAINED_WEIGHT_SOURCES": ("src.classification.model", "PRETRAINED_WEIGHT_SOURCES"),
    "SUPPORTED_BACKBONES": ("src.classification.model", "SUPPORTED_BACKBONES"),
    "build_classifier": ("src.classification.model", "build_classifier"),
    "get_gradcam_target_layer": ("src.classification.model", "get_gradcam_target_layer"),
    "load_classifier_from_checkpoint": ("src.classification.model", "load_classifier_from_checkpoint"),
    "load_mura_backbone": ("src.classification.model", "load_mura_backbone"),
    "resolve_gradcam_target_layer": ("src.classification.model", "resolve_gradcam_target_layer"),
    # fusion.py
    "MetadataEncoder": ("src.classification.fusion", "MetadataEncoder"),
    "MetadataFusionClassifier": ("src.classification.fusion", "MetadataFusionClassifier"),
    # ensemble.py
    "ensemble_predict": ("src.classification.ensemble", "ensemble_predict"),
    # predict.py
    "ClassificationPredictor": ("src.classification.predict", "ClassificationPredictor"),
    "compute_ood_signals": ("src.classification.predict", "compute_ood_signals"),
    "compute_uncertainty_metrics": ("src.classification.predict", "compute_uncertainty_metrics"),
    # train.py
    "CachedResizedClassificationDataset": ("src.classification.train", "CachedResizedClassificationDataset"),
    "FocalLoss": ("src.classification.train", "FocalLoss"),
    "compute_smoothed_class_weights": ("src.classification.train", "compute_smoothed_class_weights"),
    "crop_roi_from_annotation": ("src.classification.train", "crop_roi_from_annotation"),
    "load_yaml_config": ("src.classification.train", "load_yaml_config"),
    "prepare_resized_cache": ("src.classification.train", "prepare_resized_cache"),
    "resolve_class_names": ("src.classification.train", "resolve_class_names"),
    "train_classifier": ("src.classification.train", "train_classifier"),
    # evaluate.py
    "calibrate_thresholds": ("src.classification.evaluate", "calibrate_thresholds"),
    "evaluate_classifier": ("src.classification.evaluate", "evaluate_classifier"),
    "run_split_inference": ("src.classification.evaluate", "run_split_inference"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)
