"""Explainability utilities for BoneGuard AI."""

from src.explainability.gradcam import (
    GRADCAM_DISCLAIMER,
    SUPPORTED_BACKBONE_TARGET_LAYERS,
    GradCAM,
    GradCAMResult,
    apply_colormap,
    generate_gradcam_artifacts,
    overlay_heatmap,
    resolve_gradcam_target_layer,
)

__all__ = [
    "GRADCAM_DISCLAIMER",
    "GradCAM",
    "GradCAMResult",
    "SUPPORTED_BACKBONE_TARGET_LAYERS",
    "apply_colormap",
    "generate_gradcam_artifacts",
    "overlay_heatmap",
    "resolve_gradcam_target_layer",
]
