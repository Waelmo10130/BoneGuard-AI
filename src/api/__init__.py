"""FastAPI serving layer and unified inference pipeline for BoneGuard AI."""

from src.api.main import app, create_app
from src.api.pipeline import BoneGuardPipeline
from src.api.schemas import (
    ClassificationResponse,
    DetectionBox,
    DetectionResponse,
    ErrorResponse,
    FullAnalysisResponse,
    GradCAMArtifactInfo,
    HealthResponse,
    ImageValidationInfo,
    ModalitySupportInfo,
    ModelComponentInfo,
    ModelsInfoResponse,
    OODCheckInfo,
    SegmentationResponse,
    UncertaintyInfo,
)

__all__ = [
    "BoneGuardPipeline",
    "ClassificationResponse",
    "DetectionBox",
    "DetectionResponse",
    "ErrorResponse",
    "FullAnalysisResponse",
    "GradCAMArtifactInfo",
    "HealthResponse",
    "ImageValidationInfo",
    "ModalitySupportInfo",
    "ModelComponentInfo",
    "ModelsInfoResponse",
    "OODCheckInfo",
    "SegmentationResponse",
    "UncertaintyInfo",
    "app",
    "create_app",
]
