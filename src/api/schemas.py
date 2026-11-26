"""Pydantic v2 request and response schemas for the BoneGuard AI FastAPI service."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


MEDICAL_SAFETY_DISCLAIMER = (
    "Decision-support research output only. This automated analysis is NOT a clinical "
    "diagnosis and must be reviewed by a qualified radiologist or orthopedic oncologist."
)

GRADCAM_DISCLAIMER = (
    "Grad-CAM visualizes relative model gradient sensitivity for the predicted class and "
    "is NOT proof of a medically correct diagnosis or exact anatomical tumor boundary."
)


class ImageValidationInfo(BaseModel):
    """Metadata produced during upload and image integrity validation."""

    model_config = ConfigDict(extra="ignore")

    filename: Optional[str] = None
    content_type: Optional[str] = None
    width: int = 0
    height: int = 0
    mode: str = ""
    channels: int = 0
    file_size_bytes: int = 0
    exif_orientation: Optional[int] = None
    is_valid: bool = False
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """Response schema for ``GET /health``."""

    model_config = ConfigDict(extra="ignore")

    status: str = Field(..., description="Service health status ('ok' or 'degraded').")
    service: str = "BoneGuard AI"
    version: str = "0.1.0"
    device: str = "cpu"
    models_loaded: Dict[str, bool] = Field(default_factory=dict)
    supported_modalities: List[str] = Field(default_factory=lambda: ["xray"])
    timestamp_utc: str


class UncertaintyInfo(BaseModel):
    """Predictive uncertainty metrics surfaced by the classification model."""

    model_config = ConfigDict(extra="allow")

    predictive_entropy: Optional[float] = None
    normalized_entropy: Optional[float] = None
    top2_margin: Optional[float] = None
    needs_review: Optional[bool] = None


class OODCheckInfo(BaseModel):
    """Lightweight radiograph out-of-distribution screening metrics."""

    model_config = ConfigDict(extra="allow")

    ood_score: Optional[float] = None
    is_ood_suspected: Optional[bool] = None


class ClassificationResponse(BaseModel):
    """Response schema for ``POST /predict/classification``."""

    model_config = ConfigDict(extra="ignore")

    status: str = Field(..., description="'ok', 'unavailable', 'unsupported_modality', or 'error'.")
    modality: str = "xray"
    input_mode: str = "full_image"
    roi_box_used: Optional[List[float]] = None
    predicted_class: Optional[str] = None
    probabilities: Dict[str, float] = Field(default_factory=dict)
    uncertainty: Optional[UncertaintyInfo] = None
    ood: Optional[OODCheckInfo] = None
    model_version: Optional[str] = None
    inference_time_ms: float = 0.0
    warnings: List[str] = Field(default_factory=list)


class DetectionBox(BaseModel):
    """Single detected lesion bounding box in original image pixel coordinates."""

    model_config = ConfigDict(extra="ignore")

    xyxy: List[float] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2] in original pixels.")
    confidence: float = Field(..., ge=0.0, le=1.0)
    label: str
    class_id: Optional[int] = None


class DetectionResponse(BaseModel):
    """Response schema for ``POST /predict/detection``."""

    model_config = ConfigDict(extra="ignore")

    status: str = Field(..., description="'ok', 'unavailable', 'unsupported_modality', or 'error'.")
    modality: str = "xray"
    detections: List[DetectionBox] = Field(default_factory=list)
    num_detections: int = 0
    model_version: Optional[str] = None
    inference_time_ms: float = 0.0
    annotated_image_path: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class SegmentationResponse(BaseModel):
    """Response schema for ``POST /predict/segmentation``."""

    model_config = ConfigDict(extra="ignore")

    status: str = Field(..., description="'ok', 'unavailable', 'unsupported_modality', or 'error'.")
    modality: str = "xray"
    mask_path: Optional[str] = None
    overlay_path: Optional[str] = None
    tumor_area_pixels: int = 0
    tumor_area_ratio: float = 0.0
    model_version: Optional[str] = None
    inference_time_ms: float = 0.0
    warnings: List[str] = Field(default_factory=list)


class GradCAMArtifactInfo(BaseModel):
    """Paths and metadata for generated Grad-CAM explainability artifacts."""

    model_config = ConfigDict(extra="ignore")

    status: str = Field(..., description="'ok', 'unavailable', or 'error'.")
    target_class: Optional[str] = None
    target_layer: Optional[str] = None
    original_path: Optional[str] = None
    heatmap_path: Optional[str] = None
    overlay_path: Optional[str] = None
    inference_time_ms: float = 0.0
    disclaimer: str = GRADCAM_DISCLAIMER
    error: Optional[str] = None


class FullAnalysisResponse(BaseModel):
    """Unified multi-model diagnostic analysis response for ``POST /predict/full-analysis``."""

    model_config = ConfigDict(extra="ignore")

    request_id: str
    status: str = Field(
        ...,
        description="'ok', 'partial', 'unavailable', 'unsupported_modality', or 'error'.",
    )
    modality: str = "xray"
    validation: ImageValidationInfo
    classification: Optional[ClassificationResponse] = None
    detection: Optional[DetectionResponse] = None
    segmentation: Optional[SegmentationResponse] = None
    gradcam: Optional[GradCAMArtifactInfo] = None
    pdf_report_path: Optional[str] = None
    model_versions: Dict[str, Optional[str]] = Field(default_factory=dict)
    execution_times_ms: Dict[str, float] = Field(default_factory=dict)
    total_inference_time_ms: float = 0.0
    warnings: List[str] = Field(default_factory=list)


class ModelComponentInfo(BaseModel):
    """Status and provenance of an individual model component."""

    model_config = ConfigDict(extra="ignore")

    name: str
    loaded: bool = False
    status: str = Field(..., description="'loaded', 'unavailable', or 'not_implemented'.")
    version: Optional[str] = None
    weights_path: Optional[str] = None
    config_path: Optional[str] = None
    modality: str = "xray"
    notes: Optional[str] = None


class ModalitySupportInfo(BaseModel):
    """Validation and implementation status for an imaging modality."""

    model_config = ConfigDict(extra="ignore")

    modality: str
    status: str = Field(..., description="'supported' or 'not_implemented'.")
    validated: bool = False
    supported_tasks: List[str] = Field(default_factory=list)
    notes: str = ""


class ModelsInfoResponse(BaseModel):
    """Response schema for ``GET /models/info``."""

    model_config = ConfigDict(extra="ignore")

    service: str = "BoneGuard AI"
    device: str = "cpu"
    models: Dict[str, ModelComponentInfo] = Field(default_factory=dict)
    modalities: Dict[str, ModalitySupportInfo] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Structured error payload for HTTP 4xx/5xx responses."""

    model_config = ConfigDict(extra="ignore")

    status: str = "error"
    error_code: str
    detail: str
    modality: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
