"""FastAPI route definitions for BoneGuard AI inference and diagnostics."""

from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import anyio
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from fastapi.responses import JSONResponse

from src.api.pipeline import BoneGuardPipeline
from src.api.schemas import (
    ClassificationResponse,
    DetectionResponse,
    ErrorResponse,
    FullAnalysisResponse,
    HealthResponse,
    ImageValidationInfo,
    ModelsInfoResponse,
    SegmentationResponse,
)
from src.data.preprocessing import SUPPORTED_IMAGE_EXTENSIONS

router = APIRouter()

_HTTP_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)

ALLOWED_IMAGE_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/x-ms-bmp",
    "image/tiff",
    "image/x-tiff",
    "application/octet-stream",
}


def get_pipeline(request: Request) -> BoneGuardPipeline:
    """Resolve the shared ``BoneGuardPipeline`` instance from application state."""
    pipeline: Optional[BoneGuardPipeline] = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        pipeline = BoneGuardPipeline()
        request.app.state.pipeline = pipeline
    return pipeline


def _max_upload_bytes() -> int:
    raw_mb = os.getenv("BONEGUARD_MAX_UPLOAD_MB", "20")
    try:
        mb = max(1, int(raw_mb))
    except ValueError:
        mb = 20
    return mb * 1024 * 1024


def _resolve_modality(request: Request, form_modality: Optional[str]) -> str:
    query_modality = request.query_params.get("modality")
    raw = query_modality if query_modality is not None else (form_modality or "xray")
    return raw.strip().lower()


def _unsupported_modality_response(pipeline: BoneGuardPipeline, modality: str) -> JSONResponse:
    detail = pipeline.describe_modality_rejection(modality)
    payload = ErrorResponse(
        status="unsupported_modality",
        error_code="unsupported_modality",
        detail=detail,
        modality=modality,
        warnings=[detail],
    )
    return JSONResponse(
        status_code=_HTTP_422,
        content=payload.model_dump(),
    )


def _invalid_param_response(param_name: str, detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=_HTTP_422,
        content=ErrorResponse(
            error_code="invalid_query_parameter",
            detail=f"Invalid parameter '{param_name}': {detail}",
        ).model_dump(),
    )


def _parse_float_param(
    request: Request,
    form_value: Optional[str],
    param_name: str,
    default: Optional[float] = None,
    min_value: float = 0.0,
    max_value: float = 1.0,
    aliases: Tuple[str, ...] = (),
) -> Tuple[Optional[float], Optional[JSONResponse]]:
    """Safely parse and range-check an optional float parameter from query or form."""
    raw: Optional[str] = None
    for name in (param_name, *aliases):
        if name in request.query_params:
            raw = request.query_params.get(name)
            break
    if raw is None:
        raw = form_value

    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return default, None

    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, _invalid_param_response(param_name, f"expected a numeric float, got {raw!r}.")

    if not math.isfinite(val):
        return None, _invalid_param_response(param_name, f"expected a finite float, got {raw!r}.")

    if val < min_value or val > max_value:
        return None, _invalid_param_response(
            param_name,
            f"value {val} out of allowed range [{min_value}, {max_value}].",
        )
    return val, None


def _parse_bool_param(
    request: Request,
    form_value: Optional[str],
    param_name: str,
    default: bool = False,
) -> Tuple[bool, Optional[JSONResponse]]:
    """Safely parse a boolean flag from query or form parameters."""
    raw = request.query_params.get(param_name) if param_name in request.query_params else form_value
    if raw is None:
        return default, None
    if isinstance(raw, bool):
        return raw, None
    norm = str(raw).strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True, None
    if norm in ("0", "false", "no", "off", ""):
        return False, None
    return default, _invalid_param_response(param_name, f"expected boolean ('true'/'false'), got {raw!r}.")


def _parse_roi_box_param(
    request: Request,
    form_value: Optional[str],
) -> Tuple[Optional[list[float]], Optional[JSONResponse]]:
    raw = request.query_params.get("roi_box") if "roi_box" in request.query_params else form_value
    if raw is None or not str(raw).strip():
        return None, None
    txt = str(raw).strip()
    try:
        if txt.startswith("["):
            import json as _json
            vals = _json.loads(txt)
        else:
            vals = [float(p.strip()) for p in txt.split(",")]
        if not isinstance(vals, list) or len(vals) != 4:
            raise ValueError("roi_box must have exactly 4 coordinates: x1,y1,x2,y2")
        coords = [float(v) for v in vals]
        if not all(math.isfinite(v) and v >= 0.0 for v in coords):
            raise ValueError("roi_box coordinates must be finite and >= 0")
        return coords, None
    except Exception as exc:
        return None, _invalid_param_response("roi_box", str(exc))


def _parse_metadata_json_param(
    request: Request,
    form_value: Optional[str],
) -> Tuple[Optional[Dict[str, Any]], Optional[JSONResponse]]:
    raw = request.query_params.get("metadata_json") if "metadata_json" in request.query_params else form_value
    if raw is None or not str(raw).strip():
        return None, None
    try:
        parsed = json.loads(str(raw))
        if not isinstance(parsed, dict):
            raise ValueError("metadata_json must decode to a JSON object")
        return parsed, None
    except Exception as exc:
        return None, _invalid_param_response("metadata_json", str(exc))


async def _read_and_validate_upload(
    file: UploadFile,
    pipeline: BoneGuardPipeline,
) -> Tuple[Optional[bytes], Optional[ImageValidationInfo], Optional[JSONResponse]]:
    """Read uploaded bytes and enforce extension, MIME, size, and PIL integrity checks."""
    filename = file.filename or ""
    content_type = (file.content_type or "").split(";")[0].strip().lower()

    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in SUPPORTED_IMAGE_EXTENSIONS:
            detail = (
                f"Unsupported file extension '{ext}'. "
                f"Supported extensions: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}."
            )
            return (
                None,
                None,
                JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content=ErrorResponse(
                        error_code="unsupported_file_type",
                        detail=detail,
                    ).model_dump(),
                ),
            )

    if content_type and content_type not in ALLOWED_IMAGE_MIME_TYPES:
        detail = f"Unsupported content type '{content_type}'. Upload a valid X-ray image."
        return (
            None,
            None,
            JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=ErrorResponse(
                    error_code="unsupported_mime_type",
                    detail=detail,
                ).model_dump(),
            ),
        )

    image_bytes = await file.read()
    if not image_bytes:
        return (
            None,
            None,
            JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=ErrorResponse(
                    error_code="empty_file",
                    detail="Uploaded file is empty.",
                ).model_dump(),
            ),
        )

    max_bytes = _max_upload_bytes()
    if len(image_bytes) > max_bytes:
        return (
            None,
            None,
            JSONResponse(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                content=ErrorResponse(
                    error_code="file_too_large",
                    detail=f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
                ).model_dump(),
            ),
        )

    validation = pipeline.validate_upload(
        image_bytes=image_bytes,
        filename=filename or None,
        content_type=content_type or None,
    )
    if not validation.is_valid:
        return (
            None,
            validation,
            JSONResponse(
                status_code=_HTTP_422,
                content=ErrorResponse(
                    error_code="invalid_image",
                    detail=validation.error or "Corrupt or unreadable image file.",
                ).model_dump(),
            ),
        )

    return image_bytes, validation, None


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(pipeline: BoneGuardPipeline = Depends(get_pipeline)) -> HealthResponse:
    """Return service liveness and loaded status for each model component."""
    return pipeline.get_health()


@router.get("/models/info", response_model=ModelsInfoResponse, tags=["System"])
def models_info(pipeline: BoneGuardPipeline = Depends(get_pipeline)) -> ModelsInfoResponse:
    """Return model availability, versions, paths, and modality support stubs."""
    return pipeline.get_models_info()


@router.post(
    "/predict/classification",
    response_model=ClassificationResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ClassificationResponse}},
    tags=["Inference"],
)
async def predict_classification(
    request: Request,
    file: UploadFile = File(..., description="Radiograph image file (JPEG/PNG/BMP/TIFF)."),
    modality: Optional[str] = Form(default=None, description="Imaging modality ('xray' supported)."),
    roi_box: Optional[str] = Form(default=None, description="Optional user ROI box 'x1,y1,x2,y2' in original pixels."),
    metadata_json: Optional[str] = Form(default=None, description="Optional JSON object with age, gender, anatomical_region, view_type."),
    pipeline: BoneGuardPipeline = Depends(get_pipeline),
) -> ClassificationResponse | JSONResponse:
    """Classify an uploaded bone X-ray as Normal, Benign, or Malignant."""
    resolved_modality = _resolve_modality(request, modality)
    if not pipeline.is_supported_modality(resolved_modality):
        return _unsupported_modality_response(pipeline, resolved_modality)

    parsed_roi, roi_err = _parse_roi_box_param(request, roi_box)
    if roi_err is not None:
        return roi_err

    parsed_meta, meta_err = _parse_metadata_json_param(request, metadata_json)
    if meta_err is not None:
        return meta_err

    image_bytes, validation, error_resp = await _read_and_validate_upload(file, pipeline)
    if error_resp is not None or image_bytes is None:
        return error_resp  # type: ignore[return-value]

    result = await anyio.to_thread.run_sync(
        functools.partial(
            pipeline.predict_classification,
            image_bytes=image_bytes,
            modality=resolved_modality,
            validation=validation,
            roi_box=parsed_roi,
            metadata=parsed_meta,
        )
    )
    if result.status == "unavailable":
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=result.model_dump())
    return result


@router.post(
    "/predict/detection",
    response_model=DetectionResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": DetectionResponse}},
    tags=["Inference"],
)
async def predict_detection(
    request: Request,
    file: UploadFile = File(..., description="Radiograph image file (JPEG/PNG/BMP/TIFF)."),
    modality: Optional[str] = Form(default=None, description="Imaging modality ('xray' supported)."),
    conf_threshold: Optional[str] = Form(default=None, description="Optional detection confidence threshold [0.0, 1.0]."),
    pipeline: BoneGuardPipeline = Depends(get_pipeline),
) -> DetectionResponse | JSONResponse:
    """Detect tumor lesion bounding boxes on an uploaded bone X-ray."""
    resolved_modality = _resolve_modality(request, modality)
    if not pipeline.is_supported_modality(resolved_modality):
        return _unsupported_modality_response(pipeline, resolved_modality)

    resolved_conf, param_err = _parse_float_param(
        request,
        conf_threshold,
        "conf_threshold",
        default=None,
        min_value=0.0,
        max_value=1.0,
    )
    if param_err is not None:
        return param_err

    image_bytes, validation, error_resp = await _read_and_validate_upload(file, pipeline)
    if error_resp is not None or image_bytes is None:
        return error_resp  # type: ignore[return-value]

    result = await anyio.to_thread.run_sync(
        functools.partial(
            pipeline.predict_detection,
            image_bytes=image_bytes,
            modality=resolved_modality,
            conf_threshold=resolved_conf,
            save_artifacts=True,
            validation=validation,
        )
    )
    if result.status == "unavailable":
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=result.model_dump())
    return result


@router.post(
    "/predict/segmentation",
    response_model=SegmentationResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": SegmentationResponse}},
    tags=["Inference"],
)
async def predict_segmentation(
    request: Request,
    file: UploadFile = File(..., description="Radiograph image file (JPEG/PNG/BMP/TIFF)."),
    modality: Optional[str] = Form(default=None, description="Imaging modality ('xray' supported)."),
    threshold: Optional[str] = Form(default=None, description="Optional mask binarization threshold [0.0, 1.0]."),
    seg_threshold: Optional[str] = Form(default=None, description="Alias for mask binarization threshold [0.0, 1.0]."),
    pipeline: BoneGuardPipeline = Depends(get_pipeline),
) -> SegmentationResponse | JSONResponse:
    """Segment tumor region mask on an uploaded bone X-ray."""
    resolved_modality = _resolve_modality(request, modality)
    if not pipeline.is_supported_modality(resolved_modality):
        return _unsupported_modality_response(pipeline, resolved_modality)

    resolved_thresh, param_err = _parse_float_param(
        request,
        seg_threshold if seg_threshold is not None else threshold,
        "seg_threshold",
        default=None,
        min_value=0.0,
        max_value=1.0,
        aliases=("threshold",),
    )
    if param_err is not None:
        return param_err

    image_bytes, validation, error_resp = await _read_and_validate_upload(file, pipeline)
    if error_resp is not None or image_bytes is None:
        return error_resp  # type: ignore[return-value]

    result = await anyio.to_thread.run_sync(
        functools.partial(
            pipeline.predict_segmentation,
            image_bytes=image_bytes,
            modality=resolved_modality,
            threshold=resolved_thresh,
            save_artifacts=True,
            validation=validation,
        )
    )
    if result.status == "unavailable":
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=result.model_dump())
    return result


@router.post(
    "/predict/full-analysis",
    response_model=FullAnalysisResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": FullAnalysisResponse}},
    tags=["Inference"],
)
async def predict_full_analysis(
    request: Request,
    file: UploadFile = File(..., description="Radiograph image file (JPEG/PNG/BMP/TIFF)."),
    modality: Optional[str] = Form(default=None, description="Imaging modality ('xray' supported)."),
    gradcam_alpha: Optional[str] = Form(default=None, description="Overlay alpha [0.0, 1.0] for Grad-CAM visualization."),
    export_pdf: Optional[str] = Form(default=None, description="Whether to generate a diagnostic PDF report."),
    roi_box: Optional[str] = Form(default=None, description="Optional user ROI box 'x1,y1,x2,y2' for classification."),
    metadata_json: Optional[str] = Form(default=None, description="Optional JSON object with age, gender, anatomical_region, view_type."),
    pipeline: BoneGuardPipeline = Depends(get_pipeline),
) -> FullAnalysisResponse | JSONResponse:
    """Run unified classification, detection, segmentation, and Grad-CAM analysis."""
    resolved_modality = _resolve_modality(request, modality)
    if not pipeline.is_supported_modality(resolved_modality):
        return _unsupported_modality_response(pipeline, resolved_modality)

    parsed_roi, roi_err = _parse_roi_box_param(request, roi_box)
    if roi_err is not None:
        return roi_err

    parsed_meta, meta_err = _parse_metadata_json_param(request, metadata_json)
    if meta_err is not None:
        return meta_err

    resolved_alpha, alpha_err = _parse_float_param(
        request,
        gradcam_alpha,
        "gradcam_alpha",
        default=0.4,
        min_value=0.0,
        max_value=1.0,
    )
    if alpha_err is not None or resolved_alpha is None:
        return alpha_err  # type: ignore[return-value]

    resolved_pdf, pdf_err = _parse_bool_param(request, export_pdf, "export_pdf", default=False)
    if pdf_err is not None:
        return pdf_err

    image_bytes, validation, error_resp = await _read_and_validate_upload(file, pipeline)
    if error_resp is not None or image_bytes is None:
        return error_resp  # type: ignore[return-value]

    result = await anyio.to_thread.run_sync(
        functools.partial(
            pipeline.run_full_analysis,
            image_bytes=image_bytes,
            modality=resolved_modality,
            save_artifacts=True,
            gradcam_alpha=resolved_alpha,
            export_pdf=resolved_pdf,
            validation=validation,
            roi_box=parsed_roi,
            metadata=parsed_meta,
        )
    )
    if result.status == "unavailable":
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=result.model_dump())
    return result
