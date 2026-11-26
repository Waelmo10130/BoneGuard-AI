"""Unified multi-model inference and explainability orchestrator for BoneGuard AI."""

from __future__ import annotations

import io
import os
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from PIL import Image, UnidentifiedImageError

from src.api.schemas import (
    GRADCAM_DISCLAIMER,
    MEDICAL_SAFETY_DISCLAIMER,
    ClassificationResponse,
    DetectionBox,
    DetectionResponse,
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
from src.data.preprocessing import SUPPORTED_IMAGE_EXTENSIONS, validate_image
from src.explainability.gradcam import generate_gradcam_artifacts
from src.utils.device import get_device
from src.utils.logging import get_logger

logger = get_logger("boneguard.api.pipeline")

SUPPORTED_MODALITIES = ("xray",)

FUTURE_MODALITY_STUBS: Dict[str, ModalitySupportInfo] = {
    "xray": ModalitySupportInfo(
        modality="xray",
        status="supported",
        validated=True,
        supported_tasks=["classification", "detection", "segmentation", "gradcam"],
        notes="Primary supported modality trained and evaluated on BTXRD bone tumor radiographs.",
    ),
    "mri": ModalitySupportInfo(
        modality="mri",
        status="not_implemented",
        validated=False,
        supported_tasks=[],
        notes=(
            "Modular future extension stub (not_implemented / unvalidated). "
            "X-ray models are never executed on MRI inputs."
        ),
    ),
    "ct": ModalitySupportInfo(
        modality="ct",
        status="not_implemented",
        validated=False,
        supported_tasks=[],
        notes=(
            "Modular future extension stub (not_implemented / unvalidated). "
            "X-ray models are never executed on CT inputs."
        ),
    ),
}


def _deduplicate_warnings(items: List[str]) -> List[str]:
    """Preserve order while removing empty or duplicate warning messages."""
    seen = set()
    result: List[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def _infer_image_suffix(image_bytes: bytes, filename: Optional[str]) -> str:
    """Resolve a supported file suffix from filename or image header bytes."""
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in SUPPORTED_IMAGE_EXTENSIONS:
            return ext
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            fmt_map = {
                "JPEG": ".jpeg",
                "JPG": ".jpg",
                "PNG": ".png",
                "BMP": ".bmp",
                "TIFF": ".tiff",
            }
            if fmt in fmt_map:
                return fmt_map[fmt]
    except Exception:
        pass
    return ".png"


class BoneGuardPipeline:
    """Orchestrates validation, classification, detection, segmentation, and Grad-CAM."""

    SERVICE_VERSION = "0.1.0"

    def __init__(
        self,
        models_dir: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        cls_weights: Optional[Union[str, Path]] = None,
        det_weights: Optional[Union[str, Path]] = None,
        seg_weights: Optional[Union[str, Path]] = None,
        cls_config: Optional[Union[str, Path]] = None,
        cls_mapping: Optional[Union[str, Path]] = None,
        det_config: Optional[Union[str, Path]] = None,
        seg_config: Optional[Union[str, Path]] = None,
        classifier: Optional[Any] = None,
        detector: Optional[Any] = None,
        segmenter: Optional[Any] = None,
    ) -> None:
        self.models_dir = Path(models_dir or os.getenv("BONEGUARD_MODELS_DIR", "models"))
        self.output_dir = Path(output_dir or os.getenv("BONEGUARD_OUTPUTS_DIR", "outputs"))
        self.predictions_dir = self.output_dir / "predictions"
        self.predictions_dir.mkdir(parents=True, exist_ok=True)

        self.device_obj = get_device(device)
        self.device = str(self.device_obj)

        def _resolve_companion(
            explicit: Optional[Union[str, Path]],
            weights_path: Path,
            filename: str,
        ) -> Path:
            if explicit is not None:
                return Path(explicit)
            sibling = weights_path.parent / filename
            if sibling.is_file():
                return sibling
            return self.models_dir / filename

        self.cls_weights_path = Path(
            cls_weights or os.getenv("BONEGUARD_CLS_WEIGHTS") or (self.models_dir / "best_classifier.pth")
        )
        self.cls_config_path = _resolve_companion(cls_config, self.cls_weights_path, "classifier_config.json")
        self.cls_mapping_path = _resolve_companion(cls_mapping, self.cls_weights_path, "class_mapping.json")

        self.det_weights_path = Path(
            det_weights or os.getenv("BONEGUARD_DET_WEIGHTS") or (self.models_dir / "best_detector.pt")
        )
        self.det_config_path = _resolve_companion(det_config, self.det_weights_path, "detection_config.yaml")

        self.seg_weights_path = Path(
            seg_weights or os.getenv("BONEGUARD_SEG_WEIGHTS") or (self.models_dir / "best_segmenter.pth")
        )
        self.seg_config_path = _resolve_companion(seg_config, self.seg_weights_path, "segmentation_config.json")

        self.classifier: Optional[Any] = classifier
        self.detector: Optional[Any] = detector
        self.segmenter: Optional[Any] = segmenter
        self._load_errors: Dict[str, Optional[str]] = {
            "classification": None,
            "detection": None,
            "segmentation": None,
        }
        self._reload_lock = threading.Lock()
        self._cls_lock = threading.Lock()
        self._det_lock = threading.Lock()
        self._seg_lock = threading.Lock()
        self._gradcam_lock = threading.Lock()
        self._pdf_lock = threading.Lock()

        if classifier is None or detector is None or segmenter is None:
            self._load_missing_predictors(
                load_cls=(classifier is None),
                load_det=(detector is None),
                load_seg=(segmenter is None),
            )

    def _load_missing_predictors(
        self,
        load_cls: bool = True,
        load_det: bool = True,
        load_seg: bool = True,
    ) -> None:
        """Independently load each predictor; failures stay isolated and non-fatal."""
        if load_cls:
            try:
                from src.classification.predict import ClassificationPredictor

                self.classifier = ClassificationPredictor(
                    checkpoint_path=self.cls_weights_path,
                    config_path=self.cls_config_path,
                    class_mapping_path=self.cls_mapping_path,
                    device=self.device,
                )
                self._load_errors["classification"] = getattr(self.classifier, "unavailable_reason", None)
            except Exception as exc:
                self.classifier = None
                self._load_errors["classification"] = f"Classifier init failed: {type(exc).__name__}: {exc}"
                logger.warning(self._load_errors["classification"])

        if load_det:
            try:
                from src.detection.predict import DetectionPredictor

                self.detector = DetectionPredictor(
                    weights_path=self.det_weights_path,
                    config_path=self.det_config_path,
                    device=self.device,
                )
                self._load_errors["detection"] = getattr(self.detector, "unavailable_reason", None)
            except Exception as exc:
                self.detector = None
                self._load_errors["detection"] = f"Detector init failed: {type(exc).__name__}: {exc}"
                logger.warning(self._load_errors["detection"])

        if load_seg:
            try:
                from src.segmentation.predict import SegmentationPredictor

                self.segmenter = SegmentationPredictor(
                    checkpoint_path=self.seg_weights_path,
                    config_path=self.seg_config_path,
                    device=self.device,
                )
                self._load_errors["segmentation"] = getattr(self.segmenter, "unavailable_reason", None)
            except Exception as exc:
                self.segmenter = None
                self._load_errors["segmentation"] = f"Segmenter init failed: {type(exc).__name__}: {exc}"
                logger.warning(self._load_errors["segmentation"])

    def reload_models(self) -> None:
        """Reload all three model predictors from disk safely."""
        with self._reload_lock, self._cls_lock, self._det_lock, self._seg_lock, self._gradcam_lock:
            self._load_missing_predictors(load_cls=True, load_det=True, load_seg=True)

    def _is_predictor_available(self, predictor: Optional[Any]) -> bool:
        return bool(predictor is not None and getattr(predictor, "is_available", False))

    @staticmethod
    def is_supported_modality(modality: str) -> bool:
        """Return True only for validated imaging modalities ('xray')."""
        return modality.strip().lower() in SUPPORTED_MODALITIES

    @staticmethod
    def describe_modality_rejection(modality: str) -> str:
        """Return an explicit non-simulated rejection message for MRI/CT or unknown modalities."""
        norm = modality.strip().lower()
        stub = FUTURE_MODALITY_STUBS.get(norm)
        if stub is not None and not stub.validated:
            return (
                f"Modality '{norm}' is marked '{stub.status}' (unvalidated modular stub). "
                "BoneGuard AI refuses to run X-ray models on non-X-ray modalities or simulate outputs."
            )
        return (
            f"Unsupported modality '{norm}'. Only {list(SUPPORTED_MODALITIES)} is currently "
            "validated; 'mri' and 'ct' remain unimplemented modular extension stubs."
        )

    def validate_upload(
        self,
        image_bytes: bytes,
        filename: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> ImageValidationInfo:
        """Validate uploaded bytes via ``src.data.preprocessing.validate_image``."""
        if not image_bytes:
            return ImageValidationInfo(
                filename=filename,
                content_type=content_type,
                file_size_bytes=0,
                is_valid=False,
                error="Uploaded image buffer is empty.",
            )

        suffix = _infer_image_suffix(image_bytes, filename)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(image_bytes)
                tmp_path = Path(tmp.name)
            meta = validate_image(tmp_path, apply_exif=False)
            if not meta.is_valid:
                return ImageValidationInfo(
                    filename=filename,
                    content_type=content_type,
                    file_size_bytes=len(image_bytes),
                    is_valid=False,
                    error=meta.error or "Image failed integrity validation.",
                )

            # Confirm full pixel decode succeeds cleanly (catches truncated streams)
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.load()

            return ImageValidationInfo(
                filename=filename,
                content_type=content_type,
                width=meta.width,
                height=meta.height,
                mode=meta.mode,
                channels=meta.channels,
                file_size_bytes=len(image_bytes),
                exif_orientation=meta.exif_orientation,
                is_valid=True,
                error=None,
            )
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            return ImageValidationInfo(
                filename=filename,
                content_type=content_type,
                file_size_bytes=len(image_bytes),
                is_valid=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _new_request_dir(self, request_id: Optional[str] = None) -> Tuple[str, Path]:
        req_id = request_id or f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        run_dir = self.predictions_dir / req_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return req_id, run_dir

    def get_health(self) -> HealthResponse:
        """Return service status and individual model load flags."""
        models_loaded = {
            "classification": self._is_predictor_available(self.classifier),
            "detection": self._is_predictor_available(self.detector),
            "segmentation": self._is_predictor_available(self.segmenter),
        }
        overall = "ok" if any(models_loaded.values()) else "degraded"
        return HealthResponse(
            status=overall,
            service="BoneGuard AI",
            version=self.SERVICE_VERSION,
            device=self.device,
            models_loaded=models_loaded,
            supported_modalities=list(SUPPORTED_MODALITIES),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )

    def get_models_info(self) -> ModelsInfoResponse:
        """Return detailed availability, versions, paths, and modality stubs."""
        cls_loaded = self._is_predictor_available(self.classifier)
        det_loaded = self._is_predictor_available(self.detector)
        seg_loaded = self._is_predictor_available(self.segmenter)

        cls_version = getattr(self.classifier, "model_version", None) if cls_loaded else None
        det_version = getattr(self.detector, "model_version", None) if det_loaded else None
        seg_version = getattr(self.segmenter, "model_version", None) if seg_loaded else None

        models = {
            "classification": ModelComponentInfo(
                name="classification",
                loaded=cls_loaded,
                status="loaded" if cls_loaded else "unavailable",
                version=cls_version,
                weights_path=str(self.cls_weights_path),
                config_path=str(self.cls_config_path),
                modality="xray",
                notes=None if cls_loaded else self._load_errors.get("classification"),
            ),
            "detection": ModelComponentInfo(
                name="detection",
                loaded=det_loaded,
                status="loaded" if det_loaded else "unavailable",
                version=det_version,
                weights_path=str(self.det_weights_path),
                config_path=str(self.det_config_path),
                modality="xray",
                notes=None if det_loaded else self._load_errors.get("detection"),
            ),
            "segmentation": ModelComponentInfo(
                name="segmentation",
                loaded=seg_loaded,
                status="loaded" if seg_loaded else "unavailable",
                version=seg_version,
                weights_path=str(self.seg_weights_path),
                config_path=str(self.seg_config_path),
                modality="xray",
                notes=None if seg_loaded else self._load_errors.get("segmentation"),
            ),
            "mri_extension": ModelComponentInfo(
                name="mri_extension",
                loaded=False,
                status="not_implemented",
                version=None,
                weights_path=None,
                config_path=None,
                modality="mri",
                notes="Modular future extension stub (not_implemented / unvalidated).",
            ),
            "ct_extension": ModelComponentInfo(
                name="ct_extension",
                loaded=False,
                status="not_implemented",
                version=None,
                weights_path=None,
                config_path=None,
                modality="ct",
                notes="Modular future extension stub (not_implemented / unvalidated).",
            ),
        }

        warnings = [MEDICAL_SAFETY_DISCLAIMER]
        for key, info in models.items():
            if info.status == "unavailable" and info.notes:
                warnings.append(f"{key}: {info.notes}")

        return ModelsInfoResponse(
            service="BoneGuard AI",
            device=self.device,
            models=models,
            modalities=dict(FUTURE_MODALITY_STUBS),
            warnings=_deduplicate_warnings(warnings),
        )

    def predict_classification(
        self,
        image_bytes: bytes,
        modality: str = "xray",
        validation: Optional[ImageValidationInfo] = None,
        roi_box: Optional[List[float]] = None,
        roi_margin: float = 0.25,
        input_mode: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> ClassificationResponse:
        """Run classification on validated X-ray image bytes."""
        norm_mod = modality.strip().lower()
        resolved_mode = input_mode or ("user_roi" if roi_box is not None else "full_image")
        if not self.is_supported_modality(norm_mod):
            msg = self.describe_modality_rejection(norm_mod)
            return ClassificationResponse(
                status="unsupported_modality",
                modality=norm_mod,
                input_mode=resolved_mode,
                roi_box_used=roi_box,
                warnings=[msg],
            )

        if validation is not None and not validation.is_valid:
            return ClassificationResponse(
                status="error",
                modality=norm_mod,
                input_mode=resolved_mode,
                roi_box_used=roi_box,
                warnings=[validation.error or "Invalid image upload."],
            )

        if not self._is_predictor_available(self.classifier) or self.classifier is None:
            reason = self._load_errors.get("classification") or "Classification model is unavailable."
            return ClassificationResponse(
                status="unavailable",
                modality=norm_mod,
                input_mode=resolved_mode,
                roi_box_used=roi_box,
                model_version=None,
                warnings=[reason],
            )

        with self._cls_lock:
            try:
                raw = self.classifier.predict(
                    image_bytes,
                    metadata=metadata,
                    roi_box=roi_box,
                    roi_margin=roi_margin,
                    input_mode=resolved_mode,
                )
            except TypeError:
                try:
                    raw = self.classifier.predict(
                        image_bytes,
                        roi_box=roi_box,
                        roi_margin=roi_margin,
                        input_mode=resolved_mode,
                    )
                except TypeError:
                    # Backward compatibility with stub/legacy predictors in tests
                    raw = self.classifier.predict(image_bytes)
        warnings = list(raw.get("warnings") or [])
        raw_unc = raw.get("uncertainty")
        raw_ood = raw.get("ood")
        uncertainty = UncertaintyInfo(**raw_unc) if isinstance(raw_unc, dict) else None
        ood = OODCheckInfo(**raw_ood) if isinstance(raw_ood, dict) else None
        if uncertainty is not None and uncertainty.needs_review:
            warnings.append("High predictive uncertainty detected; specialist clinical review recommended.")
        if ood is not None and ood.is_ood_suspected:
            warnings.append("Input image shows out-of-distribution characteristics relative to standard X-ray radiographs.")
        warnings.append(MEDICAL_SAFETY_DISCLAIMER)
        return ClassificationResponse(
            status=str(raw.get("status", "ok")),
            modality=str(raw.get("modality", norm_mod)),
            input_mode=str(raw.get("input_mode", resolved_mode)),
            roi_box_used=raw.get("roi_box_used", roi_box),
            predicted_class=raw.get("predicted_class"),
            probabilities=dict(raw.get("probabilities") or {}),
            uncertainty=uncertainty,
            ood=ood,
            model_version=raw.get("model_version"),
            inference_time_ms=float(raw.get("inference_time_ms", 0.0)),
            warnings=_deduplicate_warnings(warnings),
        )

    def predict_detection(
        self,
        image_bytes: bytes,
        modality: str = "xray",
        conf_threshold: Optional[float] = None,
        save_artifacts: bool = True,
        run_dir: Optional[Path] = None,
        validation: Optional[ImageValidationInfo] = None,
    ) -> DetectionResponse:
        """Run tumor bounding-box detection on validated X-ray image bytes."""
        norm_mod = modality.strip().lower()
        if not self.is_supported_modality(norm_mod):
            msg = self.describe_modality_rejection(norm_mod)
            return DetectionResponse(
                status="unsupported_modality",
                modality=norm_mod,
                warnings=[msg],
            )

        if validation is not None and not validation.is_valid:
            return DetectionResponse(
                status="error",
                modality=norm_mod,
                warnings=[validation.error or "Invalid image upload."],
            )

        if not self._is_predictor_available(self.detector) or self.detector is None:
            reason = self._load_errors.get("detection") or "Detection model is unavailable."
            return DetectionResponse(
                status="unavailable",
                modality=norm_mod,
                model_version=None,
                warnings=[reason],
            )

        save_vis_path: Optional[Path] = None
        if save_artifacts:
            target_dir = run_dir or self._new_request_dir()[1]
            save_vis_path = target_dir / "detection_annotated.png"

        with self._det_lock:
            raw = self.detector.predict(
                image_bytes,
                conf_threshold=conf_threshold,
                save_vis_path=save_vis_path,
            )
        boxes: List[DetectionBox] = []
        for det in raw.get("detections") or []:
            coords = det.get("bbox_xyxy") or det.get("xyxy")
            if not coords or len(coords) != 4:
                continue
            boxes.append(
                DetectionBox(
                    xyxy=[float(v) for v in coords],
                    confidence=float(det["confidence"]),
                    label=str(det["label"]),
                    class_id=int(det["class_id"]) if det.get("class_id") is not None else None,
                )
            )

        warnings = list(raw.get("warnings") or [])
        warnings.append(MEDICAL_SAFETY_DISCLAIMER)
        return DetectionResponse(
            status=str(raw.get("status", "ok")),
            modality=str(raw.get("modality", norm_mod)),
            detections=boxes,
            num_detections=int(raw.get("num_detections", len(boxes))),
            model_version=raw.get("model_version"),
            inference_time_ms=float(raw.get("inference_time_ms", 0.0)),
            annotated_image_path=raw.get("annotated_image_path"),
            warnings=_deduplicate_warnings(warnings),
        )

    def predict_segmentation(
        self,
        image_bytes: bytes,
        modality: str = "xray",
        threshold: Optional[float] = None,
        save_artifacts: bool = True,
        run_dir: Optional[Path] = None,
        validation: Optional[ImageValidationInfo] = None,
    ) -> SegmentationResponse:
        """Run tumor segmentation on validated X-ray image bytes."""
        norm_mod = modality.strip().lower()
        if not self.is_supported_modality(norm_mod):
            msg = self.describe_modality_rejection(norm_mod)
            return SegmentationResponse(
                status="unsupported_modality",
                modality=norm_mod,
                warnings=[msg],
            )

        if validation is not None and not validation.is_valid:
            return SegmentationResponse(
                status="error",
                modality=norm_mod,
                warnings=[validation.error or "Invalid image upload."],
            )

        if not self._is_predictor_available(self.segmenter) or self.segmenter is None:
            reason = self._load_errors.get("segmentation") or "Segmentation model is unavailable."
            return SegmentationResponse(
                status="unavailable",
                modality=norm_mod,
                model_version=None,
                warnings=[reason],
            )

        target_dir = run_dir or (self._new_request_dir()[1] if save_artifacts else None)
        with self._seg_lock:
            raw = self.segmenter.predict(
                image_bytes,
                threshold=threshold,
                save_dir=target_dir,
                output_stem="segmentation",
                save_outputs=save_artifacts,
                return_arrays=False,
            )
        warnings = list(raw.get("warnings") or [])
        warnings.append(MEDICAL_SAFETY_DISCLAIMER)
        return SegmentationResponse(
            status=str(raw.get("status", "ok")),
            modality=str(raw.get("modality", norm_mod)),
            mask_path=raw.get("mask_path"),
            overlay_path=raw.get("overlay_path"),
            tumor_area_pixels=int(raw.get("tumor_area_pixels", 0)),
            tumor_area_ratio=float(raw.get("tumor_area_ratio", 0.0)),
            model_version=raw.get("model_version"),
            inference_time_ms=float(raw.get("inference_time_ms", 0.0)),
            warnings=_deduplicate_warnings(warnings),
        )

    def _run_gradcam(
        self,
        image_bytes: bytes,
        run_dir: Path,
        save_artifacts: bool,
        alpha: float,
        roi_box: Optional[List[float]] = None,
        roi_margin: float = 0.25,
    ) -> GradCAMArtifactInfo:
        """Generate Grad-CAM original, heatmap, and overlay artifacts when classifier is loaded."""
        if not self._is_predictor_available(self.classifier) or self.classifier is None:
            return GradCAMArtifactInfo(
                status="unavailable",
                disclaimer=GRADCAM_DISCLAIMER,
                error=self._load_errors.get("classification") or "Classifier unavailable for Grad-CAM.",
            )

        if getattr(self.classifier, "model", None) is None:
            return GradCAMArtifactInfo(
                status="unavailable",
                disclaimer=GRADCAM_DISCLAIMER,
                error="Classifier predictor does not expose an underlying PyTorch model for Grad-CAM.",
            )

        t0 = time.perf_counter()
        try:
            with self._cls_lock, self._gradcam_lock:
                try:
                    tensor, orig_rgb, transform_meta = self.classifier.preprocess(
                        image_bytes,
                        roi_box=roi_box,
                        roi_margin=roi_margin,
                    )
                except TypeError:
                    tensor, orig_rgb, transform_meta = self.classifier.preprocess(image_bytes)
                cam_result = generate_gradcam_artifacts(
                    model=self.classifier.model,
                    input_tensor=tensor,
                    original_image=orig_rgb,
                    transform_meta=transform_meta,
                    class_names=getattr(self.classifier, "class_names", None),
                    architecture=getattr(self.classifier, "backbone", None),
                    target_layer=getattr(self.classifier, "target_layer", None),
                    alpha=alpha,
                    output_dir=run_dir,
                    prefix="gradcam",
                    save_outputs=save_artifacts,
                    device=getattr(self.classifier, "device", self.device_obj),
                )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return GradCAMArtifactInfo(
                status="ok",
                target_class=cam_result.target_class_name or cam_result.predicted_class_name,
                target_layer=cam_result.target_layer_name,
                original_path=cam_result.original_path,
                heatmap_path=cam_result.heatmap_path,
                overlay_path=cam_result.overlay_path,
                inference_time_ms=elapsed_ms,
                disclaimer=cam_result.disclaimer or GRADCAM_DISCLAIMER,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.exception("Grad-CAM generation failed: %s", exc)
            return GradCAMArtifactInfo(
                status="error",
                inference_time_ms=elapsed_ms,
                disclaimer=GRADCAM_DISCLAIMER,
                error=f"{type(exc).__name__}: {exc}",
            )

    def run_full_analysis(
        self,
        image_bytes: bytes,
        filename: Optional[str] = None,
        content_type: Optional[str] = None,
        modality: str = "xray",
        save_artifacts: bool = True,
        gradcam_alpha: float = 0.4,
        export_pdf: bool = False,
        validation: Optional[ImageValidationInfo] = None,
        roi_box: Optional[List[float]] = None,
        roi_margin: float = 0.25,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> FullAnalysisResponse:
        """Execute full X-ray validation, classification, detection, segmentation, and Grad-CAM."""
        t_total = time.perf_counter()
        norm_mod = modality.strip().lower()
        req_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

        val_info = validation or self.validate_upload(
            image_bytes=image_bytes,
            filename=filename,
            content_type=content_type,
        )

        if not self.is_supported_modality(norm_mod):
            msg = self.describe_modality_rejection(norm_mod)
            return FullAnalysisResponse(
                request_id=req_id,
                status="unsupported_modality",
                modality=norm_mod,
                validation=val_info,
                warnings=[msg, MEDICAL_SAFETY_DISCLAIMER],
            )

        if not val_info.is_valid:
            return FullAnalysisResponse(
                request_id=req_id,
                status="error",
                modality=norm_mod,
                validation=val_info,
                warnings=[val_info.error or "Invalid image file."],
            )

        run_dir = self.predictions_dir / req_id
        if save_artifacts:
            run_dir.mkdir(parents=True, exist_ok=True)

        cls_resp = self.predict_classification(
            image_bytes=image_bytes,
            modality=norm_mod,
            validation=val_info,
            roi_box=roi_box,
            roi_margin=roi_margin,
            metadata=metadata,
        )
        det_resp = self.predict_detection(
            image_bytes=image_bytes,
            modality=norm_mod,
            save_artifacts=save_artifacts,
            run_dir=run_dir,
            validation=val_info,
        )
        seg_resp = self.predict_segmentation(
            image_bytes=image_bytes,
            modality=norm_mod,
            save_artifacts=save_artifacts,
            run_dir=run_dir,
            validation=val_info,
        )
        gradcam_info = self._run_gradcam(
            image_bytes=image_bytes,
            run_dir=run_dir,
            save_artifacts=save_artifacts,
            alpha=gradcam_alpha,
            roi_box=roi_box,
            roi_margin=roi_margin,
        )

        component_statuses = [cls_resp.status, det_resp.status, seg_resp.status]
        ok_count = sum(1 for st in component_statuses if st == "ok")
        if ok_count == len(component_statuses):
            overall_status = "ok"
        elif ok_count > 0:
            overall_status = "partial"
        else:
            overall_status = "unavailable"

        model_versions = {
            "classification": cls_resp.model_version,
            "detection": det_resp.model_version,
            "segmentation": seg_resp.model_version,
        }
        execution_times_ms = {
            "classification": cls_resp.inference_time_ms,
            "detection": det_resp.inference_time_ms,
            "segmentation": seg_resp.inference_time_ms,
            "gradcam": gradcam_info.inference_time_ms,
        }
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

        warnings: List[str] = [MEDICAL_SAFETY_DISCLAIMER]
        warnings.extend(cls_resp.warnings)
        warnings.extend(det_resp.warnings)
        warnings.extend(seg_resp.warnings)
        if gradcam_info.status == "ok":
            warnings.append(gradcam_info.disclaimer)
        elif gradcam_info.error:
            warnings.append(f"Grad-CAM ({gradcam_info.status}): {gradcam_info.error}")

        response = FullAnalysisResponse(
            request_id=req_id,
            status=overall_status,
            modality=norm_mod,
            validation=val_info,
            classification=cls_resp,
            detection=det_resp,
            segmentation=seg_resp,
            gradcam=gradcam_info,
            pdf_report_path=None,
            model_versions=model_versions,
            execution_times_ms=execution_times_ms,
            total_inference_time_ms=total_ms,
            warnings=_deduplicate_warnings(warnings),
        )

        if export_pdf and overall_status != "unavailable":
            try:
                from src.evaluation.report import save_pdf_report

                run_dir.mkdir(parents=True, exist_ok=True)
                pdf_dest = run_dir / "full_analysis_report.pdf"
                pdf_payload = response.model_dump()
                pdf_payload["image_validation"] = pdf_payload.get("validation")
                with self._pdf_lock:
                    pdf_path_str = save_pdf_report(
                        pdf_payload,
                        pdf_dest,
                        report_type="full_analysis",
                    )
                response.pdf_report_path = pdf_path_str
            except Exception as exc:
                logger.exception("Failed to export full-analysis PDF report: %s", exc)
                response.warnings = _deduplicate_warnings(
                    [*response.warnings, f"PDF export failed: {type(exc).__name__}: {exc}"]
                )

        return response
