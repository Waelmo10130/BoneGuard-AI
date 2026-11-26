"""Reusable inference predictor, uncertainty/OOD checks, and CLI for classification."""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image

from src.classification.model import load_classifier_from_checkpoint
from src.classification.roi import (
    REAL_MODE_AUTO_DETECTOR_ROI,
    REAL_MODE_FULL_IMAGE,
    REAL_MODE_USER_ROI,
    crop_box_with_margin,
)
from src.data.annotations import CLASS_3_NAMES
from src.data.preprocessing import (
    DEFAULT_IMAGE_SIZE,
    ResizeTransformMeta,
    load_image_rgb,
    preprocess_image,
)
from src.utils.device import get_device

logger = logging.getLogger("boneguard.classification.predict")


def compute_uncertainty_metrics(probs: Sequence[float]) -> Dict[str, Any]:
    """Compute predictive entropy, normalized entropy, top-2 margin, and review flag."""
    arr = np.asarray(list(probs), dtype=np.float64)
    if arr.size == 0:
        return {
            "predictive_entropy": 0.0,
            "normalized_entropy": 0.0,
            "top2_margin": 0.0,
            "max_probability": 0.0,
            "needs_review": True,
        }
    arr = np.clip(arr, 1e-12, 1.0)
    arr = arr / arr.sum()
    entropy = float(-np.sum(arr * np.log(arr)))
    max_ent = math.log(len(arr)) if len(arr) > 1 else 1.0
    norm_ent = float(np.clip(entropy / max(1e-12, max_ent), 0.0, 1.0))

    sorted_p = np.sort(arr)[::-1]
    p1 = float(sorted_p[0])
    p2 = float(sorted_p[1]) if len(sorted_p) > 1 else 0.0
    margin = float(max(0.0, p1 - p2))

    needs_review = bool(norm_ent >= 0.70 or margin <= 0.15 or p1 < 0.50)
    return {
        "predictive_entropy": round(entropy, 6),
        "normalized_entropy": round(norm_ent, 6),
        "top2_margin": round(margin, 6),
        "max_probability": round(p1, 6),
        "needs_review": needs_review,
    }


def compute_ood_signals(rgb: np.ndarray) -> Dict[str, Any]:
    """Lightweight visual out-of-distribution check for radiograph plausibility.

    True radiographs are grayscale or near-grayscale with structured bone/tissue
    contrast. Strong RGB chroma/saturation (color photos) or near-zero variance
    (blank/solid uploads) trigger ``is_ood_suspected=True``.
    """
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr_f = arr.astype(np.float32)

    if arr_f.size == 0:
        return {
            "ood_score": 1.0,
            "is_ood_suspected": True,
            "mean_channel_diff": 0.0,
            "hsv_saturation_mean": 0.0,
            "intensity_std": 0.0,
            "reasons": ["Empty image array."],
        }

    # Resize down for fast OOD statistics on large radiographs
    h, w = arr_f.shape[:2]
    if max(h, w) > 256:
        scale = 256.0 / float(max(h, w))
        small = cv2.resize(
            arr.astype(np.uint8),
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = arr.astype(np.uint8)

    small_f = small.astype(np.float32) / 255.0
    ch_diff = (
        np.abs(small_f[:, :, 0] - small_f[:, :, 1])
        + np.abs(small_f[:, :, 1] - small_f[:, :, 2])
        + np.abs(small_f[:, :, 0] - small_f[:, :, 2])
    ) / 3.0
    mean_ch_diff = float(np.mean(ch_diff))

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hsv_sat_mean = float(np.mean(hsv[:, :, 1]) / 255.0)

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    intensity_std = float(np.std(gray))
    mean_intensity = float(np.mean(gray))

    reasons: List[str] = []
    if hsv_sat_mean > 0.18 or mean_ch_diff > 0.08:
        reasons.append(
            f"High RGB color saturation detected (sat={hsv_sat_mean:.3f}, ch_diff={mean_ch_diff:.3f}); "
            "expected grayscale/near-grayscale X-ray."
        )
    if intensity_std < 0.03:
        reasons.append(
            f"Near-uniform image intensity (std={intensity_std:.4f}); lacks radiograph structural contrast."
        )
    if mean_intensity > 0.97 or mean_intensity < 0.02:
        reasons.append(
            f"Extreme exposure (mean_intensity={mean_intensity:.3f}); image may be blank or clipped."
        )

    color_score = min(1.0, max(hsv_sat_mean / 0.25, mean_ch_diff / 0.12))
    contrast_penalty = max(0.0, (0.04 - intensity_std) / 0.04) if intensity_std < 0.04 else 0.0
    ood_score = float(np.clip(max(color_score, contrast_penalty), 0.0, 1.0))

    return {
        "ood_score": round(ood_score, 6),
        "is_ood_suspected": bool(len(reasons) > 0),
        "mean_channel_diff": round(mean_ch_diff, 6),
        "hsv_saturation_mean": round(hsv_sat_mean, 6),
        "intensity_std": round(intensity_std, 6),
        "reasons": reasons,
    }


class ClassificationPredictor:
    """Thread-safe inference wrapper for BTXRD bone tumor classification.

    Loads ``best_classifier.pth``, ``classifier_config.json``, and
    ``class_mapping.json``. Uses ``src.data.preprocessing.preprocess_image``
    so inference preprocessing is identical to training/evaluation. If weights
    are missing or fail to load, ``is_available`` is ``False`` and ``predict``
    returns an explicit ``"unavailable"`` response without fabricating scores.
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = "models/best_classifier.pth",
        config_path: Union[str, Path] = "models/classifier_config.json",
        class_mapping_path: Union[str, Path] = "models/class_mapping.json",
        device: Optional[str] = None,
        tta: Optional[bool] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path)
        self.class_mapping_path = Path(class_mapping_path)
        self.device = get_device(device)
        self._tta_override: Optional[bool] = tta
        self.tta: bool = bool(tta) if tta is not None else True

        self.model: Optional[torch.nn.Module] = None
        self.config: Dict[str, Any] = {}
        self.class_names: List[str] = list(CLASS_3_NAMES)
        self.backbone: Optional[str] = None
        self.image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE
        self.keep_aspect_ratio: bool = False
        self.use_metadata_fusion: bool = False
        self._metadata_encoder: Any = None
        self.calibrated_thresholds: Optional[Dict[str, Any]] = None
        self.temperature: float = 1.0
        self.model_version: str = "unavailable"
        self._available: bool = False
        self._unavailable_reason: Optional[str] = None

        self._load()

    def _load(self) -> None:
        """Load saved config, class mapping, and checkpoint if present."""
        if self.config_path.is_file():
            try:
                with open(self.config_path, "r", encoding="utf-8") as fh:
                    self.config = json.load(fh)
            except Exception as exc:
                logger.warning("Failed to read %s: %s", self.config_path, exc)

        if self.class_mapping_path.is_file():
            try:
                with open(self.class_mapping_path, "r", encoding="utf-8") as fh:
                    mapping_payload = json.load(fh)
                if isinstance(mapping_payload, dict) and "idx_to_class" in mapping_payload:
                    idx_map = mapping_payload["idx_to_class"]
                    self.class_names = [
                        str(idx_map[str(i)]) for i in sorted(int(k) for k in idx_map.keys())
                    ]
                elif isinstance(mapping_payload, dict) and "class_names" in mapping_payload:
                    self.class_names = [str(c) for c in mapping_payload["class_names"]]
                elif isinstance(mapping_payload, dict):
                    if all(str(k).isdigit() for k in mapping_payload.keys()):
                        self.class_names = [
                            str(mapping_payload[str(i)])
                            for i in sorted(int(k) for k in mapping_payload.keys())
                        ]
                    else:
                        self.class_names = [
                            k for k, _ in sorted(mapping_payload.items(), key=lambda kv: int(kv[1]))
                        ]
            except Exception as exc:
                logger.warning("Failed to read %s: %s", self.class_mapping_path, exc)

        if not self.checkpoint_path.is_file():
            self._available = False
            self._unavailable_reason = (
                f"Classification checkpoint not found at '{self.checkpoint_path}'. "
                "Train the classifier first via `python -m src.classification.train`."
            )
            logger.warning(self._unavailable_reason)
            return

        try:
            model, payload = load_classifier_from_checkpoint(
                self.checkpoint_path, device=self.device, strict=True
            )
            ckpt_cfg = payload.get("config", {}) if isinstance(payload, dict) else {}
            merged_cfg = {**ckpt_cfg, **self.config}
            self.config = merged_cfg

            if "class_names" in payload and isinstance(payload["class_names"], list):
                self.class_names = [str(c) for c in payload["class_names"]]
            elif "class_names" in merged_cfg and isinstance(merged_cfg["class_names"], list):
                self.class_names = [str(c) for c in merged_cfg["class_names"]]

            raw_size = merged_cfg.get("image_size", list(DEFAULT_IMAGE_SIZE))
            if isinstance(raw_size, (list, tuple)) and len(raw_size) == 2:
                self.image_size = (int(raw_size[0]), int(raw_size[1]))
            else:
                size_int = int(raw_size)
                self.image_size = (size_int, size_int)

            self.keep_aspect_ratio = bool(merged_cfg.get("keep_aspect_ratio", False))
            self.tta = (
                bool(self._tta_override)
                if self._tta_override is not None
                else bool(merged_cfg.get("tta", True))
            )
            self.use_metadata_fusion = bool(merged_cfg.get("use_metadata_fusion", False))
            if self.use_metadata_fusion:
                from src.classification.fusion import MetadataEncoder

                enc_cfg = merged_cfg.get("metadata_encoder") or {}
                self._metadata_encoder = MetadataEncoder.from_dict(enc_cfg)

            self.temperature = float(max(0.05, float(merged_cfg.get("temperature", 1.0))))
            self.calibrated_thresholds = merged_cfg.get("calibrated_thresholds")
            self.backbone = str(merged_cfg.get("backbone", getattr(model, "backbone_name", "unknown")))
            self.model_version = str(
                merged_cfg.get("model_version", f"{self.backbone}-v1.0.0")
            )
            self.model = model
            self.model.eval()
            self._available = True
            self._unavailable_reason = None
        except Exception as exc:
            self.model = None
            self._available = False
            self._unavailable_reason = (
                f"Failed to load classification checkpoint '{self.checkpoint_path}': "
                f"{type(exc).__name__}: {exc}"
            )
            logger.exception(self._unavailable_reason)

    @property
    def is_available(self) -> bool:
        """Return True if trained classification weights are loaded and ready."""
        return self._available and self.model is not None

    @property
    def available(self) -> bool:
        """Alias for ``is_available``."""
        return self.is_available

    @property
    def unavailable_reason(self) -> Optional[str]:
        """Human-readable explanation when model weights are unavailable."""
        return self._unavailable_reason

    @property
    def target_layer(self) -> Optional[torch.nn.Module]:
        """Return the Grad-CAM target layer for the loaded model, or None if unavailable."""
        if not self.is_available or self.model is None:
            return None
        if hasattr(self.model, "get_gradcam_target_layer"):
            return self.model.get_gradcam_target_layer()
        return None

    def get_model_info(self) -> Dict[str, Any]:
        """Return structured metadata for health/models-info endpoints."""
        return {
            "available": self.is_available,
            "status": "loaded" if self.is_available else "unavailable",
            "backbone": self.backbone,
            "model_version": self.model_version,
            "checkpoint_path": str(self.checkpoint_path),
            "config_path": str(self.config_path),
            "class_mapping_path": str(self.class_mapping_path),
            "class_names": list(self.class_names),
            "image_size": list(self.image_size),
            "keep_aspect_ratio": self.keep_aspect_ratio,
            "tta": self.tta,
            "use_metadata_fusion": self.use_metadata_fusion,
            "device": str(self.device),
            "reason": self._unavailable_reason,
        }

    def preprocess(
        self,
        source: Union[str, Path, bytes, Image.Image, np.ndarray],
        apply_exif: bool = False,
        roi_box: Optional[Sequence[float]] = None,
        roi_margin: float = 0.25,
    ) -> Tuple[torch.Tensor, np.ndarray, ResizeTransformMeta]:
        """Load RGB image (optionally cropped to user ROI) and produce model tensor + ResizeTransformMeta."""
        rgb, _, _ = load_image_rgb(source, apply_exif=apply_exif)
        if roi_box is not None:
            rgb, _ = crop_box_with_margin(
                rgb,
                roi_box,
                margin=roi_margin,
                input_mode=REAL_MODE_USER_ROI,
            )
        tensor, meta = preprocess_image(
            rgb,
            image_size=self.image_size,
            keep_aspect_ratio=self.keep_aspect_ratio,
            apply_exif=False,
        )
        return tensor, rgb, meta

    def _forward_probs(
        self,
        batch: torch.Tensor,
        meta_tensor: Optional[torch.Tensor],
        use_tta: bool,
    ) -> torch.Tensor:
        assert self.model is not None
        temp = float(max(0.05, self.temperature))
        if self.use_metadata_fusion and meta_tensor is not None:
            logits = self.model(batch, metadata=meta_tensor) / temp
            probs = torch.softmax(logits, dim=1)
            if use_tta:
                flipped = torch.flip(batch, dims=[-1])
                probs_flip = torch.softmax(self.model(flipped, metadata=meta_tensor) / temp, dim=1)
                probs = 0.5 * (probs + probs_flip)
            return probs
        logits = self.model(batch) / temp
        probs = torch.softmax(logits, dim=1)
        if use_tta:
            flipped = torch.flip(batch, dims=[-1])
            probs_flip = torch.softmax(self.model(flipped) / temp, dim=1)
            probs = 0.5 * (probs + probs_flip)
        return probs

    def predict(
        self,
        source: Union[str, Path, bytes, Image.Image, np.ndarray],
        apply_exif: bool = False,
        tta: Optional[bool] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        roi_box: Optional[Sequence[float]] = None,
        roi_margin: float = 0.25,
        input_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run radiograph classification with uncertainty, OOD checks, and explicit input_mode."""
        resolved_mode = input_mode or (REAL_MODE_USER_ROI if roi_box is not None else REAL_MODE_FULL_IMAGE)
        if not self.is_available or self.model is None:
            return {
                "status": "unavailable",
                "modality": "xray",
                "input_mode": resolved_mode,
                "roi_box_used": list(roi_box) if roi_box is not None else None,
                "predicted_class": None,
                "probabilities": {},
                "uncertainty": None,
                "ood": None,
                "model_version": self.model_version,
                "inference_time_ms": 0.0,
                "warnings": [
                    self._unavailable_reason
                    or "Classification model is unavailable."
                ],
            }

        t0 = time.perf_counter()
        warnings: List[str] = [
            "Research decision-support output only; not a substitute for clinical radiological diagnosis."
        ]

        try:
            tensor, rgb, meta = self.preprocess(
                source,
                apply_exif=apply_exif,
                roi_box=roi_box,
                roi_margin=roi_margin,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "status": "error",
                "modality": "xray",
                "input_mode": resolved_mode,
                "roi_box_used": list(roi_box) if roi_box is not None else None,
                "predicted_class": None,
                "probabilities": {},
                "uncertainty": None,
                "ood": None,
                "model_version": self.model_version,
                "inference_time_ms": round(elapsed_ms, 3),
                "warnings": [f"Failed to preprocess input image: {type(exc).__name__}: {exc}"],
            }

        ood_info = compute_ood_signals(rgb)
        if ood_info["is_ood_suspected"]:
            warnings.append(
                f"Suspected out-of-distribution input (ood_score={ood_info['ood_score']:.2f}): "
                + "; ".join(ood_info["reasons"])
            )

        meta_tensor: Optional[torch.Tensor] = None
        if self.use_metadata_fusion and self._metadata_encoder is not None:
            meta_tensor = self._metadata_encoder.encode_batch([metadata]).to(self.device)

        use_tta = self.tta if tta is None else bool(tta)
        batch = tensor.unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs_tensor = self._forward_probs(batch, meta_tensor=meta_tensor, use_tta=use_tta)[0].detach().cpu()

        probs_list = [float(p) for p in probs_tensor.tolist()]
        pred_idx = int(torch.argmax(probs_tensor).item())

        # Optional calibrated malignant threshold override if explicitly saved in config
        if (
            isinstance(self.calibrated_thresholds, dict)
            and "malignant_threshold" in self.calibrated_thresholds
            and "Malignant" in self.class_names
        ):
            mal_idx = self.class_names.index("Malignant")
            mal_thresh = float(self.calibrated_thresholds["malignant_threshold"])
            if probs_list[mal_idx] >= mal_thresh:
                pred_idx = mal_idx

        predicted_class = (
            self.class_names[pred_idx]
            if pred_idx < len(self.class_names)
            else f"class_{pred_idx}"
        )
        prob_dict = {
            (self.class_names[i] if i < len(self.class_names) else f"class_{i}"): round(p, 6)
            for i, p in enumerate(probs_list)
        }
        uncertainty = compute_uncertainty_metrics(probs_list)

        if "Malignant" in prob_dict and prob_dict["Malignant"] >= 0.25 and predicted_class != "Malignant":
            warnings.append(
                f"Elevated malignant probability ({prob_dict['Malignant']:.1%}); recommend careful clinical review."
            )
        if uncertainty["needs_review"]:
            warnings.append(
                f"High prediction uncertainty (normalized_entropy={uncertainty['normalized_entropy']:.2f}, "
                f"top2_margin={uncertainty['top2_margin']:.2f}); recommend clinical review."
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "ok",
            "modality": "xray",
            "input_mode": resolved_mode,
            "roi_box_used": [float(v) for v in roi_box[:4]] if roi_box is not None else None,
            "temperature": round(self.temperature, 6),
            "predicted_class": predicted_class,
            "probabilities": prob_dict,
            "uncertainty": uncertainty,
            "ood": ood_info,
            "model_version": self.model_version,
            "inference_time_ms": round(elapsed_ms, 3),
            "warnings": warnings,
            "image_dimensions": {
                "original_width": meta.original_width,
                "original_height": meta.original_height,
                "model_width": meta.target_width,
                "model_height": meta.target_height,
            },
        }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BoneGuard AI Radiograph Classification Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input X-ray image.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/best_classifier.pth",
        help="Path to classifier checkpoint.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="models/classifier_config.json",
        help="Path to classifier_config.json.",
    )
    parser.add_argument(
        "--class-mapping",
        type=str,
        default="models/class_mapping.json",
        help="Path to class_mapping.json.",
    )
    parser.add_argument("--device", type=str, default=None, help="Device override (auto|cpu|cuda).")
    tta_group = parser.add_mutually_exclusive_group()
    tta_group.add_argument("--tta", action="store_true", default=None, help="Enable horizontal-flip TTA.")
    tta_group.add_argument("--no-tta", action="store_true", help="Disable horizontal-flip TTA.")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    tta_override: Optional[bool] = False if args.no_tta else (True if args.tta else None)
    predictor = ClassificationPredictor(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        class_mapping_path=args.class_mapping,
        device=args.device,
        tta=tta_override,
    )
    result = predictor.predict(args.image)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
