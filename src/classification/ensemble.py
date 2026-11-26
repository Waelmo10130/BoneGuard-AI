"""Validation-justified multi-checkpoint probability ensemble for BoneGuard AI."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from src.classification.predict import ClassificationPredictor, compute_ood_signals, compute_uncertainty_metrics


def ensemble_predict(
    source: Union[str, Path, bytes, Image.Image, np.ndarray],
    model_specs: Sequence[MappingOrDict],
    weights: Optional[Sequence[float]] = None,
    device: Optional[str] = None,
    tta: Optional[bool] = None,
    apply_exif: bool = False,
) -> Dict[str, Any]:
    """Combine calibrated probabilities across multiple trained classification checkpoints.

    Args:
        source: Image path, bytes, PIL Image, or RGB numpy array.
        model_specs: Sequence of checkpoint paths or dicts with ``checkpoint_path``,
            optional ``config_path``, ``class_mapping_path``, and ``weight``.
        weights: Optional explicit non-negative weights (overrides spec weights;
            defaults to uniform averaging across available models).
        device: Device override (``"auto"``, ``"cpu"``, ``"cuda"``).
        tta: Optional override for horizontal-flip TTA across member predictors.
        apply_exif: Whether to transpose EXIF orientation on image load.
    """
    t0 = time.perf_counter()
    if not model_specs:
        return {
            "status": "unavailable",
            "modality": "xray",
            "predicted_class": None,
            "probabilities": {},
            "ensemble_members": [],
            "inference_time_ms": 0.0,
            "warnings": ["No ensemble model specifications provided."],
        }

    loaded_predictors: List[Tuple[ClassificationPredictor, float]] = []
    warnings: List[str] = []

    for idx, spec in enumerate(model_specs):
        if isinstance(spec, (str, Path)):
            ckpt_path = Path(spec)
            cfg_path = ckpt_path.parent / "classifier_config.json"
            map_path = ckpt_path.parent / "class_mapping.json"
            spec_weight = 1.0
        else:
            ckpt_path = Path(spec["checkpoint_path"])
            cfg_path = Path(spec.get("config_path") or (ckpt_path.parent / "classifier_config.json"))
            map_path = Path(spec.get("class_mapping_path") or (ckpt_path.parent / "class_mapping.json"))
            spec_weight = float(spec.get("weight", 1.0))

        w = float(weights[idx]) if (weights is not None and idx < len(weights)) else spec_weight
        if w <= 0:
            continue

        predictor = ClassificationPredictor(
            checkpoint_path=ckpt_path,
            config_path=cfg_path,
            class_mapping_path=map_path,
            device=device,
            tta=tta,
        )
        if not predictor.is_available:
            warnings.append(f"Skipped unavailable member '{ckpt_path}': {predictor.unavailable_reason}")
            continue
        loaded_predictors.append((predictor, w))

    if not loaded_predictors:
        return {
            "status": "unavailable",
            "modality": "xray",
            "predicted_class": None,
            "probabilities": {},
            "ensemble_members": [],
            "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "warnings": warnings or ["All ensemble member checkpoints are unavailable."],
        }

    class_names = list(loaded_predictors[0][0].class_names)
    total_w = sum(w for _, w in loaded_predictors)
    norm_weights = [w / total_w for _, w in loaded_predictors]

    avg_probs = np.zeros(len(class_names), dtype=np.float64)
    members_summary: List[Dict[str, Any]] = []
    ood_info: Optional[Dict[str, Any]] = None

    for (predictor, _), weight in zip(loaded_predictors, norm_weights):
        res = predictor.predict(source, apply_exif=apply_exif, tta=tta)
        if res.get("status") != "ok":
            return {
                "status": res.get("status", "error"),
                "modality": "xray",
                "predicted_class": None,
                "probabilities": {},
                "ensemble_members": members_summary,
                "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "warnings": warnings + list(res.get("warnings", [])),
            }
        if ood_info is None and "ood" in res:
            ood_info = res["ood"]
        member_probs = np.array([float(res["probabilities"].get(c, 0.0)) for c in class_names], dtype=np.float64)
        avg_probs += weight * member_probs
        members_summary.append(
            {
                "backbone": predictor.backbone,
                "model_version": predictor.model_version,
                "weight": round(weight, 6),
                "predicted_class": res["predicted_class"],
                "probabilities": res["probabilities"],
                "inference_time_ms": res["inference_time_ms"],
            }
        )

    # Renormalize safely
    prob_sum = float(avg_probs.sum())
    if prob_sum > 0:
        avg_probs = avg_probs / prob_sum

    pred_idx = int(np.argmax(avg_probs))
    predicted_class = class_names[pred_idx]
    prob_dict = {name: round(float(p), 6) for name, p in zip(class_names, avg_probs.tolist())}
    uncertainty = compute_uncertainty_metrics(avg_probs.tolist())

    warnings.append(
        "Research decision-support ensemble output only; not a substitute for clinical radiological diagnosis."
    )
    if uncertainty["needs_review"]:
        warnings.append(
            f"High prediction uncertainty (entropy={uncertainty['normalized_entropy']:.2f}, "
            f"margin={uncertainty['top2_margin']:.2f}); recommend clinical review."
        )
    if ood_info and ood_info.get("is_ood_suspected"):
        warnings.append(
            f"Input image flagged as suspected OOD/non-radiograph (ood_score={ood_info['ood_score']:.2f})."
        )

    return {
        "status": "ok",
        "modality": "xray",
        "predicted_class": predicted_class,
        "probabilities": prob_dict,
        "uncertainty": uncertainty,
        "ood": ood_info or compute_ood_signals(source) if isinstance(source, np.ndarray) else ood_info,
        "model_version": "+".join(m["model_version"] for m in members_summary),
        "ensemble_members": members_summary,
        "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "warnings": warnings,
    }


MappingOrDict = Union[str, Path, Dict[str, Any]]
