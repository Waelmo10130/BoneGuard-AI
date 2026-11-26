"""Post-hoc temperature scaling calibration fitted strictly on validation logits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.evaluation.metrics import compute_classification_metrics


@dataclass(frozen=True)
class TemperatureCalibrationResult:
    """Summary of validation-only temperature scaling calibration."""

    temperature: float
    pre_nll: float
    post_nll: float
    pre_brier: Optional[float]
    post_brier: Optional[float]
    pre_ece: Optional[float]
    post_ece: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temperature": round(self.temperature, 6),
            "pre_nll": round(self.pre_nll, 6),
            "post_nll": round(self.post_nll, 6),
            "pre_brier": round(self.pre_brier, 6) if self.pre_brier is not None else None,
            "post_brier": round(self.post_brier, 6) if self.post_brier is not None else None,
            "pre_ece": round(self.pre_ece, 6) if self.pre_ece is not None else None,
            "post_ece": round(self.post_ece, 6) if self.post_ece is not None else None,
        }


class TemperatureScaler(nn.Module):
    """Single-parameter post-hoc temperature scaling module (Guo et al., 2017)."""

    def __init__(self, temperature: float = 1.0) -> None:
        super().__init__()
        init_log_t = float(np.log(max(1e-3, float(temperature))))
        self.log_temperature = nn.Parameter(torch.tensor([init_log_t], dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).clamp(0.05, 20.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature).clamp(0.05, 20.0)
        return logits / temp


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    class_names: Optional[Sequence[str]] = None,
) -> TemperatureCalibrationResult:
    """Fit scalar temperature T > 0 on validation logits ONLY by minimizing NLL."""
    logits_t = torch.tensor(np.asarray(val_logits, dtype=np.float32))
    targets_t = torch.tensor(np.asarray(val_targets, dtype=np.int64))
    if logits_t.ndim != 2 or logits_t.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D val_logits, got shape {tuple(logits_t.shape)}")

    with torch.no_grad():
        pre_probs = torch.softmax(logits_t, dim=1).numpy()
        pre_nll = float(F.cross_entropy(logits_t, targets_t).item())

    pre_m = compute_classification_metrics(
        y_true=val_targets,
        y_prob=pre_probs,
        class_names=class_names,
    )

    # Coarse grid search followed by LBFGS refinement for deterministic global optimum
    best_t = 1.0
    best_nll = pre_nll
    with torch.no_grad():
        for t_cand in np.linspace(0.25, 4.0, 76):
            cand_nll = float(F.cross_entropy(logits_t / float(t_cand), targets_t).item())
            if cand_nll < best_nll:
                best_nll = cand_nll
                best_t = float(t_cand)

    scaler = TemperatureScaler(temperature=best_t)
    optimizer = torch.optim.LBFGS([scaler.log_temperature], lr=0.05, max_iter=50)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(scaler(logits_t), targets_t)
        loss.backward()
        return loss

    optimizer.step(_closure)

    with torch.no_grad():
        scaled_logits = scaler(logits_t)
        post_nll = float(F.cross_entropy(scaled_logits, targets_t).item())
        post_probs = torch.softmax(scaled_logits, dim=1).numpy()

    final_t = scaler.temperature
    if post_nll > pre_nll + 1e-6:
        # Guard against optimization overshoot
        final_t = 1.0
        post_nll = pre_nll
        post_probs = pre_probs

    post_m = compute_classification_metrics(
        y_true=val_targets,
        y_prob=post_probs,
        class_names=class_names,
    )

    return TemperatureCalibrationResult(
        temperature=final_t,
        pre_nll=pre_nll,
        post_nll=post_nll,
        pre_brier=pre_m.get("brier_score"),
        post_brier=post_m.get("brier_score"),
        pre_ece=pre_m.get("expected_calibration_error"),
        post_ece=post_m.get("expected_calibration_error"),
    )
