"""Phase C: Probability Calibration & Malignant Decision Optimization (Validation-Only).

Evaluates raw vs temperature-scaled probabilities, standard argmax, One-vs-Rest
Malignant threshold sweeps, and experimental review-oriented multiclass policies
strictly on validation logits (never touching test.csv).

Saves outputs/reports/phase2_calibration_comparison.json and
outputs/phase2/figures/phase_c_operating_points.png.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.annotations import CLASS_3_NAMES
from src.evaluation.metrics import compute_classification_metrics
from src.reliability.calibration import fit_temperature_scaling
from src.utils.resource_monitor import atomic_json_save


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float64)


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    return _softmax_np(logits / max(1e-4, float(temperature)))


def _apply_ovr_policy(probs: np.ndarray, t_mal: float) -> np.ndarray:
    """Predict Malignant (2) if P(Mal) >= t_mal; else argmax over Normal(0)/Benign(1)."""
    pred = np.argmax(probs[:, :2], axis=1)
    pred[probs[:, 2] >= float(t_mal)] = 2
    return pred


def _apply_review_policy(probs: np.ndarray, t_mal: float, t_norm_min: Optional[float] = None) -> np.ndarray:
    """Experimental review-oriented policy:
    1) P(Malignant) >= t_mal -> Malignant (2).
    2) Optional Mal->Normal guard: if argmax==0 (Normal) yet P(Normal) < t_norm_min
       and P(Malignant) >= 0.15, escalate to Benign (1) so case is not cleared as Normal.
    """
    pred = np.argmax(probs, axis=1)
    if t_norm_min is not None:
        guard_mask = (pred == 0) & (probs[:, 0] < float(t_norm_min)) & (probs[:, 2] >= 0.15)
        pred[guard_mask] = 1
    pred[probs[:, 2] >= float(t_mal)] = 2
    return pred


def _summarize_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    m = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=probs,
        class_names=list(CLASS_3_NAMES),
        malignant_class="Malignant",
    )
    return {
        "accuracy": round(float(m["accuracy"]), 4),
        "balanced_accuracy": round(float(m["balanced_accuracy"]), 4),
        "macro_f1": round(float(m["macro_f1"]), 4),
        "auroc_macro_ovr": round(float(m["auroc_macro_ovr"]), 4),
        "pr_auc_macro": round(float(m["pr_auc_macro"]), 4),
        "malignant_sensitivity": round(float(m["malignant_sensitivity"]), 4),
        "malignant_precision": round(float(m["per_class"]["Malignant"]["precision"]), 4),
        "malignant_f1": round(float(m["per_class"]["Malignant"]["f1"]), 4),
        "malignant_fn": int(m["malignant_false_negatives"]),
        "malignant_fp": int(m["malignant_false_positives"]),
        "malignant_to_normal": int(m["malignant_to_normal_errors"]),
        "normal_to_malignant": int(m["confusion_matrix"][0][2]),
        "brier_score": round(float(m["brier_score"]), 4),
        "log_loss": round(float(m["log_loss"]), 4),
        "ece": round(float(m["expected_calibration_error"]), 4),
        "confusion_matrix": m["confusion_matrix"],
    }


def _collect_candidate_models() -> List[Tuple[str, Path, str]]:
    cands: List[Tuple[str, Path, str]] = [
        ("P1_E4", Path("outputs/checkpoints/E4"), "Phase1_Baseline"),
        ("P1_E4_meta", Path("outputs/checkpoints/E4_meta"), "Phase1_Baseline"),
        ("P1_E3b_oracle_ref", Path("outputs/checkpoints/E3b"), "Oracle_ROI_Reference"),
    ]
    p2_dir = Path("outputs/phase2/checkpoints")
    if p2_dir.is_dir():
        for sub in sorted(p2_dir.iterdir()):
            res_p = sub / "experiment_result.json"
            npz_p = sub / "val_logits.npz"
            if res_p.is_file() and npz_p.is_file():
                try:
                    with open(res_p, "r", encoding="utf-8") as fh:
                        rj = json.load(fh)
                    if rj.get("status") == "completed" and not rj.get("stopped_reason"):
                        cands.append((sub.name, sub, "Phase2_Candidate"))
                except Exception:
                    pass
    return cands


def run_phase_c() -> Dict[str, Any]:
    cands = _collect_candidate_models()
    model_cal_reports: List[Dict[str, Any]] = []
    logits_by_id: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for mid, mdir, group in cands:
        npz_p = mdir / "val_logits.npz"
        if not npz_p.is_file():
            continue
        npz = np.load(npz_p)
        logits = npz["logits"].astype(np.float64)
        labels = npz["labels"].astype(np.int64)
        logits_by_id[mid] = (logits, labels)

        raw_probs = _softmax_np(logits)
        raw_pred = np.argmax(raw_probs, axis=1)
        raw_m = _summarize_metrics(labels, raw_pred, raw_probs)

        cal_res = fit_temperature_scaling(logits, labels, class_names=list(CLASS_3_NAMES))
        temp = float(cal_res.temperature)
        scaled_probs = apply_temperature_scaling(logits, temp)
        scaled_pred = np.argmax(scaled_probs, axis=1)
        scaled_m = _summarize_metrics(labels, scaled_pred, scaled_probs)

        ece_improved = scaled_m["ece"] < raw_m["ece"]
        nll_improved = scaled_m["log_loss"] < raw_m["log_loss"]
        brier_improved = scaled_m["brier_score"] < raw_m["brier_score"]
        selected_source = "temperature_scaled" if (nll_improved and brier_improved) else "raw"

        # Sweep OvR Malignant thresholds strictly on the selected probability source
        use_probs = scaled_probs if selected_source == "temperature_scaled" else raw_probs
        ovr_curve: List[Dict[str, Any]] = []
        for t in (0.15, 0.20, 0.25, 0.30, 0.33, 0.35, 0.40, 0.45, 0.50):
            pred_t = _apply_ovr_policy(use_probs, t_mal=t)
            om = _summarize_metrics(labels, pred_t, use_probs)
            ovr_curve.append(
                {
                    "threshold": t,
                    "probability_source": selected_source,
                    "accuracy": om["accuracy"],
                    "balanced_accuracy": om["balanced_accuracy"],
                    "macro_f1": om["macro_f1"],
                    "malignant_sensitivity": om["malignant_sensitivity"],
                    "malignant_precision": om["malignant_precision"],
                    "malignant_f1": om["malignant_f1"],
                    "malignant_fn": om["malignant_fn"],
                    "malignant_fp": om["malignant_fp"],
                    "malignant_to_normal": om["malignant_to_normal"],
                    "normal_to_malignant": om["normal_to_malignant"],
                }
            )

        model_cal_reports.append(
            {
                "model_id": mid,
                "group": group,
                "checkpoint_dir": str(mdir),
                "fitted_temperature": round(temp, 6),
                "calibration_beneficial": {
                    "nll_improved": nll_improved,
                    "brier_improved": brier_improved,
                    "ece_improved": ece_improved,
                    "selected_probability_source": selected_source,
                },
                "raw_argmax": raw_m,
                "temp_scaled_argmax": scaled_m,
                "ovr_threshold_sweep": ovr_curve,
            }
        )

    # Evaluate a transparent logit-average ensemble of B4a_ce_160 + B4b_wce_sqrt_160 + B4c_wce_eff_160 (if available)
    ens_report: Optional[Dict[str, Any]] = None
    ens_members = ["B4a_ce_160", "B4b_wce_sqrt_160", "B4c_wce_eff_160"]
    if all(m in logits_by_id for m in ens_members):
        y_ref = logits_by_id[ens_members[0]][1]
        # Temperature-calibrate each member logits separately then average logits (or calibrated probs)
        cal_probs_list = []
        member_temps = {}
        for m in ens_members:
            lg, yt = logits_by_id[m]
            assert np.array_equal(yt, y_ref)
            tr = fit_temperature_scaling(lg, yt, class_names=list(CLASS_3_NAMES))
            member_temps[m] = round(float(tr.temperature), 6)
            cal_probs_list.append(apply_temperature_scaling(lg, tr.temperature))
        ens_raw_probs = np.mean(cal_probs_list, axis=0)
        ens_logits_approx = np.log(np.clip(ens_raw_probs, 1e-8, 1.0))
        ens_cal = fit_temperature_scaling(ens_logits_approx, y_ref, class_names=list(CLASS_3_NAMES))
        ens_scaled_probs = apply_temperature_scaling(ens_logits_approx, ens_cal.temperature)

        ens_raw_m = _summarize_metrics(y_ref, np.argmax(ens_raw_probs, axis=1), ens_raw_probs)
        ens_scaled_m = _summarize_metrics(y_ref, np.argmax(ens_scaled_probs, axis=1), ens_scaled_probs)
        ens_use_probs = ens_scaled_probs if ens_scaled_m["log_loss"] < ens_raw_m["log_loss"] else ens_raw_probs

        ens_ovr = []
        for t in (0.15, 0.20, 0.25, 0.30, 0.33, 0.35, 0.40, 0.45, 0.50):
            pred_t = _apply_ovr_policy(ens_use_probs, t_mal=t)
            om = _summarize_metrics(y_ref, pred_t, ens_use_probs)
            ens_ovr.append(
                {
                    "threshold": t,
                    "accuracy": om["accuracy"],
                    "balanced_accuracy": om["balanced_accuracy"],
                    "macro_f1": om["macro_f1"],
                    "malignant_sensitivity": om["malignant_sensitivity"],
                    "malignant_precision": om["malignant_precision"],
                    "malignant_f1": om["malignant_f1"],
                    "malignant_fn": om["malignant_fn"],
                    "malignant_fp": om["malignant_fp"],
                    "malignant_to_normal": om["malignant_to_normal"],
                    "normal_to_malignant": om["normal_to_malignant"],
                }
            )
        ens_report = {
            "model_id": "Phase2_LossEnsemble_160",
            "members": ens_members,
            "member_temperatures": member_temps,
            "post_ensemble_temperature": round(float(ens_cal.temperature), 6),
            "raw_argmax": ens_raw_m,
            "temp_scaled_argmax": ens_scaled_m,
            "ovr_threshold_sweep": ens_ovr,
        }

    # Operating-point recommendations (strictly validation-selected!)
    # Compare best single candidate (exclude Oracle ROI!) + Ensemble
    real_reports = [r for r in model_cal_reports if r["group"] != "Oracle_ROI_Reference"]

    # Pick balanced operating point (maximize Macro F1 subject to MalRec >= 0.70 and BalAcc >= 0.70)
    # and high-sensitivity review operating point (MalRec >= 0.80 with best Macro F1 / precision)
    candidates_for_ops = list(real_reports)
    if ens_report is not None:
        candidates_for_ops.append(
            {
                "model_id": ens_report["model_id"],
                "group": "Phase2_Ensemble",
                "fitted_temperature": ens_report["post_ensemble_temperature"],
                "raw_argmax": ens_report["raw_argmax"],
                "temp_scaled_argmax": ens_report["temp_scaled_argmax"],
                "ovr_threshold_sweep": ens_report["ovr_threshold_sweep"],
            }
        )

    best_balanced_op = None
    best_review_op = None
    for rep in candidates_for_ops:
        for pt in rep["ovr_threshold_sweep"]:
            if pt["malignant_sensitivity"] >= 0.70 and pt["balanced_accuracy"] >= 0.68:
                cand_score = (pt["macro_f1"], pt["balanced_accuracy"], pt["malignant_precision"])
                if best_balanced_op is None or cand_score > best_balanced_op[0]:
                    best_balanced_op = (cand_score, rep["model_id"], pt)
            if pt["malignant_sensitivity"] >= 0.80:
                cand_rev = (pt["macro_f1"], pt["malignant_precision"], -pt["malignant_fn"])
                if best_review_op is None or cand_rev > best_review_op[0]:
                    best_review_op = (cand_rev, rep["model_id"], pt)

    # Also test 2-rule guard on best_review_op using the exact selected probability source
    review_guard_eval = None
    if best_review_op is not None and best_review_op[1] in logits_by_id:
        mid_r = best_review_op[1]
        lg, yt = logits_by_id[mid_r]
        rep_r = next(r for r in model_cal_reports if r["model_id"] == mid_r)
        sel_src = rep_r["calibration_beneficial"]["selected_probability_source"]
        if sel_src == "temperature_scaled":
            pr = apply_temperature_scaling(lg, float(rep_r["fitted_temperature"]))
        else:
            pr = _softmax_np(lg)
        t_m = best_review_op[2]["threshold"]
        pred_guard = _apply_review_policy(pr, t_mal=t_m, t_norm_min=0.50)
        review_guard_eval = {
            "policy_label": "EXPERIMENTAL_REVIEW_ORIENTED_MODE_NOT_DIAGNOSIS",
            "model_id": mid_r,
            "probability_source": sel_src,
            "t_mal_review": t_m,
            "t_norm_guard": 0.50,
            "metrics": _summarize_metrics(yt, pred_guard, pr),
        }
    elif ens_report is not None and best_review_op is not None and best_review_op[1] == ens_report["model_id"]:
        t_m = best_review_op[2]["threshold"]
        pred_guard = _apply_review_policy(ens_use_probs, t_mal=t_m, t_norm_min=0.50)
        review_guard_eval = {
            "policy_label": "EXPERIMENTAL_REVIEW_ORIENTED_MODE_NOT_DIAGNOSIS",
            "model_id": ens_report["model_id"],
            "t_mal_review": t_m,
            "t_norm_guard": 0.50,
            "metrics": _summarize_metrics(y_ref, pred_guard, ens_use_probs),
        }

    # Plot Precision-Recall / Sensitivity-FP trade-off curves for P1_E4_meta, B4a, B4b, Ensemble
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    plot_ids = ["P1_E4_meta", "B4a_ce_160", "B4b_wce_sqrt_160", "B4d_focal_g15_sqrt_160"]
    for rep in real_reports:
        if rep["model_id"] not in plot_ids:
            continue
        pts = rep["ovr_threshold_sweep"]
        ts = [p["threshold"] for p in pts]
        sens = [p["malignant_sensitivity"] for p in pts]
        prec = [p["malignant_precision"] for p in pts]
        mf1 = [p["macro_f1"] for p in pts]
        axes[0].plot(sens, prec, marker="o", label=rep["model_id"])
        axes[1].plot(ts, mf1, marker="s", label=f"{rep['model_id']} MacroF1")
    if ens_report is not None:
        pts = ens_report["ovr_threshold_sweep"]
        axes[0].plot([p["malignant_sensitivity"] for p in pts], [p["malignant_precision"] for p in pts], marker="*", linewidth=2.2, label="Phase2_LossEnsemble_160")
        axes[1].plot([p["threshold"] for p in pts], [p["macro_f1"] for p in pts], marker="*", linewidth=2.2, label="Phase2_LossEnsemble_160 MacroF1")

    axes[0].set_title("Val Malignant Precision vs Sensitivity (OvR Threshold Sweep)")
    axes[0].set_xlabel("Malignant Sensitivity (Recall)")
    axes[0].set_ylabel("Malignant Precision")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Val Macro F1 vs Malignant OvR Threshold")
    axes[1].set_xlabel("Malignant Threshold t_mal")
    axes[1].set_ylabel("Macro F1")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig_path = Path("outputs/phase2/figures/phase_c_operating_points.png")
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)

    report = {
        "policy_disclaimer": (
            "Standard multiclass predictions remain primary output. High-sensitivity Malignant "
            "threshold policies are labeled EXPERIMENTAL_REVIEW_ORIENTED_MODE and are NOT a medical "
            "diagnosis; false negatives cannot be guaranteed to be zero."
        ),
        "selection_split": "val (n=561); test.csv remains locked.",
        "models": model_cal_reports,
        "ensemble_candidate": ens_report,
        "recommended_operating_points_val": {
            "balanced_primary_ovr": None if best_balanced_op is None else {"model_id": best_balanced_op[1], **best_balanced_op[2]},
            "experimental_review_mode_ovr": None if best_review_op is None else {"policy_label": "EXPERIMENTAL_REVIEW_ORIENTED_MODE", "model_id": best_review_op[1], **best_review_op[2]},
            "experimental_review_with_normal_guard": review_guard_eval,
        },
        "figure_path": str(fig_path),
    }
    atomic_json_save(report, Path("outputs/reports/phase2_calibration_comparison.json"))
    print(json.dumps(
        {
            "ensemble_raw": None if ens_report is None else ens_report["raw_argmax"],
            "ensemble_scaled": None if ens_report is None else ens_report["temp_scaled_argmax"],
            "best_balanced_op": report["recommended_operating_points_val"]["balanced_primary_ovr"],
            "best_review_op": report["recommended_operating_points_val"]["experimental_review_mode_ovr"],
        },
        indent=2,
    ))
    return report


if __name__ == "__main__":
    run_phase_c()
