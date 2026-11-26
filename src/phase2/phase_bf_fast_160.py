"""Phase B (Stage 4 Loss Ablation) & Phase F (Metadata & Fairness Controlled Ablation).

Runs sequentially on CPU using train-fitted transformations and pre-cached 160x160
EfficientNet-B0 features (data/cache/features/efficientnet_b0_full_160x160_*.npz),
respecting ResourceMonitor(warn=80%, stop=85%).

Updates outputs/reports/phase2_model_comparison.csv and saves
outputs/phase2/reports/phase_f_metadata_fairness.json.
"""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from src.classification.fusion import MetadataEncoder
from src.classification.local_cpu_runner import _encode_metadata_for_split, _load_feature_npz, train_frozen_head_experiment
from src.data.annotations import CLASS_3_NAMES
from src.evaluation.metrics import compute_classification_metrics
from src.utils.reproducibility import set_seed
from src.utils.resource_monitor import ResourceMonitor, atomic_json_save, configure_cpu_environment


class SubsetMetadataEncoder:
    """Train-fitted slice over clinical_11d for clean Phase F metadata ablations."""

    def __init__(self, base_encoder: MetadataEncoder, indices: Sequence[int], mode_name: str) -> None:
        self.base_encoder = base_encoder
        self.indices = list(indices)
        self.mode = "clinical_11d"
        self.subset_name = mode_name
        self.age_mean = base_encoder.age_mean
        self.age_std = base_encoder.age_std
        self.feature_names = [base_encoder.feature_names[i] for i in self.indices]
        self.dim = len(self.indices)
        self.output_dim = len(self.indices)

    def encode_row(self, row: Optional[Any]) -> np.ndarray:
        vec = self.base_encoder.encode_row(row)
        return vec[self.indices].astype(np.float32)

    def encode_batch(self, rows: Sequence[Optional[Any]]) -> torch.Tensor:
        arr = np.stack([self.encode_row(r) for r in rows], axis=0).astype(np.float32)
        return torch.from_numpy(arr)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "base_mode": self.base_encoder.mode,
            "indices": self.indices,
            "age_mean": float(self.age_mean),
            "age_std": float(self.age_std),
            "dim": int(self.dim),
            "feature_names": list(self.feature_names),
        }


def _row_from_result(res: Dict[str, Any], stage: str, prep_mode: str = "standard", keep_ar: bool = False) -> Dict[str, Any]:
    m = res.get("val_metrics") or {}
    per_cls = m.get("per_class") or {}
    mal_prec = (per_cls.get("Malignant") or {}).get("precision")
    return {
        "experiment_id": res["experiment_id"],
        "stage": stage,
        "description": res["description"],
        "backbone": res["backbone"],
        "image_size": "x".join(str(x) for x in res.get("image_size", [160, 160])),
        "prep_mode": prep_mode,
        "keep_aspect_ratio": keep_ar,
        "use_metadata_fusion": res.get("use_metadata_fusion", False),
        "loss_type": res.get("loss_type"),
        "class_weight_mode": res.get("class_weight_mode"),
        "training_mode": res.get("training_mode"),
        "accuracy": round(float(m.get("accuracy") or 0.0), 4),
        "balanced_accuracy": round(float(m.get("balanced_accuracy") or 0.0), 4),
        "macro_f1": round(float(m.get("macro_f1") or 0.0), 4),
        "auroc_macro_ovr": round(float(m.get("auroc_macro_ovr") or 0.0), 4),
        "pr_auc_macro": round(float(m.get("pr_auc_macro") or 0.0), 4),
        "malignant_recall": round(float(m.get("malignant_sensitivity") or 0.0), 4),
        "malignant_precision": round(float(mal_prec or 0.0), 4),
        "malignant_fn": m.get("malignant_false_negatives"),
        "malignant_fp": m.get("malignant_false_positives"),
        "malignant_to_normal": m.get("malignant_to_normal_errors"),
        "brier_score": round(float(m.get("brier_score") or 0.0), 4),
        "log_loss": round(float(m.get("log_loss") or 0.0), 4),
        "ece": round(float(m.get("expected_calibration_error") or 0.0), 4),
        "selection_score": res.get("selection_score"),
        "train_time_sec": res.get("train_time_sec"),
    }


def upsert_comparison_csv(new_rows: List[Dict[str, Any]], csv_path: Path = Path("outputs/reports/phase2_model_comparison.csv")) -> None:
    existing: List[Dict[str, Any]] = []
    if csv_path.is_file():
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            existing = list(csv.DictReader(fh))
    by_id: Dict[str, Dict[str, Any]] = {r["experiment_id"]: r for r in existing}
    order: List[str] = [r["experiment_id"] for r in existing]
    for r in new_rows:
        eid = r["experiment_id"]
        if eid not in by_id:
            order.append(eid)
        by_id[eid] = r
    merged = [by_id[eid] for eid in order]
    if not merged:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(merged[0].keys()))
        writer.writeheader()
        writer.writerows(merged)


def _compute_subgroup_metrics(val_df: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray, col: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    y_pred = np.argmax(y_prob, axis=1)
    for val in sorted(val_df[col].fillna("missing").astype(str).unique()):
        idx = np.where(val_df[col].fillna("missing").astype(str).to_numpy() == val)[0]
        if idx.size == 0:
            continue
        yt = y_true[idx]
        yp = y_pred[idx]
        pr = y_prob[idx]
        n_mal = int((yt == 2).sum())
        mal_tp = int(((yt == 2) & (yp == 2)).sum())
        mal_fp = int(((yt != 2) & (yp == 2)).sum())
        mal_fn = int(((yt == 2) & (yp != 2)).sum())
        acc = float((yt == yp).mean())
        # Compute macro f1 carefully over present classes or full 3 classes
        m = compute_classification_metrics(yt, y_pred=yp, y_prob=pr, class_names=list(CLASS_3_NAMES), malignant_class="Malignant")
        out[str(val)] = {
            "n": int(idx.size),
            "n_normal": int((yt == 0).sum()),
            "n_benign": int((yt == 1).sum()),
            "n_malignant": n_mal,
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(float(m.get("balanced_accuracy") or 0.0), 4),
            "macro_f1": round(float(m.get("macro_f1") or 0.0), 4),
            "malignant_recall": round(mal_tp / n_mal, 4) if n_mal > 0 else None,
            "malignant_fp": mal_fp,
            "malignant_fn": mal_fn,
        }
    return out


def run_bf_fast_160() -> Dict[str, Any]:
    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    set_seed(42, deterministic=True)
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=350.0)

    splits_dir = Path("data/splits")
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    p1_feat_dir = Path("data/cache/features")
    tr_f, tr_y, _ = _load_feature_npz(p1_feat_dir / "efficientnet_b0_full_160x160_train.npz")
    va_f, va_y, _ = _load_feature_npz(p1_feat_dir / "efficientnet_b0_full_160x160_val.npz")

    meta_enc_11d = MetadataEncoder.fit_from_dataframe(train_df, mode="clinical_11d")
    tr_meta_11d = _encode_metadata_for_split(train_csv, meta_enc_11d)
    va_meta_11d = _encode_metadata_for_split(val_csv, meta_enc_11d)

    p2_ckpt_dir = Path("outputs/phase2/checkpoints")
    p2_ckpt_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    # 1. Stage B4: Loss & Weighting ablation on cached 160x160 EffNet-B0 features + clinical_11d
    loss_specs = [
        ("B4a_ce_160", "ce", "none", 2.0),
        ("B4b_wce_sqrt_160", "weighted_ce", "sqrt", 2.0),
        ("B4c_wce_eff_160", "weighted_ce", "effective_num", 2.0),
        ("B4d_focal_g15_sqrt_160", "focal", "sqrt", 1.5),
        ("B4e_focal_g20_eff_160", "focal", "effective_num", 2.0),
    ]
    b4_results: List[Dict[str, Any]] = []
    for eid, ltype, cw, fg in loss_specs:
        res = train_frozen_head_experiment(
            exp_id=eid,
            description=f"EffNet-B0 160x160 std ({ltype}/{cw} g={fg}) + clinical_11d",
            backbone_name="efficientnet_b0",
            train_feats=tr_f,
            train_labels=tr_y,
            val_feats=va_f,
            val_labels=va_y,
            output_dir=p2_ckpt_dir / eid,
            image_size=(160, 160),
            roi_mode="none",
            use_metadata_fusion=True,
            metadata_encoder=meta_enc_11d,
            train_meta=tr_meta_11d,
            val_meta=va_meta_11d,
            loss_type=ltype,
            class_weight_mode=cw,
            focal_gamma=fg,
            label_smoothing=0.05,
            dropout=0.3,
            lr=1e-3,
            batch_size=64,
            epochs=40,
            patience=10,
            seed=42,
            resume_auto=True,
            resource_monitor=rm,
        )
        b4_results.append(res)
        rows.append(_row_from_result(res, stage="Stage4_Loss"))
        upsert_comparison_csv(rows)

    best_b4 = max(b4_results, key=lambda r: float(r.get("selection_score") or 0.0))
    win_loss = str(best_b4["loss_type"])
    win_cw = str(best_b4["class_weight_mode"])
    win_fg = 1.5 if best_b4["experiment_id"] == "B4d_focal_g15_sqrt_160" else 2.0

    # 2. Phase F: Controlled Metadata & Fairness Ablation (all train-fitted!)
    # Feature index slices in clinical_11d:
    # 0: age_norm, 1: age_missing, 2: gender_F, 3: gender_M, 4: gender_unknown,
    # 5: region_upper limb, 6: region_lower limb, 7: region_pelvis,
    # 8: view_frontal, 9: view_lateral, 10: view_oblique
    f_specs: List[Tuple[str, str, Optional[List[int]]]] = [
        ("F1_img_only", "EffNet-B0 160x160 Image only (no metadata)", None),
        ("F2_img_age", "EffNet-B0 160x160 + train-fitted age (2d)", [0, 1]),
        ("F3_img_demographics", "EffNet-B0 160x160 + demographics (age + gender, 5d)", [0, 1, 2, 3, 4]),
        ("F4_img_view", "EffNet-B0 160x160 + imaging view (3d)", [8, 9, 10]),
        ("F5_img_region", "EffNet-B0 160x160 + anatomical_region (3d)", [5, 6, 7]),
        ("F6_img_clinical11d", "EffNet-B0 160x160 + clinical_11d (11d)", list(range(11))),
    ]

    val_df = val_df.copy()
    val_df["age_bin"] = pd.cut(
        val_df["age"].fillna(-1),
        bins=[-2, -0.1, 18, 40, 60, 120],
        labels=["missing", "0-18", "19-40", "41-60", "61+"],
    ).astype(str)

    f_summary: List[Dict[str, Any]] = []
    f_subgroups: Dict[str, Any] = {}
    for eid, desc, idx_slice in f_specs:
        if idx_slice is None:
            enc = None
            tm, vm = None, None
        else:
            enc = SubsetMetadataEncoder(meta_enc_11d, idx_slice, eid)
            tm = tr_meta_11d[:, idx_slice]
            vm = va_meta_11d[:, idx_slice]

        exp_out = p2_ckpt_dir / eid
        res = train_frozen_head_experiment(
            exp_id=eid,
            description=f"{desc} ({win_loss}/{win_cw})",
            backbone_name="efficientnet_b0",
            train_feats=tr_f,
            train_labels=tr_y,
            val_feats=va_f,
            val_labels=va_y,
            output_dir=exp_out,
            image_size=(160, 160),
            roi_mode="none",
            use_metadata_fusion=(idx_slice is not None),
            metadata_encoder=enc,
            train_meta=tm,
            val_meta=vm,
            loss_type=win_loss,
            class_weight_mode=win_cw,
            focal_gamma=win_fg,
            label_smoothing=0.05,
            dropout=0.3,
            lr=1e-3,
            batch_size=64,
            epochs=40,
            patience=10,
            seed=42,
            resume_auto=True,
            resource_monitor=rm,
        )
        gc.collect()
        if res.get("status") != "completed" or not (exp_out / "val_logits.npz").is_file():
            raise RuntimeError(f"Experiment {eid} did not complete cleanly: status={res.get('status')}, reason={res.get('stopped_reason')}")
        rows.append(_row_from_result(res, stage="PhaseF_Metadata"))
        upsert_comparison_csv(rows)

        # Load val logits to compute subgroup breakdowns
        npz = np.load(exp_out / "val_logits.npz")
        logits = npz["logits"]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = probs / probs.sum(axis=1, keepdims=True)
        vm_dict = res["val_metrics"]
        f_summary.append(
            {
                "experiment_id": eid,
                "meta_dim": 0 if idx_slice is None else len(idx_slice),
                "feature_names": [] if enc is None else enc.feature_names,
                "accuracy": round(float(vm_dict["accuracy"]), 4),
                "balanced_accuracy": round(float(vm_dict["balanced_accuracy"]), 4),
                "macro_f1": round(float(vm_dict["macro_f1"]), 4),
                "auroc_macro_ovr": round(float(vm_dict["auroc_macro_ovr"]), 4),
                "pr_auc_macro": round(float(vm_dict["pr_auc_macro"]), 4),
                "malignant_recall": round(float(vm_dict["malignant_sensitivity"]), 4),
                "malignant_precision": round(float(vm_dict["per_class"]["Malignant"]["precision"]), 4),
                "malignant_fn": vm_dict["malignant_false_negatives"],
                "malignant_fp": vm_dict["malignant_false_positives"],
                "malignant_to_normal": vm_dict["malignant_to_normal_errors"],
                "ece": round(float(vm_dict["expected_calibration_error"]), 4),
                "brier_score": round(float(vm_dict["brier_score"]), 4),
                "log_loss": round(float(vm_dict["log_loss"]), 4),
                "selection_score": res["selection_score"],
            }
        )
        f_subgroups[eid] = {
            "anatomical_region": _compute_subgroup_metrics(val_df, va_y, probs, "anatomical_region"),
            "view_type": _compute_subgroup_metrics(val_df, va_y, probs, "view_type"),
            "age_bin": _compute_subgroup_metrics(val_df, va_y, probs, "age_bin"),
            "gender": _compute_subgroup_metrics(val_df, va_y, probs, "gender"),
            "center_audit_only": _compute_subgroup_metrics(val_df, va_y, probs, "center"),
        }

    # Missing-value availability audit on train/val
    availability = {}
    for sp_name, df_sp in [("train", train_df), ("val", val_df)]:
        availability[sp_name] = {
            "n": int(len(df_sp)),
            "age_missing_count": int(df_sp["age"].isna().sum()),
            "gender_missing_or_unknown": int((df_sp["gender"].isna() | ~df_sp["gender"].isin(["F", "M"])).sum()),
            "anatomical_region_counts": df_sp["anatomical_region"].fillna("missing").value_counts().to_dict(),
            "view_type_counts": df_sp["view_type"].fillna("missing").value_counts().to_dict(),
        }

    phase_f_report = {
        "winning_b4_loss": {"experiment_id": best_b4["experiment_id"], "loss_type": win_loss, "class_weight_mode": win_cw, "focal_gamma": win_fg},
        "shortcut_protection_policy": "anatomical_site and center remain excluded from all predictive models due to Phase 1 shortcut-leakage audit.",
        "missing_value_behavior": {
            "age": f"Imputed to train mean ({meta_enc_11d.age_mean:.2f} yrs, age_norm=0.0) and age_missing=1.0; scaled by train std ({meta_enc_11d.age_std:.2f}).",
            "gender": "One-hot [F, M, unknown]; missing/unrecognized maps to gender_unknown=1.0.",
            "anatomical_region": "One-hot [upper limb, lower limb, pelvis]; missing maps to all zeros [0,0,0].",
            "view_type": "One-hot [frontal, lateral, oblique]; missing maps to all zeros [0,0,0].",
            "none_metadata_vector": meta_enc_11d.encode_row(None).tolist(),
        },
        "data_availability": availability,
        "b4_loss_comparison": [
            {
                "experiment_id": r["experiment_id"],
                "loss_type": r["loss_type"],
                "class_weight_mode": r["class_weight_mode"],
                "balanced_accuracy": round(float(r["val_metrics"]["balanced_accuracy"]), 4),
                "macro_f1": round(float(r["val_metrics"]["macro_f1"]), 4),
                "malignant_recall": round(float(r["val_metrics"]["malignant_sensitivity"]), 4),
                "malignant_precision": round(float(r["val_metrics"]["per_class"]["Malignant"]["precision"]), 4),
                "ece": round(float(r["val_metrics"]["expected_calibration_error"]), 4),
                "brier_score": round(float(r["val_metrics"]["brier_score"]), 4),
                "selection_score": r["selection_score"],
            }
            for r in b4_results
        ],
        "phase_f_ablation_summary": f_summary,
        "subgroup_performance": f_subgroups,
    }
    atomic_json_save(phase_f_report, Path("outputs/phase2/reports/phase_f_metadata_fairness.json"))
    print("Stage B4 + Phase F completed:")
    for item in phase_f_report["b4_loss_comparison"]:
        print(" B4:", item)
    for item in f_summary:
        print(" F:", {k: item[k] for k in ("experiment_id", "balanced_accuracy", "macro_f1", "malignant_recall", "malignant_precision", "auroc_macro_ovr", "ece")})
    return phase_f_report


if __name__ == "__main__":
    run_bf_fast_160()
