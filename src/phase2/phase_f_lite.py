"""Phase F (Ultra-Low-RAM): Metadata & Fairness Controlled Ablation.

Keeps training RSS ~215 MB by training the exact MetadataFusionClassifier head
architecture in pure torch+numpy (no torchvision/sklearn/pandas/matplotlib/cv2
loaded during training), respecting ResourceMonitor(warn=80%, stop=85%).
Subprocess `--eval` computes full sklearn metrics & subgroup fairness tables.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.utils.reproducibility import set_seed
from src.utils.resource_monitor import ResourceMonitor, atomic_json_save, atomic_torch_save, configure_cpu_environment

CLASS_3_NAMES = ("Normal", "Benign", "Malignant")


class PureFusionHead(nn.Module):
    """Matches MetadataFusionClassifier head over cached backbone features."""

    def __init__(self, feat_dim: int, meta_dim: int = 0, hidden_dim: int = 128, dropout: float = 0.3, num_classes: int = 3) -> None:
        super().__init__()
        self.meta_dim = meta_dim
        if meta_dim > 0:
            self.meta_mlp = nn.Sequential(
                nn.Linear(meta_dim, 32),
                nn.LayerNorm(32),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(32, 32),
                nn.ReLU(inplace=True),
            )
            in_dim = feat_dim + 32
        else:
            self.meta_mlp = None
            in_dim = feat_dim
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, feat: torch.Tensor, meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.meta_mlp is not None:
            assert meta is not None
            x = torch.cat([feat, self.meta_mlp(meta)], dim=1)
        else:
            x = feat
        return self.classifier(x)


def _compute_eff_weights(y: np.ndarray, num_classes: int = 3, beta: float = 0.999) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    eff = 1.0 - np.power(beta, np.maximum(counts, 1.0))
    w = (1.0 - beta) / np.maximum(eff, 1e-8)
    w = w / np.mean(w)
    return torch.tensor(w, dtype=torch.float32)


def _encode_csv_clinical_11d(csv_path: Path, age_mean: float, age_std: float) -> Tuple[np.ndarray, np.ndarray]:
    rows_meta: List[List[float]] = []
    labels: List[int] = []
    c2i = {n: i for i, n in enumerate(CLASS_3_NAMES)}
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            labels.append(c2i[r["target_3class"]])
            age_raw = str(r.get("age", "")).strip()
            if age_raw == "" or age_raw.lower() == "nan":
                age_norm, age_miss = 0.0, 1.0
            else:
                age_norm, age_miss = (float(age_raw) - age_mean) / max(1e-3, age_std), 0.0
            g = str(r.get("gender", "")).strip().upper()
            gf = 1.0 if g == "F" else 0.0
            gm = 1.0 if g == "M" else 0.0
            gu = 1.0 if (gf + gm) == 0.0 else 0.0
            reg = str(r.get("anatomical_region", "")).strip().lower()
            ru = 1.0 if reg == "upper limb" else 0.0
            rl = 1.0 if reg == "lower limb" else 0.0
            rp = 1.0 if reg == "pelvis" else 0.0
            vw = str(r.get("view_type", "")).strip().lower()
            vf = 1.0 if vw == "frontal" else 0.0
            vl = 1.0 if vw == "lateral" else 0.0
            vo = 1.0 if vw == "oblique" else 0.0
            rows_meta.append([age_norm, age_miss, gf, gm, gu, ru, rl, rp, vf, vl, vo])
    return np.asarray(rows_meta, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def _fit_age_stats_csv(train_csv: Path) -> Tuple[float, float]:
    ages: List[float] = []
    with open(train_csv, "r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            s = str(r.get("age", "")).strip()
            if s != "" and s.lower() != "nan":
                ages.append(float(s))
    arr = np.asarray(ages, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def _fast_selection_score(va_y: np.ndarray, va_probs: np.ndarray) -> float:
    pred = np.argmax(va_probs, axis=1)
    recalls = []
    f1s = []
    for c in range(3):
        tp = float(((va_y == c) & (pred == c)).sum())
        fn = float(((va_y == c) & (pred != c)).sum())
        fp = float(((va_y != c) & (pred == c)).sum())
        rec = tp / max(1.0, tp + fn)
        prec = tp / max(1.0, tp + fp)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        f1s.append(f1)
    bal_acc = sum(recalls) / 3.0
    macro_f1 = sum(f1s) / 3.0
    mal_rec = recalls[2]
    return 0.45 * bal_acc + 0.35 * macro_f1 + 0.20 * mal_rec


def train_phase_f_heads() -> None:
    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    set_seed(42, deterministic=True)
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=350.0)

    train_csv = Path("data/splits/train.csv")
    val_csv = Path("data/splits/val.csv")
    age_mean, age_std = _fit_age_stats_csv(train_csv)

    tr_meta_11d, tr_y = _encode_csv_clinical_11d(train_csv, age_mean, age_std)
    va_meta_11d, va_y = _encode_csv_clinical_11d(val_csv, age_mean, age_std)

    tr_npz = np.load("data/cache/features/efficientnet_b0_full_160x160_train.npz")
    va_npz = np.load("data/cache/features/efficientnet_b0_full_160x160_val.npz")
    tr_f = tr_npz["features"].astype(np.float32)
    va_f = va_npz["features"].astype(np.float32)

    cw = _compute_eff_weights(tr_y, num_classes=3, beta=0.999)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    feat_names_11d = [
        "age_norm", "age_missing", "gender_F", "gender_M", "gender_unknown",
        "region_upper limb", "region_lower limb", "region_pelvis",
        "view_frontal", "view_lateral", "view_oblique",
    ]
    f_specs: List[Tuple[str, str, Optional[List[int]]]] = [
        ("F1_img_only", "EffNet-B0 160x160 Image only (no metadata)", None),
        ("F2_img_age", "EffNet-B0 160x160 + train-fitted age (2d)", [0, 1]),
        ("F3_img_demographics", "EffNet-B0 160x160 + demographics (age + gender, 5d)", [0, 1, 2, 3, 4]),
        ("F4_img_view", "EffNet-B0 160x160 + imaging view (3d)", [8, 9, 10]),
        ("F5_img_region", "EffNet-B0 160x160 + anatomical_region (3d)", [5, 6, 7]),
        ("F6_img_clinical11d", "EffNet-B0 160x160 + clinical_11d (11d)", list(range(11))),
    ]

    ckpt_root = Path("outputs/phase2/checkpoints")
    for eid, desc, idx_slice in f_specs:
        out_dir = ckpt_root / eid
        out_dir.mkdir(parents=True, exist_ok=True)
        res_p = out_dir / "experiment_result.json"
        if res_p.is_file() and (out_dir / "val_logits.npz").is_file():
            with open(res_p, "r", encoding="utf-8") as fh:
                prev = json.load(fh)
            if prev.get("status") == "completed" and not prev.get("stopped_reason"):
                print(f"[SKIP] {eid} already completed.")
                continue

        chk = rm.check()
        if chk.should_stop:
            raise MemoryError(chk.reason or f"RAM stop triggered before {eid}")

        set_seed(42, deterministic=True)
        meta_dim = 0 if idx_slice is None else len(idx_slice)
        model = PureFusionHead(feat_dim=tr_f.shape[1], meta_dim=meta_dim, hidden_dim=128, dropout=0.3, num_classes=3)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        if idx_slice is not None:
            tr_ds = TensorDataset(torch.from_numpy(tr_f), torch.from_numpy(tr_meta_11d[:, idx_slice]), torch.from_numpy(tr_y))
            va_ds = TensorDataset(torch.from_numpy(va_f), torch.from_numpy(va_meta_11d[:, idx_slice]), torch.from_numpy(va_y))
        else:
            tr_ds = TensorDataset(torch.from_numpy(tr_f), torch.from_numpy(tr_y))
            va_ds = TensorDataset(torch.from_numpy(va_f), torch.from_numpy(va_y))

        tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True, num_workers=0)
        va_loader = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=0)

        best_score = -1.0
        best_ep = 0
        best_logits: Optional[np.ndarray] = None
        best_sd: Optional[Dict[str, torch.Tensor]] = None
        no_imp = 0
        t0 = time.perf_counter()
        stopped_reason = None

        for ep in range(1, 41):
            c_ep = rm.check()
            if c_ep.should_stop:
                stopped_reason = c_ep.reason
                break
            model.train()
            for batch in tr_loader:
                opt.zero_grad(set_to_none=True)
                if idx_slice is not None:
                    bf, bm, by = batch
                    lg = model(bf, bm)
                else:
                    bf, by = batch
                    lg = model(bf)
                loss = criterion(lg, by)
                loss.backward()
                opt.step()

            model.eval()
            lgs = []
            with torch.no_grad():
                for batch in va_loader:
                    if idx_slice is not None:
                        bf, bm, _ = batch
                        lg = model(bf, bm)
                    else:
                        bf, _ = batch
                        lg = model(bf)
                    lgs.append(lg.cpu().numpy())
            va_lg = np.concatenate(lgs, axis=0)
            z = va_lg - va_lg.max(axis=1, keepdims=True)
            pr = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
            sc = _fast_selection_score(va_y, pr)
            if sc > best_score:
                best_score = sc
                best_ep = ep
                best_logits = va_lg
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= 10:
                    break

        if stopped_reason or best_sd is None or best_logits is None:
            raise MemoryError(stopped_reason or f"{eid} failed to converge before stop")

        atomic_torch_save({"head_state_dict": best_sd, "meta_dim": meta_dim, "indices": idx_slice}, out_dir / "head_checkpoint.pt")
        np.savez_compressed(out_dir / "val_logits.npz", logits=best_logits, labels=va_y)
        meta_stub = {
            "experiment_id": eid,
            "description": f"{desc} (weighted_ce/effective_num)",
            "status": "completed",
            "stopped_reason": None,
            "backbone": "efficientnet_b0",
            "pretrained_loaded": True,
            "input_mode": "REAL_FULL_IMAGE",
            "roi_mode": "none",
            "use_metadata_fusion": idx_slice is not None,
            "metadata_mode": eid if idx_slice is not None else "none",
            "feature_names": [] if idx_slice is None else [feat_names_11d[i] for i in idx_slice],
            "age_mean": age_mean,
            "age_std": age_std,
            "loss_type": "weighted_ce",
            "class_weight_mode": "effective_num",
            "training_mode": "frozen_backbone_cached_features",
            "image_size": [160, 160],
            "seed": 42,
            "epochs_completed": ep,
            "best_epoch": best_ep,
            "selection_score": round(best_score, 6),
            "train_time_sec": round(time.perf_counter() - t0, 3),
            "val_logits_path": str(out_dir / "val_logits.npz"),
        }
        atomic_json_save(meta_stub, res_p)
        print(f"[DONE] {eid} best_ep={best_ep} sel={best_score:.4f} time={meta_stub['train_time_sec']}s")
        del model
        gc.collect()


def evaluate_phase_f_and_report() -> None:
    import pandas as pd
    from src.classification.fusion import MetadataEncoder
    from src.evaluation.metrics import compute_classification_metrics
    from src.phase2.phase_bf_fast_160 import _compute_subgroup_metrics, _row_from_result, upsert_comparison_csv

    train_df = pd.read_csv("data/splits/train.csv")
    val_df = pd.read_csv("data/splits/val.csv")
    val_df = val_df.copy()
    val_df["age_bin"] = pd.cut(
        val_df["age"].fillna(-1),
        bins=[-2, -0.1, 18, 40, 60, 120],
        labels=["missing", "0-18", "19-40", "41-60", "61+"],
    ).astype(str)
    meta_enc_11d = MetadataEncoder.fit_from_dataframe(train_df, mode="clinical_11d")

    ckpt_root = Path("outputs/phase2/checkpoints")
    f_ids = [
        "F1_img_only",
        "F2_img_age",
        "F3_img_demographics",
        "F4_img_view",
        "F5_img_region",
        "F6_img_clinical11d",
    ]
    rows: List[Dict[str, Any]] = []
    f_summary: List[Dict[str, Any]] = []
    f_subgroups: Dict[str, Any] = {}

    for eid in f_ids:
        out_dir = ckpt_root / eid
        res_p = out_dir / "experiment_result.json"
        with open(res_p, "r", encoding="utf-8") as fh:
            res = json.load(fh)
        npz = np.load(out_dir / "val_logits.npz")
        lg = npz["logits"]
        va_y = npz["labels"]
        z = lg - lg.max(axis=1, keepdims=True)
        pr = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        vm_dict = compute_classification_metrics(y_true=va_y, y_prob=pr, class_names=list(CLASS_3_NAMES), malignant_class="Malignant")
        res["val_metrics"] = vm_dict
        atomic_json_save(res, res_p)
        rows.append(_row_from_result(res, stage="PhaseF_Metadata"))
        f_summary.append(
            {
                "experiment_id": eid,
                "meta_dim": len(res.get("feature_names", [])),
                "feature_names": res.get("feature_names", []),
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
            "anatomical_region": _compute_subgroup_metrics(val_df, va_y, pr, "anatomical_region"),
            "view_type": _compute_subgroup_metrics(val_df, va_y, pr, "view_type"),
            "age_bin": _compute_subgroup_metrics(val_df, va_y, pr, "age_bin"),
            "gender": _compute_subgroup_metrics(val_df, va_y, pr, "gender"),
            "center_audit_only": _compute_subgroup_metrics(val_df, va_y, pr, "center"),
        }

    upsert_comparison_csv(rows)
    availability = {
        sp_name: {
            "n": int(len(df_sp)),
            "age_missing_count": int(df_sp["age"].isna().sum()),
            "gender_missing_or_unknown": int((df_sp["gender"].isna() | ~df_sp["gender"].isin(["F", "M"])).sum()),
            "anatomical_region_counts": df_sp["anatomical_region"].fillna("missing").value_counts().to_dict(),
            "view_type_counts": df_sp["view_type"].fillna("missing").value_counts().to_dict(),
        }
        for sp_name, df_sp in [("train", train_df), ("val", val_df)]
    }
    report = {
        "shortcut_protection_policy": "anatomical_site and center remain excluded from all predictive models due to Phase 1 shortcut-leakage audit.",
        "missing_value_behavior": {
            "age": f"Imputed to train mean ({meta_enc_11d.age_mean:.2f} yrs, age_norm=0.0) and age_missing=1.0; scaled by train std ({meta_enc_11d.age_std:.2f}).",
            "gender": "One-hot [F, M, unknown]; missing/unrecognized maps to gender_unknown=1.0.",
            "anatomical_region": "One-hot [upper limb, lower limb, pelvis]; missing maps to all zeros [0,0,0].",
            "view_type": "One-hot [frontal, lateral, oblique]; missing maps to all zeros [0,0,0].",
            "none_metadata_vector": meta_enc_11d.encode_row(None).tolist(),
        },
        "data_availability": availability,
        "phase_f_ablation_summary": f_summary,
        "subgroup_performance": f_subgroups,
    }
    atomic_json_save(report, Path("outputs/phase2/reports/phase_f_metadata_fairness.json"))
    for s in f_summary:
        print("F:", {k: s[k] for k in ("experiment_id", "balanced_accuracy", "macro_f1", "malignant_recall", "malignant_precision", "auroc_macro_ovr", "ece")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if not args.eval_only:
        train_phase_f_heads()
        # Run evaluation in a clean subprocess so pandas/sklearn doesn't overlap training RAM
        subprocess.run([sys.executable, "-m", "src.phase2.phase_f_lite", "--eval-only"], check=True)
    else:
        evaluate_phase_f_and_report()
