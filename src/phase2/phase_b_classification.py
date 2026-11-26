"""Phase B: Controlled Classification Improvement Experiments on Validation Data.

Preserves all Phase 1 checkpoints; stores all new caches, checkpoints, and logs
under outputs/phase2/ and outputs/reports/phase2_model_comparison.csv.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.classification.feature_cache import extract_and_cache_backbone_features
from src.classification.fusion import MetadataEncoder
from src.classification.local_cpu_runner import (
    _encode_metadata_for_split,
    _head_selection_score,
    _load_feature_npz,
    train_frozen_head_experiment,
)
from src.classification.model import build_classifier, load_classifier_from_checkpoint
from src.classification.train import CachedResizedClassificationDataset, load_yaml_config, train_classifier
from src.data.annotations import CLASS_3_NAMES
from src.data.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_eval_transform,
    load_image_rgb,
    normalize_to_tensor,
    resize_image,
)
from src.evaluation.metrics import compute_classification_metrics
from src.reliability.calibration import fit_temperature_scaling
from src.utils.reproducibility import set_seed
from src.utils.resource_monitor import ResourceMonitor, atomic_json_save, configure_cpu_environment


def apply_radiograph_preprocessing(rgb: np.ndarray, prep_mode: str = "standard") -> np.ndarray:
    """Apply deterministic intensity/contrast preprocessing to an RGB uint8 image."""
    mode = prep_mode.strip().lower()
    if mode == "standard":
        return rgb
    if mode == "clahe":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        eq = clahe.apply(gray)
        return np.stack([eq, eq, eq], axis=-1)
    if mode == "robust_p1_p99":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lo, hi = np.percentile(gray, [1.0, 99.0])
        if hi - lo > 1.0:
            stretched = np.clip((gray - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            stretched = gray.astype(np.uint8)
        return np.stack([stretched, stretched, stretched], axis=-1)
    if mode == "clahe_robust":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lo, hi = np.percentile(gray, [1.0, 99.0])
        if hi - lo > 1.0:
            stretched = np.clip((gray - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            stretched = gray.astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        eq = clahe.apply(stretched)
        return np.stack([eq, eq, eq], axis=-1)
    raise ValueError(f"Unsupported prep_mode: {prep_mode!r}")


def ensure_phase2_image_cache(
    split_csv: Path,
    raw_dir: Path,
    cache_root: Path,
    image_size: Tuple[int, int],
    keep_aspect_ratio: bool = False,
    prep_mode: str = "standard",
    resource_monitor: Optional[ResourceMonitor] = None,
) -> Path:
    """Resize & preprocess split images once to disk PNGs with RAM safety."""
    ar_tag = "ar" if keep_aspect_ratio else "sq"
    sub = cache_root / f"{image_size[0]}x{image_size[1]}_{ar_tag}_{prep_mode}"
    sub.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(split_csv)
    built = 0
    for _, row in df.iterrows():
        rel = str(row["image_rel_path"])
        stem = Path(rel).stem
        out_png = sub / f"{stem}.png"
        if out_png.is_file():
            continue
        rgb, _, _ = load_image_rgb(raw_dir / rel)
        rgb = apply_radiograph_preprocessing(rgb, prep_mode=prep_mode)
        resized, _ = resize_image(rgb, target_size=image_size, keep_aspect_ratio=keep_aspect_ratio)
        bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        tmp_png = sub / f"{stem}.tmp.png"
        cv2.imwrite(str(tmp_png), bgr)
        os.replace(tmp_png, out_png)
        built += 1
        if resource_monitor is not None and (built % 100 == 0):
            chk = resource_monitor.check()
            if chk.should_stop:
                raise MemoryError(chk.reason or "RAM threshold exceeded during cache build.")
    return sub


def extract_or_reuse_features(
    backbone_name: str,
    split_name: str,
    split_csv: Path,
    raw_dir: Path,
    img_cache_dir: Path,
    feat_cache_dir: Path,
    image_size: Tuple[int, int],
    tag: str,
    batch_size: int = 2,
    flip_avg: bool = False,
    resource_monitor: Optional[ResourceMonitor] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract & disk-cache frozen backbone features (optionally flip-averaged)."""
    feat_cache_dir.mkdir(parents=True, exist_ok=True)
    flip_tag = "_flipavg" if flip_avg else ""
    out_npz = feat_cache_dir / f"{backbone_name}_{tag}_{image_size[0]}x{image_size[1]}{flip_tag}_{split_name}.npz"
    partial_pt = feat_cache_dir / f"{backbone_name}_{tag}_{image_size[0]}x{image_size[1]}{flip_tag}_{split_name}.partial.pt"

    if out_npz.is_file():
        return _load_feature_npz(out_npz)

    df = pd.read_csv(split_csv)
    labels = df["target_3class"].map({n: i for i, n in enumerate(CLASS_3_NAMES)}).to_numpy(dtype=np.int64)
    image_ids = df["image_id"].astype(str).tolist()
    n = len(df)

    model = build_classifier(backbone_name, num_classes=3, pretrained=True)
    model.eval()

    start_idx = 0
    chunks: List[np.ndarray] = []
    if partial_pt.is_file():
        try:
            saved = torch.load(partial_pt, map_location="cpu", weights_only=False)
            start_idx = int(saved.get("next_idx", 0))
            if "features" in saved:
                chunks.append(np.asarray(saved["features"], dtype=np.float32))
        except Exception:
            start_idx = 0
            chunks = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(start_idx, n, batch_size):
            end_i = min(n, i + batch_size)
            tensors = []
            for j in range(i, end_i):
                rel = str(df.iloc[j]["image_rel_path"])
                stem = Path(rel).stem
                png = img_cache_dir / f"{stem}.png"
                bgr = cv2.imread(str(png), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                tensors.append(normalize_to_tensor(rgb))
            bt = torch.stack(tensors, dim=0)
            f = model.extract_features(bt)
            if flip_avg:
                f_flip = model.extract_features(torch.flip(bt, dims=[-1]))
                f = 0.5 * (f + f_flip)
            chunks.append(f.cpu().numpy().astype(np.float32))
            del tensors, bt, f

            if (end_i % 250 == 0) or (resource_monitor is not None and end_i % 150 == 0):
                if resource_monitor is not None:
                    chk = resource_monitor.check()
                    if chk.should_stop:
                        merged = np.concatenate(chunks, axis=0)
                        torch.save({"next_idx": end_i, "features": merged}, partial_pt)
                        raise MemoryError(chk.reason or "RAM threshold exceeded during feature extraction.")
                merged = np.concatenate(chunks, axis=0)
                torch.save({"next_idx": end_i, "features": merged}, partial_pt)
                chunks = [merged]
                gc.collect()

    all_feats = np.concatenate(chunks, axis=0)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, features=all_feats, labels=labels, image_ids=np.asarray(image_ids))
    os.replace(tmp_npz, out_npz)
    if partial_pt.is_file():
        try:
            partial_pt.unlink()
        except OSError:
            pass
    del model
    gc.collect()
    print(f"Extracted {out_npz.name} shape={all_feats.shape} in {time.perf_counter() - t0:.1f}s")
    return all_feats, labels, image_ids


def _format_comparison_row(res: Dict[str, Any], stage: str, prep_mode: str, keep_ar: bool) -> Dict[str, Any]:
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


def save_phase2_comparison_csv(rows: List[Dict[str, Any]], path: Path = Path("outputs/reports/phase2_model_comparison.csv")) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_phase_b_experiments(run_partial_ft: bool = True) -> List[Dict[str, Any]]:
    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    set_seed(42, deterministic=True)
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=350.0)

    raw_dir = Path("data/raw")
    splits_dir = Path("data/splits")
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    p1_feat_dir = Path("data/cache/features")
    p2_cache_dir = Path("outputs/phase2/cache")
    p2_feat_dir = p2_cache_dir / "features"
    p2_ckpt_dir = Path("outputs/phase2/checkpoints")
    p2_ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_csv)
    meta_enc_11d = MetadataEncoder.fit_from_dataframe(train_df, mode="clinical_11d")
    tr_meta_11d = _encode_metadata_for_split(train_csv, meta_enc_11d)
    va_meta_11d = _encode_metadata_for_split(val_csv, meta_enc_11d)

    comp_rows: List[Dict[str, Any]] = []
    # Include Phase 1 baselines B0_E4 and B0_E6 for direct comparison
    for p1_id, stage_lbl in [("E4", "Phase1_Baseline"), ("E4_meta", "Phase1_Baseline"), ("E6", "Phase1_Baseline")]:
        p1_res_path = Path("outputs/checkpoints") / p1_id / "experiment_result.json"
        if p1_res_path.is_file():
            with open(p1_res_path, "r", encoding="utf-8") as fh:
                r = json.load(fh)
            r_copy = dict(r)
            r_copy["experiment_id"] = f"P1_{p1_id}"
            comp_rows.append(_format_comparison_row(r_copy, stage=stage_lbl, prep_mode="standard", keep_ar=False))

    def _run_head(
        exp_id: str,
        stage: str,
        desc: str,
        backbone: str,
        tr_f: np.ndarray,
        tr_y: np.ndarray,
        va_f: np.ndarray,
        va_y: np.ndarray,
        img_sz: Tuple[int, int],
        prep_mode: str,
        keep_ar: bool,
        use_meta: bool = True,
        loss_type: str = "weighted_ce",
        cw_mode: str = "effective_num",
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.05,
        dropout: float = 0.3,
        lr: float = 1e-3,
    ) -> Dict[str, Any]:
        res = train_frozen_head_experiment(
            exp_id=exp_id,
            description=desc,
            backbone_name=backbone,
            train_feats=tr_f,
            train_labels=tr_y,
            val_feats=va_f,
            val_labels=va_y,
            output_dir=p2_ckpt_dir / exp_id,
            image_size=img_sz,
            roi_mode="none",
            use_metadata_fusion=use_meta,
            metadata_encoder=meta_enc_11d if use_meta else None,
            train_meta=tr_meta_11d if use_meta else None,
            val_meta=va_meta_11d if use_meta else None,
            loss_type=loss_type,
            class_weight_mode=cw_mode,
            focal_gamma=focal_gamma,
            label_smoothing=label_smoothing,
            dropout=dropout,
            lr=lr,
            batch_size=64,
            epochs=40,
            patience=10,
            seed=42,
            resume_auto=True,
            resource_monitor=rm,
        )
        # Update saved classifier_config with prep_mode & keep_aspect_ratio accurately
        cfg_p = p2_ckpt_dir / exp_id / "classifier_config.json"
        if cfg_p.is_file():
            with open(cfg_p, "r", encoding="utf-8") as fh:
                c = json.load(fh)
            c["keep_aspect_ratio"] = keep_ar
            c["prep_mode"] = prep_mode
            atomic_json_save(c, cfg_p)
        comp_rows.append(_format_comparison_row(res, stage=stage, prep_mode=prep_mode, keep_ar=keep_ar))
        save_phase2_comparison_csv(comp_rows)
        return res

    # --- Stage B1/B2: Preprocessing & Aspect-Ratio at 160x160 (EfficientNet-B0) ---
    b_configs_160 = [
        ("B1_letterbox_160", "Stage1_Aspect", "EffNet-B0 160x160 letterbox + clinical_11d", (160, 160), True, "standard"),
        ("B2a_clahe_160", "Stage2_Contrast", "EffNet-B0 160x160 CLAHE + clinical_11d", (160, 160), False, "clahe"),
        ("B2b_robust_p1p99_160", "Stage2_Contrast", "EffNet-B0 160x160 p1-p99 stretch + clinical_11d", (160, 160), False, "robust_p1_p99"),
    ]
    stage12_results: List[Tuple[str, Tuple[int, int], bool, str, Dict[str, Any]]] = []
    for eid, stg, desc, sz, ar, pm in b_configs_160:
        tr_img_c = ensure_phase2_image_cache(train_csv, raw_dir, p2_cache_dir, sz, ar, pm, rm)
        va_img_c = ensure_phase2_image_cache(val_csv, raw_dir, p2_cache_dir, sz, ar, pm, rm)
        tag = f"{'ar' if ar else 'sq'}_{pm}"
        tr_f, tr_y, _ = extract_or_reuse_features("efficientnet_b0", "train", train_csv, raw_dir, tr_img_c, p2_feat_dir, sz, tag, 2, False, rm)
        va_f, va_y, _ = extract_or_reuse_features("efficientnet_b0", "val", val_csv, raw_dir, va_img_c, p2_feat_dir, sz, tag, 2, False, rm)
        res = _run_head(eid, stg, desc, "efficientnet_b0", tr_f, tr_y, va_f, va_y, sz, pm, ar)
        stage12_results.append((eid, sz, ar, pm, res))

    # --- Stage B3: Resolution 192x192 and 224x224 (standard squash vs best prep if better than E4_meta) ---
    # First always test standard 192 & 224 cleanly (one variable at a time: resolution only!)
    b_configs_res = [
        ("B3a_res192_std", "Stage3_Resolution", "EffNet-B0 192x192 standard + clinical_11d", (192, 192), False, "standard"),
        ("B3b_res224_std", "Stage3_Resolution", "EffNet-B0 224x224 standard + clinical_11d", (224, 224), False, "standard"),
    ]
    # If letterbox or contrast beat E4_meta (0.694477), also test that winner at 224x224
    best_prep_160 = max(stage12_results, key=lambda t: float(t[4].get("selection_score") or 0.0))
    if float(best_prep_160[4].get("selection_score") or 0.0) > 0.6945:
        _, _, w_ar, w_pm, _ = best_prep_160
        b_configs_res.append(
            (f"B3c_res224_{'ar' if w_ar else 'sq'}_{w_pm}", "Stage3_Resolution", f"EffNet-B0 224x224 ar={w_ar} {w_pm} + clinical_11d", (224, 224), w_ar, w_pm)
        )

    res_results: List[Tuple[str, Tuple[int, int], bool, str, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for eid, stg, desc, sz, ar, pm in b_configs_res:
        tr_img_c = ensure_phase2_image_cache(train_csv, raw_dir, p2_cache_dir, sz, ar, pm, rm)
        va_img_c = ensure_phase2_image_cache(val_csv, raw_dir, p2_cache_dir, sz, ar, pm, rm)
        tag = f"{'ar' if ar else 'sq'}_{pm}"
        tr_f, tr_y, _ = extract_or_reuse_features("efficientnet_b0", "train", train_csv, raw_dir, tr_img_c, p2_feat_dir, sz, tag, 2, False, rm)
        va_f, va_y, _ = extract_or_reuse_features("efficientnet_b0", "val", val_csv, raw_dir, va_img_c, p2_feat_dir, sz, tag, 2, False, rm)
        res = _run_head(eid, stg, desc, "efficientnet_b0", tr_f, tr_y, va_f, va_y, sz, pm, ar)
        res_results.append((eid, sz, ar, pm, res, tr_f, tr_y, va_f, va_y))

    # Pick winning (sz, ar, pm) across E4_meta (160 std) and stage12/stage3
    e4m_tr_f, e4m_tr_y, _ = _load_feature_npz(p1_feat_dir / "efficientnet_b0_full_160x160_train.npz")
    e4m_va_f, e4m_va_y, _ = _load_feature_npz(p1_feat_dir / "efficientnet_b0_full_160x160_val.npz")
    with open("outputs/checkpoints/E4_meta/experiment_result.json", "r", encoding="utf-8") as fh:
        e4m_res = json.load(fh)

    all_geo_cands: List[Tuple[str, Tuple[int, int], bool, str, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        ("P1_E4_meta", (160, 160), False, "standard", e4m_res, e4m_tr_f, e4m_tr_y, e4m_va_f, e4m_va_y),
    ] + res_results
    # Include stage12 as well
    for eid, sz, ar, pm, res in stage12_results:
        tag = f"{'ar' if ar else 'sq'}_{pm}"
        tr_f, tr_y, _ = _load_feature_npz(p2_feat_dir / f"efficientnet_b0_{tag}_{sz[0]}x{sz[1]}_train.npz")
        va_f, va_y, _ = _load_feature_npz(p2_feat_dir / f"efficientnet_b0_{tag}_{sz[0]}x{sz[1]}_val.npz")
        all_geo_cands.append((eid, sz, ar, pm, res, tr_f, tr_y, va_f, va_y))

    win_eid, win_sz, win_ar, win_pm, win_res, win_tr_f, win_tr_y, win_va_f, win_va_y = max(
        all_geo_cands, key=lambda t: float(t[4].get("selection_score") or 0.0)
    )
    print(f"Winning input config after Stage 1-3: {win_eid} ({win_sz}, ar={win_ar}, prep={win_pm}, score={win_res['selection_score']})")

    # --- Stage B4: Controlled Loss & Class-Weighting Ablation on Winning Input ---
    loss_specs = [
        ("B4a_ce", "ce", "none", 2.0),
        ("B4b_wce_sqrt", "weighted_ce", "sqrt", 2.0),
        ("B4c_wce_eff", "weighted_ce", "effective_num", 2.0),
        ("B4d_focal_g15_sqrt", "focal", "sqrt", 1.5),
        ("B4e_focal_g20_eff", "focal", "effective_num", 2.0),
    ]
    b4_results = []
    for eid, ltype, cw, fg in loss_specs:
        res = _run_head(
            eid,
            "Stage4_Loss",
            f"EffNet-B0 {win_sz[0]}x{win_sz[1]} {win_pm} ({ltype}/{cw} g={fg}) + clinical_11d",
            "efficientnet_b0",
            win_tr_f,
            win_tr_y,
            win_va_f,
            win_va_y,
            win_sz,
            win_pm,
            win_ar,
            loss_type=ltype,
            cw_mode=cw,
            focal_gamma=fg,
        )
        b4_results.append(res)

    best_b4 = max(b4_results, key=lambda r: float(r.get("selection_score") or 0.0))
    win_loss = str(best_b4["loss_type"])
    win_cw = str(best_b4["class_weight_mode"])
    win_fg = 1.5 if best_b4["experiment_id"] == "B4d_focal_g15_sqrt" else 2.0

    # --- Stage B5: Stronger Feature Extractors & Conservative Flip-Avg / Partial Fine-Tuning ---
    win_tr_img_c = (
        Path(f"data/cache/{win_sz[0]}x{win_sz[1]}_sq")
        if (win_sz == (160, 160) and not win_ar and win_pm == "standard" and Path(f"data/cache/160x160_sq").is_dir())
        else ensure_phase2_image_cache(train_csv, raw_dir, p2_cache_dir, win_sz, win_ar, win_pm, rm)
    )
    win_va_img_c = (
        Path(f"data/cache/{win_sz[0]}x{win_sz[1]}_sq")
        if (win_sz == (160, 160) and not win_ar and win_pm == "standard" and Path(f"data/cache/160x160_sq").is_dir())
        else ensure_phase2_image_cache(val_csv, raw_dir, p2_cache_dir, win_sz, win_ar, win_pm, rm)
    )
    win_tag = f"{'ar' if win_ar else 'sq'}_{win_pm}"

    # B5a: Flip-averaged EfficientNet-B0 features (conservative symmetric feature extraction)
    tr_f_flip, tr_y_flip, _ = extract_or_reuse_features("efficientnet_b0", "train", train_csv, raw_dir, win_tr_img_c, p2_feat_dir, win_sz, win_tag, 2, True, rm)
    va_f_flip, va_y_flip, _ = extract_or_reuse_features("efficientnet_b0", "val", val_csv, raw_dir, win_va_img_c, p2_feat_dir, win_sz, win_tag, 2, True, rm)
    _run_head(
        "B5a_effb0_flipavg",
        "Stage5_Backbone_Feat",
        f"EffNet-B0 flip-avg features ({win_sz[0]}x{win_sz[1]} {win_pm}, {win_loss}/{win_cw}) + clinical_11d",
        "efficientnet_b0",
        tr_f_flip,
        tr_y_flip,
        va_f_flip,
        va_y_flip,
        win_sz,
        win_pm,
        win_ar,
        loss_type=win_loss,
        cw_mode=win_cw,
        focal_gamma=win_fg,
    )

    # B5b: DenseNet-121 at 160x160 (radiology standard backbone, 1024-d, feasible in ~14m or win_sz)
    dn_sz = (160, 160)
    dn_tr_c = Path("data/cache/160x160_sq") if (not win_ar and win_pm == "standard" and Path("data/cache/160x160_sq").is_dir()) else ensure_phase2_image_cache(train_csv, raw_dir, p2_cache_dir, dn_sz, win_ar, win_pm, rm)
    dn_va_c = Path("data/cache/160x160_sq") if (not win_ar and win_pm == "standard" and Path("data/cache/160x160_sq").is_dir()) else ensure_phase2_image_cache(val_csv, raw_dir, p2_cache_dir, dn_sz, win_ar, win_pm, rm)
    dn_tr_f, dn_tr_y, _ = extract_or_reuse_features("densenet121", "train", train_csv, raw_dir, dn_tr_c, p2_feat_dir, dn_sz, win_tag, 2, False, rm)
    dn_va_f, dn_va_y, _ = extract_or_reuse_features("densenet121", "val", val_csv, raw_dir, dn_va_c, p2_feat_dir, dn_sz, win_tag, 2, False, rm)
    _run_head(
        "B5b_densenet121_160",
        "Stage5_Backbone_Feat",
        f"DenseNet-121 160x160 ({win_pm}, {win_loss}/{win_cw}) + clinical_11d",
        "densenet121",
        dn_tr_f,
        dn_tr_y,
        dn_va_f,
        dn_va_y,
        dn_sz,
        win_pm,
        win_ar,
        loss_type=win_loss,
        cw_mode=win_cw,
        focal_gamma=win_fg,
    )
    # Also test DenseNet-121 image-only for fairness/ablation check
    _run_head(
        "B5b_densenet121_160_imgonly",
        "Stage5_Backbone_Feat",
        f"DenseNet-121 160x160 image-only ({win_pm}, {win_loss}/{win_cw})",
        "densenet121",
        dn_tr_f,
        dn_tr_y,
        dn_va_f,
        dn_va_y,
        dn_sz,
        win_pm,
        win_ar,
        use_meta=False,
        loss_type=win_loss,
        cw_mode=win_cw,
        focal_gamma=win_fg,
    )

    # B5c: EfficientNet-V2-S at 192x192 (if feasible; 192ms/img -> ~10m)
    v2_sz = (192, 192)
    v2_tr_c = ensure_phase2_image_cache(train_csv, raw_dir, p2_cache_dir, v2_sz, win_ar, win_pm, rm)
    v2_va_c = ensure_phase2_image_cache(val_csv, raw_dir, p2_cache_dir, v2_sz, win_ar, win_pm, rm)
    v2_tr_f, v2_tr_y, _ = extract_or_reuse_features("efficientnet_v2_s", "train", train_csv, raw_dir, v2_tr_c, p2_feat_dir, v2_sz, win_tag, 2, False, rm)
    v2_va_f, v2_va_y, _ = extract_or_reuse_features("efficientnet_v2_s", "val", val_csv, raw_dir, v2_va_c, p2_feat_dir, v2_sz, win_tag, 2, False, rm)
    _run_head(
        "B5c_effnetv2s_192",
        "Stage5_Backbone_Feat",
        f"EfficientNet-V2-S 192x192 ({win_pm}, {win_loss}/{win_cw}) + clinical_11d",
        "efficientnet_v2_s",
        v2_tr_f,
        v2_tr_y,
        v2_va_f,
        v2_va_y,
        v2_sz,
        win_pm,
        win_ar,
        loss_type=win_loss,
        cw_mode=win_cw,
        focal_gamma=win_fg,
    )

    # B5d: Controlled Partial Fine-Tuning (EfficientNet-B0 last 2 blocks + clinical_11d + conservative aug, 3 epochs)
    if run_partial_ft:
        ft_id = "B5d_effb0_partial_ft"
        ft_dir = p2_ckpt_dir / ft_id
        ft_res_file = ft_dir / "experiment_result.json"
        if ft_res_file.is_file() and (ft_dir / "best_classifier.pth").is_file():
            with open(ft_res_file, "r", encoding="utf-8") as fh:
                ft_res = json.load(fh)
        else:
            init_ckpt = str((p2_ckpt_dir / best_b4["experiment_id"] / "best_classifier.pth"))
            # Prepare unified cache dir in Phase 2 layout expected by train_classifier
            ft_cache_root = p2_cache_dir / f"ft_{win_pm}"
            ft_sub = ft_cache_root / f"{win_sz[0]}x{win_sz[1]}_{'ar' if win_ar else 'sq'}"
            if not ft_sub.is_dir():
                ft_sub.mkdir(parents=True, exist_ok=True)
                for src_dir in (win_tr_img_c, win_va_img_c):
                    for p in src_dir.glob("*.png"):
                        dst = ft_sub / p.name
                        if not dst.exists():
                            try:
                                os.link(p, dst)
                            except OSError:
                                import shutil
                                shutil.copy2(p, dst)

            base_yaml = load_yaml_config(Path("configs/classification.yaml"))
            base_yaml["experiment"]["seed"] = 42
            base_yaml["data"]["image_size"] = list(win_sz)
            base_yaml["data"]["keep_aspect_ratio"] = win_ar
            base_yaml["data"]["cache_resized_dir"] = str(ft_cache_root)
            base_yaml["data"]["roi_mode"] = "none"
            base_yaml["data"]["num_workers"] = 0
            base_yaml["model"]["backbone"] = "efficientnet_b0"
            base_yaml["model"]["pretrained"] = True
            base_yaml["model"]["use_metadata_fusion"] = True
            base_yaml["model"]["metadata_mode"] = "clinical_11d"
            base_yaml["model"]["head_hidden_dim"] = 0
            base_yaml["model"]["partial_finetune_blocks"] = 2
            base_yaml["model"]["freeze_backbone_epochs"] = 0
            base_yaml["model"]["init_from_checkpoint"] = init_ckpt
            base_yaml["training"]["epochs"] = 3
            base_yaml["training"]["batch_size"] = 4
            base_yaml["training"]["auto_adjust_batch_size"] = False
            base_yaml["training"]["learning_rate"] = 1e-4
            base_yaml["training"]["backbone_lr_scale"] = 0.25
            base_yaml["training"]["use_amp"] = False
            base_yaml["imbalance"]["loss_type"] = win_loss
            base_yaml["imbalance"]["class_weight_mode"] = win_cw
            base_yaml["imbalance"]["focal_gamma"] = win_fg
            base_yaml["early_stopping"]["patience"] = 3
            base_yaml["evaluation"]["tta"] = False
            base_yaml["inference"]["tta"] = False
            base_yaml["resource_monitor"] = {"warn_ram_percent": 80.0, "stop_ram_percent": 85.0, "min_available_ram_mb": 350.0}

            t_ft = time.perf_counter()
            ft_out = train_classifier(
                base_yaml,
                cli_overrides={
                    "output_dir": str(ft_dir),
                    "device": "cpu",
                    "resume_from": "auto",
                    "cache_resized_dir": str(ft_cache_root),
                    "init_from_checkpoint": init_ckpt,
                },
            )
            from src.classification.evaluate import run_split_inference

            ft_model, _ = load_classifier_from_checkpoint(ft_dir / "best_classifier.pth", device="cpu")
            eval_ds = CachedResizedClassificationDataset(
                val_csv,
                cache_subdir=win_va_img_c,
                raw_dir=raw_dir,
                task="3class",
                transform=build_eval_transform(win_sz, keep_aspect_ratio=win_ar),
                return_metadata=True,
                roi_mode="none",
            )
            eval_loader = DataLoader(eval_ds, batch_size=4, shuffle=False, num_workers=0, pin_memory=False)
            y_true_ft, _, y_prob_ft, _, _, y_logits_ft = run_split_inference(
                model=ft_model,
                loader=eval_loader,
                device=torch.device("cpu"),
                amp_enabled=False,
                tta=False,
                return_logits=True,
                metadata_encoder=meta_enc_11d,
            )
            ft_metrics = compute_classification_metrics(
                y_true=y_true_ft,
                y_prob=y_prob_ft,
                class_names=list(CLASS_3_NAMES),
                malignant_class="Malignant",
            )
            np.savez_compressed(ft_dir / "val_logits.npz", logits=y_logits_ft, labels=y_true_ft)
            ft_res = {
                "experiment_id": ft_id,
                "description": f"EffNet-B0 partial fine-tune (last 2 blocks, {win_sz[0]}x{win_sz[1]} {win_pm}, conservative aug) + clinical_11d",
                "status": "stopped" if ft_out.get("stopped_reason") else "completed",
                "stopped_reason": ft_out.get("stopped_reason"),
                "backbone": "efficientnet_b0",
                "pretrained_loaded": True,
                "input_mode": "REAL_FULL_IMAGE",
                "roi_mode": "none",
                "use_metadata_fusion": True,
                "metadata_mode": "clinical_11d",
                "loss_type": win_loss,
                "class_weight_mode": win_cw,
                "training_mode": "partial_finetune_last_2_blocks_conservative_aug",
                "image_size": list(win_sz),
                "seed": 42,
                "epochs_completed": ft_out["epochs_completed"],
                "best_epoch": ft_out["best_epoch"],
                "selection_score": round(_head_selection_score(ft_metrics), 6),
                "train_time_sec": round(time.perf_counter() - t_ft, 3),
                "checkpoint_path": str(ft_dir / "best_classifier.pth"),
                "config_path": str(ft_dir / "classifier_config.json"),
                "class_mapping_path": str(ft_dir / "class_mapping.json"),
                "val_logits_path": str(ft_dir / "val_logits.npz"),
                "val_metrics": ft_metrics,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            atomic_json_save(ft_res, ft_res_file)
            del ft_model
            gc.collect()
        comp_rows.append(_format_comparison_row(ft_res, stage="Stage5_PartialFT", prep_mode=win_pm, keep_ar=win_ar))
        save_phase2_comparison_csv(comp_rows)

    print("Phase B controlled experiments completed. Saved outputs/reports/phase2_model_comparison.csv")
    return comp_rows


if __name__ == "__main__":
    run_phase_b_experiments(run_partial_ft=True)
