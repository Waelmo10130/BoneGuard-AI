"""Phase G: Frozen Held-Out Test Evaluation & Comprehensive Phase 2 Audit.

Evaluates the validation-frozen Phase 2 models and operating points ONCE on the
locked held-out test set (data/splits/test.csv, n=561), alongside Phase 1 E6
baseline and raw-vs-temperature-scaled probability comparisons + 1,000-sample
bootstrap 95% confidence intervals.

Saves outputs/reports/phase2_final_audit.json and
outputs/phase2/reports/phase2_test_evaluation.json.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.data.annotations import CLASS_3_NAMES
from src.utils.reproducibility import set_seed
from src.utils.resource_monitor import atomic_json_save, configure_cpu_environment


def extract_and_verify_test_features() -> None:
    """Extract 160x160 EfficientNet-B0 features on test.csv using E4_meta backbone & verify val match."""
    from PIL import Image
    from src.classification.model import load_classifier_from_checkpoint

    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    out_npz = Path("outputs/phase2/cache/features/efficientnet_b0_full_160x160_test.npz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    if out_npz.is_file():
        print("Test features already cached at", out_npz)
        return

    model, _ = load_classifier_from_checkpoint("outputs/checkpoints/E4_meta/best_classifier.pth", device="cpu")
    model.backbone.classifier = torch.nn.Identity()
    model.eval()

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    img_dir = Path("data/cache/160x160_sq")

    # Sanity check against first 16 val images in data/cache/features/efficientnet_b0_full_160x160_val.npz
    val_ref = np.load("data/cache/features/efficientnet_b0_full_160x160_val.npz")
    with open("data/splits/val.csv", "r", encoding="utf-8", newline="") as fh:
        val_rows = list(csv.DictReader(fh))[:16]
    vt = []
    for r in val_rows:
        stem = Path(r["image_rel_path"]).stem
        with Image.open(img_dir / f"{stem}.png") as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        x = (rgb - mean) / std
        vt.append(torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))))
    with torch.no_grad():
        vf = model.backbone(torch.stack(vt, dim=0)).numpy()
    max_diff = float(np.max(np.abs(vf - val_ref["features"][:16])))
    print(f"Backbone feature extraction parity check on 16 val images: max_abs_diff={max_diff:.6e}")
    assert max_diff < 1e-4, f"Feature extraction mismatch: {max_diff}"

    # Extract all 561 test images
    with open("data/splits/test.csv", "r", encoding="utf-8", newline="") as fh:
        test_rows = list(csv.DictReader(fh))
    c2i = {n: i for i, n in enumerate(CLASS_3_NAMES)}
    labels = np.array([c2i[r["target_3class"]] for r in test_rows], dtype=np.int64)
    image_ids = [r["image_id"] for r in test_rows]

    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(test_rows), 4):
            bt = []
            for r in test_rows[i : i + 4]:
                stem = Path(r["image_rel_path"]).stem
                with Image.open(img_dir / f"{stem}.png") as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                x = (rgb - mean) / std
                bt.append(torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))))
            chunks.append(model.backbone(torch.stack(bt, dim=0)).numpy().astype(np.float32))
    feats = np.concatenate(chunks, axis=0)
    np.savez_compressed(out_npz, features=feats, labels=labels, image_ids=np.asarray(image_ids))
    print(f"Saved test features {feats.shape} to {out_npz}")
    del model
    gc.collect()


def extract_test_predicted_roi_features() -> None:
    """Run frozen SpatialTumorLocalizer on held-out test.csv (zero LabelMe access at crop/cls) and extract EffNet-B0 features."""
    import os
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    from src.classification.roi import crop_box_with_margin
    from src.data.preprocessing import load_image_rgb, resize_image
    from src.phase2.phase_d_localization import SpatialTumorLocalizer, _box_iou_np, _decode_spatial_best_box, _prepare_gt_union_boxes

    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    feat_npz = Path("outputs/phase2/cache/features/efficientnet_b0_pred_roi_160x160_test.npz")
    loc_eval_p = Path("outputs/phase2/reports/phase_d_localizer_test_eval.json")
    if feat_npz.is_file() and loc_eval_p.is_file():
        print("Test Predicted-ROI features and localizer test eval already exist.")
        return

    with open("data/splits/test.csv", "r", encoding="utf-8", newline="") as fh:
        test_rows = list(csv.DictReader(fh))
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    img_dir = Path("data/cache/160x160_sq")
    pred_cache_dir = Path("outputs/phase2/cache/pred_roi_160")
    pred_cache_dir.mkdir(parents=True, exist_ok=True)
    pred_boxes_json = Path("outputs/phase2/cache/pred_boxes_test.json")

    if not pred_boxes_json.is_file():
        ck = torch.load("outputs/phase2/detection/mobilenetv3_spatial_160/best_localizer.pth", map_location="cpu", weights_only=False)
        loc_model = SpatialTumorLocalizer(pretrained=False)
        loc_model.load_state_dict(ck["model_state_dict"])
        loc_model.eval()
        preds: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for r in test_rows:
                stem = Path(r["image_rel_path"]).stem
                with Image.open(img_dir / f"{stem}.png") as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                x = (rgb - mean) / std
                xt = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0)
                pres_lg, sp_map = loc_model(xt)
                p_pres = float(torch.sigmoid(pres_lg).item())
                pbox_t, obj_p = _decode_spatial_best_box(sp_map)
                preds.append(
                    {
                        "image_id": r["image_id"],
                        "stem": stem,
                        "p_tumor": round(p_pres, 6),
                        "obj_prob": round(float(obj_p.item()), 6),
                        "pred_box_norm": [round(float(v), 6) for v in pbox_t.squeeze(0).numpy().tolist()],
                    }
                )
        elapsed = time.perf_counter() - t0
        atomic_json_save(preds, pred_boxes_json)
        del loc_model, ck
        gc.collect()
    else:
        preds = json.loads(pred_boxes_json.read_text(encoding="utf-8"))
        elapsed = 0.0

    # Crop predicted ROIs on raw test images using ONLY detector output (zero LabelMe access)
    raw_dir = Path("data/raw")
    for i, (r, pred) in enumerate(zip(test_rows, preds)):
        stem = pred["stem"]
        out_png = pred_cache_dir / f"{stem}.png"
        if not out_png.is_file():
            rgb_raw, (w0, h0), _ = load_image_rgb(raw_dir / r["image_rel_path"])
            bx = pred["pred_box_norm"]
            abs_box = [bx[0] * w0, bx[1] * h0, bx[2] * w0, bx[3] * h0]
            if pred["p_tumor"] >= 0.35 and (abs_box[2] - abs_box[0]) >= 8 and (abs_box[3] - abs_box[1]) >= 8:
                cropped, _ = crop_box_with_margin(rgb_raw, abs_box, margin=0.25, input_mode="predicted_roi")
            else:
                cropped = rgb_raw
            resized, _ = resize_image(cropped, target_size=(160, 160), keep_aspect_ratio=False)
            tmp_png = pred_cache_dir / f"{stem}.tmp.png"
            Image.fromarray(resized).save(tmp_png)
            os.replace(tmp_png, out_png)
            del rgb_raw, cropped, resized
            if (i + 1) % 100 == 0:
                gc.collect()

    # Evaluate localizer IoU & presence AUROC on test.csv (for localization metric reporting only)
    if not loc_eval_p.is_file():
        gt_recs = _prepare_gt_union_boxes(Path("data/splits/test.csv"), Path("outputs/phase2/cache/det_union_boxes_test.json"))
        y_pres = np.array([g["has_tumor"] for g in gt_recs])
        p_pres = np.array([p["p_tumor"] for p in preds])
        tum_ious = [_box_iou_np(np.asarray(p["pred_box_norm"]), np.asarray(g["union_box_norm"])) for g, p in zip(gt_recs, preds) if g["has_tumor"] == 1]
        mal_ious = [_box_iou_np(np.asarray(p["pred_box_norm"]), np.asarray(g["union_box_norm"])) for g, p in zip(gt_recs, preds) if g["target_3class"] == "Malignant"]
        norm_c = sum(1 for g in gt_recs if g["has_tumor"] == 0)
        norm_fp035 = sum(1 for g, p in zip(gt_recs, preds) if g["has_tumor"] == 0 and p["p_tumor"] >= 0.35)
        norm_fp050 = sum(1 for g, p in zip(gt_recs, preds) if g["has_tumor"] == 0 and p["p_tumor"] >= 0.50)
        loc_test = {
            "detector_model": "SpatialTumorLocalizer(MobileNetV3-Small, 160x160)",
            "test_samples": len(gt_recs),
            "presence_auroc": round(float(roc_auc_score(y_pres, p_pres)), 4),
            "tumor_only_mean_iou": round(float(np.mean(tum_ious)), 4),
            "tumor_only_median_iou": round(float(np.median(tum_ious)), 4),
            "tumor_recall_iou_03": round(float(np.mean([1.0 if v >= 0.3 else 0.0 for v in tum_ious])), 4),
            "tumor_recall_iou_05": round(float(np.mean([1.0 if v >= 0.5 else 0.0 for v in tum_ious])), 4),
            "malignant_mean_iou": round(float(np.mean(mal_ious)), 4),
            "malignant_recall_iou_03": round(float(np.mean([1.0 if v >= 0.3 else 0.0 for v in mal_ious])), 4),
            "normal_fp_rate_at_035": round(norm_fp035 / max(1, norm_c), 4),
            "normal_fp_rate_at_050": round(norm_fp050 / max(1, norm_c), 4),
        }
        atomic_json_save(loc_test, loc_eval_p)
        print("Test Localizer Metrics:", json.dumps(loc_test, indent=2))

    if not feat_npz.is_file():
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        backbone.classifier = torch.nn.Identity()
        backbone.eval()
        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(test_rows), 4):
                bt = []
                for r in test_rows[i : i + 4]:
                    stem = Path(r["image_rel_path"]).stem
                    with Image.open(pred_cache_dir / f"{stem}.png") as im:
                        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                    x = (rgb - mean) / std
                    bt.append(torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))))
                chunks.append(backbone(torch.stack(bt, dim=0)).numpy().astype(np.float32))
                if (i // 4) % 40 == 0:
                    gc.collect()
        feats = np.concatenate(chunks, axis=0)
        tmp_npz = feat_npz.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, features=feats)
        os.replace(tmp_npz, feat_npz)
        print(f"Saved test Predicted-ROI features {feats.shape} to {feat_npz}")
        del backbone
        gc.collect()


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float64)


def _bootstrap_cis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, List[float]]:
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, bals, mf1s, aurocs, mrecs, mprecs = [], [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        pr = y_prob[idx]
        if len(np.unique(yt)) < 3:
            continue
        accs.append(float((yt == yp).mean()))
        bals.append(float(balanced_accuracy_score(yt, yp)))
        mf1s.append(float(f1_score(yt, yp, average="macro", zero_division=0)))
        aurocs.append(float(roc_auc_score(yt, pr, multi_class="ovr", average="macro")))
        mal_pos = yt == 2
        if mal_pos.any():
            mrecs.append(float(((yt == 2) & (yp == 2)).sum() / mal_pos.sum()))
        mal_pred = yp == 2
        mprecs.append(float(((yt == 2) & (yp == 2)).sum() / mal_pred.sum()) if mal_pred.any() else 0.0)

    def _ci(arr: List[float]) -> List[float]:
        a = np.asarray(arr, dtype=np.float64)
        return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]

    return {
        "n_bootstrap_valid": len(accs),
        "accuracy_95ci": _ci(accs),
        "balanced_accuracy_95ci": _ci(bals),
        "macro_f1_95ci": _ci(mf1s),
        "auroc_macro_ovr_95ci": _ci(aurocs),
        "malignant_sensitivity_95ci": _ci(mrecs),
        "malignant_precision_95ci": _ci(mprecs),
    }


def _full_metric_bundle(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, with_ci: bool = True) -> Dict[str, Any]:
    from src.evaluation.metrics import compute_classification_metrics

    m = compute_classification_metrics(y_true=y_true, y_pred=y_pred, y_prob=y_prob, class_names=list(CLASS_3_NAMES), malignant_class="Malignant")
    out: Dict[str, Any] = {
        "accuracy": round(float(m["accuracy"]), 4),
        "balanced_accuracy": round(float(m["balanced_accuracy"]), 4),
        "macro_f1": round(float(m["macro_f1"]), 4),
        "per_class": {
            cls: {
                "precision": round(float(m["per_class"][cls]["precision"]), 4),
                "recall": round(float(m["per_class"][cls]["recall"]), 4),
                "f1": round(float(m["per_class"][cls]["f1"]), 4),
                "support": int(m["per_class"][cls]["support"]),
            }
            for cls in CLASS_3_NAMES
        },
        "auroc_macro_ovr": round(float(m["auroc_macro_ovr"]), 4),
        "pr_auc_macro": round(float(m["pr_auc_macro"]), 4),
        "malignant_sensitivity": round(float(m["malignant_sensitivity"]), 4),
        "malignant_precision": round(float(m["per_class"]["Malignant"]["precision"]), 4),
        "malignant_fn": int(m["malignant_false_negatives"]),
        "malignant_fp": int(m["malignant_false_positives"]),
        "malignant_to_normal": int(m["malignant_to_normal_errors"]),
        "normal_to_malignant": int(m["confusion_matrix"][0][2]),
        "brier_score": round(float(m["brier_score"]), 4),
        "log_loss": round(float(m["log_loss"]), 4),
        "ece": round(float(m["expected_calibration_error"]), 4),
        "confusion_matrix": m["confusion_matrix"],
    }
    if with_ci:
        out["bootstrap_95ci_1000"] = _bootstrap_cis(y_true, y_pred, y_prob, n_boot=1000, seed=42)
    return out


def _forward_full_ckpt_logits(ckpt_path: Path, feats: np.ndarray, meta_11d: np.ndarray) -> np.ndarray:
    from src.classification.model import load_classifier_from_checkpoint

    model, _ = load_classifier_from_checkpoint(ckpt_path, device="cpu")
    model.eval()
    with torch.no_grad():
        lg = model.forward_from_features(torch.from_numpy(feats), torch.from_numpy(meta_11d)).numpy()
    del model
    return lg


def _forward_head_ckpt_logits(head_ckpt_path: Path, feats: np.ndarray, meta_11d: np.ndarray) -> np.ndarray:
    from src.phase2.phase_f_lite import PureFusionHead

    ck = torch.load(head_ckpt_path, map_location="cpu", weights_only=False)
    idx_slice = ck["indices"]
    meta_dim = int(ck["meta_dim"])
    head = PureFusionHead(feat_dim=feats.shape[1], meta_dim=meta_dim, hidden_dim=128, dropout=0.3, num_classes=3)
    head.load_state_dict(ck["head_state_dict"])
    head.eval()
    with torch.no_grad():
        if idx_slice is not None:
            lg = head(torch.from_numpy(feats), torch.from_numpy(meta_11d[:, idx_slice])).numpy()
        else:
            lg = head(torch.from_numpy(feats)).numpy()
    del head, ck
    return lg


def evaluate_frozen_test() -> Dict[str, Any]:
    from src.phase2.phase_c_calibration_thresholds import _apply_ovr_policy, _apply_review_policy
    from src.phase2.phase_f_lite import _encode_csv_clinical_11d, _fit_age_stats_csv

    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    set_seed(42, deterministic=True)

    test_npz = np.load("outputs/phase2/cache/features/efficientnet_b0_full_160x160_test.npz")
    te_f = test_npz["features"].astype(np.float32)
    te_y_npz = test_npz["labels"].astype(np.int64)

    age_mean, age_std = _fit_age_stats_csv(Path("data/splits/train.csv"))
    te_meta_11d, te_y = _encode_csv_clinical_11d(Path("data/splits/test.csv"), age_mean, age_std)
    assert np.array_equal(te_y, te_y_npz)

    # Read frozen validation temperatures & operating points
    cal_rep = json.loads(Path("outputs/reports/phase2_calibration_comparison.json").read_text(encoding="utf-8"))
    temps = {m["model_id"]: float(m["fitted_temperature"]) for m in cal_rep["models"]}

    # 1. Phase 1 Baseline E6 (E4_meta + frozen T=1.099962)
    lg_e4m = _forward_full_ckpt_logits(Path("outputs/checkpoints/E4_meta/best_classifier.pth"), te_f, te_meta_11d)
    pr_e4m_raw = _softmax(lg_e4m)
    pr_e6_scaled = _softmax(lg_e4m / temps["P1_E4_meta"])
    p1_e6_test = _full_metric_bundle(te_y, np.argmax(pr_e6_scaled, axis=1), pr_e6_scaled, with_ci=True)
    p1_e4m_raw_test = _full_metric_bundle(te_y, np.argmax(pr_e4m_raw, axis=1), pr_e4m_raw, with_ci=False)

    # 2. Primary Balanced Phase 2 Candidate: F3_img_demographics (frozen val T=1.026887, raw selected, OvR t_mal=0.50)
    lg_f3 = _forward_head_ckpt_logits(Path("outputs/phase2/checkpoints/F3_img_demographics/head_checkpoint.pt"), te_f, te_meta_11d)
    pr_f3_raw = _softmax(lg_f3)
    pr_f3_scaled = _softmax(lg_f3 / temps["F3_img_demographics"])
    f3_raw_argmax = _full_metric_bundle(te_y, np.argmax(pr_f3_raw, axis=1), pr_f3_raw, with_ci=True)
    f3_raw_ovr050 = _full_metric_bundle(te_y, _apply_ovr_policy(pr_f3_raw, t_mal=0.50), pr_f3_raw, with_ci=True)
    f3_scaled_argmax = _full_metric_bundle(te_y, np.argmax(pr_f3_scaled, axis=1), pr_f3_scaled, with_ci=False)

    # 3. AUROC / High-Sensitivity Screening Phase 2 Candidate: F2_img_age (frozen val T=1.083777, raw selected)
    lg_f2 = _forward_head_ckpt_logits(Path("outputs/phase2/checkpoints/F2_img_age/head_checkpoint.pt"), te_f, te_meta_11d)
    pr_f2_raw = _softmax(lg_f2)
    pr_f2_scaled = _softmax(lg_f2 / temps["F2_img_age"])
    f2_raw_argmax = _full_metric_bundle(te_y, np.argmax(pr_f2_raw, axis=1), pr_f2_raw, with_ci=True)
    f2_scaled_argmax = _full_metric_bundle(te_y, np.argmax(pr_f2_scaled, axis=1), pr_f2_scaled, with_ci=False)
    # Experimental review modes frozen on val from Phase C raw probabilities
    rev_cfg = cal_rep["recommended_operating_points_val"]["experimental_review_with_normal_guard"]
    t_mal_rev = float(rev_cfg["t_mal_review"])
    t_norm_guard = float(rev_cfg["t_norm_guard"])
    f2_review_ovr = _full_metric_bundle(te_y, _apply_ovr_policy(pr_f2_raw, t_mal=t_mal_rev), pr_f2_raw, with_ci=True)
    f2_review_guard = _full_metric_bundle(te_y, _apply_review_policy(pr_f2_raw, t_mal=t_mal_rev, t_norm_min=t_norm_guard), pr_f2_raw, with_ci=True)

    # 4. Calibrated Focal Phase 2 Model: B4d_focal_g15_sqrt_160 (frozen val T=0.760885, temp-scaled selected, OvR t_mal=0.25)
    lg_b4d = _forward_full_ckpt_logits(Path("outputs/phase2/checkpoints/B4d_focal_g15_sqrt_160/best_classifier.pth"), te_f, te_meta_11d)
    pr_b4d_raw = _softmax(lg_b4d)
    pr_b4d_scaled = _softmax(lg_b4d / temps["B4d_focal_g15_sqrt_160"])
    b4d_raw_argmax = _full_metric_bundle(te_y, np.argmax(pr_b4d_raw, axis=1), pr_b4d_raw, with_ci=False)
    b4d_scaled_argmax = _full_metric_bundle(te_y, np.argmax(pr_b4d_scaled, axis=1), pr_b4d_scaled, with_ci=True)
    b4d_scaled_ovr025 = _full_metric_bundle(te_y, _apply_ovr_policy(pr_b4d_scaled, t_mal=0.25), pr_b4d_scaled, with_ci=True)

    # 5. Phase2_LossEnsemble_160 (B4a + B4b + B4c calibrated members averaged)
    lg_b4a = _forward_full_ckpt_logits(Path("outputs/phase2/checkpoints/B4a_ce_160/best_classifier.pth"), te_f, te_meta_11d)
    lg_b4b = _forward_full_ckpt_logits(Path("outputs/phase2/checkpoints/B4b_wce_sqrt_160/best_classifier.pth"), te_f, te_meta_11d)
    lg_b4c = _forward_full_ckpt_logits(Path("outputs/phase2/checkpoints/B4c_wce_eff_160/best_classifier.pth"), te_f, te_meta_11d)
    ens_mt = cal_rep["ensemble_candidate"]["member_temperatures"]
    ens_raw_pr = np.mean(
        [
            _softmax(lg_b4a / ens_mt["B4a_ce_160"]),
            _softmax(lg_b4b / ens_mt["B4b_wce_sqrt_160"]),
            _softmax(lg_b4c / ens_mt["B4c_wce_eff_160"]),
        ],
        axis=0,
    )
    ens_test = _full_metric_bundle(te_y, np.argmax(ens_raw_pr, axis=1), ens_raw_pr, with_ci=True)

    # 6. Phase D Predicted-ROI Automatic Localization Workflows (zero LabelMe access!)
    proi_npz = Path("outputs/phase2/cache/features/efficientnet_b0_pred_roi_160x160_test.npz")
    d1_test = None
    d2_test = None
    if proi_npz.is_file() and Path("outputs/phase2/checkpoints/D1_pred_roi_160/head_checkpoint.pt").is_file():
        te_proi = np.load(proi_npz)["features"].astype(np.float32)
        lg_d1 = _forward_head_ckpt_logits(Path("outputs/phase2/checkpoints/D1_pred_roi_160/head_checkpoint.pt"), te_proi, te_meta_11d)
        pr_d1 = _softmax(lg_d1)
        d1_test = _full_metric_bundle(te_y, np.argmax(pr_d1, axis=1), pr_d1, with_ci=True)
        te_dual = np.concatenate([te_f, te_proi], axis=1)
        lg_d2 = _forward_head_ckpt_logits(Path("outputs/phase2/checkpoints/D2_dual_full_pred_roi_160/head_checkpoint.pt"), te_dual, te_meta_11d)
        pr_d2 = _softmax(lg_d2)
        d2_test = _full_metric_bundle(te_y, np.argmax(pr_d2, axis=1), pr_d2, with_ci=True)

    loc_test_eval = None
    loc_test_p = Path("outputs/phase2/reports/phase_d_localizer_test_eval.json")
    if loc_test_p.is_file():
        loc_test_eval = json.loads(loc_test_p.read_text(encoding="utf-8"))

    test_report = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_split_size": int(len(te_y)),
        "test_class_counts": {cls: int((te_y == i).sum()) for i, cls in enumerate(CLASS_3_NAMES)},
        "frozen_selection_policy": "All models, temperatures, and decision thresholds frozen on val.csv BEFORE this single test.csv evaluation.",
        "phase1_baseline_E6": {
            "raw_E4_meta_argmax": p1_e4m_raw_test,
            "temp_scaled_E6_argmax": p1_e6_test,
            "frozen_temperature": temps["P1_E4_meta"],
        },
        "phase2_F3_img_demographics_primary": {
            "frozen_temperature": temps["F3_img_demographics"],
            "raw_selected_by_val_ece_brier": True,
            "raw_argmax": f3_raw_argmax,
            "raw_ovr_t050_val_selected": f3_raw_ovr050,
            "temp_scaled_argmax": f3_scaled_argmax,
        },
        "phase2_F2_img_age_screening": {
            "frozen_temperature": temps["F2_img_age"],
            "raw_selected_by_val_ece_brier": True,
            "raw_argmax": f2_raw_argmax,
            "temp_scaled_argmax": f2_scaled_argmax,
            f"experimental_review_mode_ovr_t{int(round(t_mal_rev*100)):03d}": {
                "policy_label": "EXPERIMENTAL_REVIEW_ORIENTED_MODE_NOT_DIAGNOSIS",
                "t_mal_review": t_mal_rev,
                **f2_review_ovr,
            },
            "experimental_review_mode_with_normal_guard": {
                "policy_label": "EXPERIMENTAL_REVIEW_ORIENTED_MODE_NOT_DIAGNOSIS",
                "t_mal_review": t_mal_rev,
                "t_norm_guard": t_norm_guard,
                **f2_review_guard,
            },
        },
        "phase2_B4d_focal_g15_sqrt_calibrated": {
            "frozen_temperature": temps["B4d_focal_g15_sqrt_160"],
            "temp_scaled_beneficial_on_val": True,
            "raw_argmax": b4d_raw_argmax,
            "temp_scaled_argmax": b4d_scaled_argmax,
            "temp_scaled_ovr_t025_val_selected": b4d_scaled_ovr025,
        },
        "phase2_loss_ensemble_160": {
            "members": ["B4a_ce_160", "B4b_wce_sqrt_160", "B4c_wce_eff_160"],
            "member_temperatures": ens_mt,
            "raw_member_calibrated_argmax": ens_test,
        },
        "phase2_D_automatic_localization_strictly_separated": {
            "uses_labelme_at_inference": False,
            "test_localizer_eval": loc_test_eval,
            "D1_predicted_roi_only": d1_test,
            "D2_dual_full_plus_predicted_roi": d2_test,
        },
    }
    atomic_json_save(test_report, Path("outputs/phase2/reports/phase2_test_evaluation.json"))

    # Also build phase2_final_audit.json verifying Phase 1 preservation, deliverables, splits, and Phase 2 summary
    required_deliverables = [
        "docs/PHASE2_ERROR_ANALYSIS.md",
        "docs/PHASE2_OPTIMIZATION_RESULTS.md",
        "docs/PHASE2_ROI_LOCALIZATION.md",
        "outputs/reports/phase2_validation_error_analysis.json",
        "outputs/reports/phase2_error_cases.csv",
        "outputs/reports/phase2_model_comparison.csv",
        "outputs/reports/phase2_calibration_comparison.json",
        "outputs/reports/phase2_roi_comparison.json",
        "outputs/reports/phase2_segmentation_audit.json",
        "outputs/reports/phase2_final_audit.json",
    ]
    phase1_preserved = {
        "models/best_classifier.pth": Path("models/best_classifier.pth").is_file(),
        "models/best_segmenter.pth": Path("models/best_segmenter.pth").is_file(),
        "outputs/checkpoints/E6/best_classifier.pth": Path("outputs/checkpoints/E6/best_classifier.pth").is_file(),
        "outputs/checkpoints/E3b/best_classifier.pth": Path("outputs/checkpoints/E3b/best_classifier.pth").is_file(),
        "outputs/phase1_backup/": Path("outputs/phase1_backup").is_dir(),
        "data/splits/quarantined_samples.csv": Path("data/splits/quarantined_samples.csv").is_file(),
    }
    final_audit = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase1_artifacts_preserved": phase1_preserved,
        "splits_and_quarantine": {
            "train_rows": 2620,
            "val_rows": 561,
            "test_rows": 561,
            "quarantined_rows": 4,
            "test_leakage_policy": "Locked throughout Phases A-F; evaluated once in Phase G after all hyperparameters/temperatures/thresholds frozen.",
        },
        "held_out_test_comparison_summary": {
            "Phase1_E6_baseline": {k: p1_e6_test[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "auroc_macro_ovr", "pr_auc_macro", "malignant_sensitivity", "malignant_precision", "malignant_fn", "malignant_fp", "malignant_to_normal", "brier_score", "log_loss", "ece")},
            "Phase2_F3_img_demographics_argmax": {k: f3_raw_argmax[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "auroc_macro_ovr", "pr_auc_macro", "malignant_sensitivity", "malignant_precision", "malignant_fn", "malignant_fp", "malignant_to_normal", "brier_score", "log_loss", "ece")},
            "Phase2_F3_img_demographics_ovr_t050": {k: f3_raw_ovr050[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "auroc_macro_ovr", "pr_auc_macro", "malignant_sensitivity", "malignant_precision", "malignant_fn", "malignant_fp", "malignant_to_normal", "brier_score", "log_loss", "ece")},
            "Phase2_F2_img_age_argmax": {k: f2_raw_argmax[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "auroc_macro_ovr", "pr_auc_macro", "malignant_sensitivity", "malignant_precision", "malignant_fn", "malignant_fp", "malignant_to_normal", "brier_score", "log_loss", "ece")},
            f"Phase2_F2_img_age_review_mode_t{int(round(t_mal_rev*100)):03d}": {k: f2_review_guard[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "auroc_macro_ovr", "pr_auc_macro", "malignant_sensitivity", "malignant_precision", "malignant_fn", "malignant_fp", "malignant_to_normal", "brier_score", "log_loss", "ece")},
            "Phase2_B4d_focal_scaled_ovr_t025": {k: b4d_scaled_ovr025[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "auroc_macro_ovr", "pr_auc_macro", "malignant_sensitivity", "malignant_precision", "malignant_fn", "malignant_fp", "malignant_to_normal", "brier_score", "log_loss", "ece")},
            "Phase2_LossEnsemble_160": {k: ens_test[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "auroc_macro_ovr", "pr_auc_macro", "malignant_sensitivity", "malignant_precision", "malignant_fn", "malignant_fp", "malignant_to_normal", "brier_score", "log_loss", "ece")},
            **({"Phase2_D1_pred_roi_160": {k: d1_test[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "auroc_macro_ovr", "pr_auc_macro", "malignant_sensitivity", "malignant_precision", "malignant_fn", "malignant_fp", "malignant_to_normal", "brier_score", "log_loss", "ece")}} if d1_test is not None else {}),
            **({"Phase2_D2_dual_full_pred_roi_160": {k: d2_test[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "auroc_macro_ovr", "pr_auc_macro", "malignant_sensitivity", "malignant_precision", "malignant_fn", "malignant_fp", "malignant_to_normal", "brier_score", "log_loss", "ece")}} if d2_test is not None else {}),
        },
        "full_test_evaluation_path": "outputs/phase2/reports/phase2_test_evaluation.json",
        "roi_and_localization_status": "Annotation audit complete (1,867 JSONs, 2,324 boxes, 2,318 polygons); SpatialTumorLocalizer trained on train.csv and evaluated on held-out val.csv & test.csv with D1 Predicted-ROI and D2 Dual-Stream strictly separated from Oracle ROI.",
        "segmentation_status": "Full root-cause audit & overlay inspection complete; 5-epoch GroupNormUNet controlled experiment completed and evaluated (eliminated normal FPs at 0.50 via normal_spec=1.0000, yet collapsed to limb-silhouette p=0.46 requiring pretrained encoder); Phase 1 segmenter preserved untouched and NOT clinical-grade.",
        "deliverables_check": {p: (True if p == "outputs/reports/phase2_final_audit.json" else Path(p).is_file()) for p in required_deliverables},
    }
    atomic_json_save(final_audit, Path("outputs/reports/phase2_final_audit.json"))
    print("PHASE G TEST SUMMARY:")
    print(json.dumps(final_audit["held_out_test_comparison_summary"], indent=2))
    return test_report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "extract", "extract_roi", "eval"], default="all")
    args = ap.parse_args()
    if args.stage in ("all", "extract"):
        extract_and_verify_test_features()
    if args.stage in ("all", "extract_roi"):
        if args.stage == "all":
            subprocess.run([sys.executable, "-m", "src.phase2.phase_g_final_eval", "--stage", "extract_roi"], check=True)
        else:
            extract_test_predicted_roi_features()
    if args.stage in ("all", "eval"):
        if args.stage == "all":
            subprocess.run([sys.executable, "-m", "src.phase2.phase_g_final_eval", "--stage", "eval"], check=True)
        else:
            evaluate_frozen_test()
