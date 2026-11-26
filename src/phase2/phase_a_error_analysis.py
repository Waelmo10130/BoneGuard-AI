"""Phase A: Comprehensive Validation Error Analysis for BoneGuard AI (Phase 2).

Runs strictly on the validation split (561 images) without touching the held-out
test set and before any Phase 2 training runs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, auc, precision_recall_curve, roc_curve

from src.classification.fusion import MetadataEncoder
from src.classification.model import load_classifier_from_checkpoint
from src.data.annotations import CLASS_3_NAMES, CLASS_3_TO_IDX, extract_detection_boxes, parse_labelme_json
from src.data.preprocessing import load_image_rgb, preprocess_image
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.plots import plot_confusion_matrix, plot_pr_curves, plot_roc_curves
from src.explainability.gradcam import generate_gradcam_artifacts
from src.utils.resource_monitor import atomic_json_save, configure_cpu_environment


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _compute_image_quality_and_roi(
    df: pd.DataFrame,
    raw_dir: Path,
) -> pd.DataFrame:
    """Compute per-image dimensions, quality proxies, and GT ROI geometry on val split."""
    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        img_id = str(r["image_id"])
        img_path = raw_dir / str(r["image_rel_path"])
        file_bytes = img_path.stat().st_size if img_path.is_file() else 0
        rgb, (w, h), orig_mode = load_image_rgb(img_path, apply_exif=False)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Downsample if huge for deterministic fast sharpness/contrast stats
        max_side = max(w, h)
        if max_side > 512:
            scale = 512.0 / max_side
            small_gray = cv2.resize(
                gray,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            small_rgb = cv2.resize(
                rgb,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small_gray = gray
            small_rgb = rgb

        gf = small_gray.astype(np.float32) / 255.0
        mean_int = float(np.mean(gf))
        std_int = float(np.std(gf))
        p1, p50, p99 = np.percentile(gf, [1.0, 50.0, 99.0])
        dyn_range = float(p99 - p1)
        dark_frac = float(np.mean(gf <= 0.02))
        bright_frac = float(np.mean(gf >= 0.98))
        lap_var = float(cv2.Laplacian(small_gray, cv2.CV_64F).var())
        edges = cv2.Canny(small_gray, 50, 150)
        edge_density = float(np.mean(edges > 0))

        rf = small_rgb.astype(np.float32) / 255.0
        ch_diff = float(
            np.mean(
                (
                    np.abs(rf[:, :, 0] - rf[:, :, 1])
                    + np.abs(rf[:, :, 1] - rf[:, :, 2])
                    + np.abs(rf[:, :, 0] - rf[:, :, 2])
                )
                / 3.0
            )
        )

        # ROI stats from LabelMe JSON (for audit/error analysis only)
        ann_rel = r.get("annotation_rel_path")
        ann_path = raw_dir / str(ann_rel) if pd.notna(ann_rel) and str(ann_rel).strip() else None
        num_boxes = 0
        num_polys = 0
        roi_area_ratio = np.nan
        roi_cx_norm = np.nan
        roi_cy_norm = np.nan
        roi_aspect = np.nan
        roi_w_px = np.nan
        roi_h_px = np.nan
        if ann_path is not None and ann_path.is_file():
            ann = parse_labelme_json(ann_path)
            num_polys = len(ann.polygons)
            boxes = extract_detection_boxes(ann, prefer_rectangles=True)
            num_boxes = len(boxes)
            if boxes and w > 0 and h > 0:
                x1 = min(float(b["bbox_xyxy"][0]) for b in boxes)
                y1 = min(float(b["bbox_xyxy"][1]) for b in boxes)
                x2 = max(float(b["bbox_xyxy"][2]) for b in boxes)
                y2 = max(float(b["bbox_xyxy"][3]) for b in boxes)
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                roi_w_px = bw
                roi_h_px = bh
                roi_area_ratio = float((bw * bh) / float(w * h))
                roi_cx_norm = float(((x1 + x2) / 2.0) / float(w))
                roi_cy_norm = float(((y1 + y2) / 2.0) / float(h))
                roi_aspect = float(bw / max(1.0, bh))

        rows.append(
            {
                "image_id": img_id,
                "orig_width": int(w),
                "orig_height": int(h),
                "aspect_ratio": round(float(w / max(1, h)), 4),
                "pixel_area": int(w * h),
                "file_size_kb": round(file_bytes / 1024.0, 2),
                "orig_mode": orig_mode,
                "intensity_mean": round(mean_int, 4),
                "intensity_std": round(std_int, 4),
                "dynamic_range_p99_p1": round(dyn_range, 4),
                "median_intensity": round(float(p50), 4),
                "dark_clip_frac": round(dark_frac, 4),
                "bright_clip_frac": round(bright_frac, 4),
                "laplacian_var": round(lap_var, 2),
                "edge_density": round(edge_density, 4),
                "rgb_channel_diff": round(ch_diff, 5),
                "num_gt_boxes": int(num_boxes),
                "num_gt_polygons": int(num_polys),
                "roi_w_px": round(float(roi_w_px), 1) if np.isfinite(roi_w_px) else np.nan,
                "roi_h_px": round(float(roi_h_px), 1) if np.isfinite(roi_h_px) else np.nan,
                "roi_area_ratio": round(float(roi_area_ratio), 5) if np.isfinite(roi_area_ratio) else np.nan,
                "roi_cx_norm": round(float(roi_cx_norm), 4) if np.isfinite(roi_cx_norm) else np.nan,
                "roi_cy_norm": round(float(roi_cy_norm), 4) if np.isfinite(roi_cy_norm) else np.nan,
                "roi_aspect": round(float(roi_aspect), 3) if np.isfinite(roi_aspect) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _plot_reliability_diagram(
    models_probs: Dict[str, Tuple[np.ndarray, np.ndarray]],
    output_path: Path,
    n_bins: int = 10,
) -> str:
    """Plot top-label reliability diagram and per-class Malignant reliability."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Panel 1: Top-1 confidence vs accuracy
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfectly calibrated")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for name, (y_true, y_prob) in models_probs.items():
        conf = np.max(y_prob, axis=1)
        preds = np.argmax(y_prob, axis=1)
        corr = (preds == y_true).astype(np.float64)
        bx, by = [], []
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
            if mask.sum() > 0:
                bx.append(float(conf[mask].mean()))
                by.append(float(corr[mask].mean()))
        ax.plot(bx, by, marker="o", linewidth=2, label=name)
    ax.set_title("Top-1 Confidence Reliability Diagram (Val)")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    # Panel 2: Malignant class (OvR) calibration
    ax2 = axes[1]
    ax2.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfectly calibrated")
    for name, (y_true, y_prob) in models_probs.items():
        mal_p = y_prob[:, 2]
        mal_y = (y_true == 2).astype(np.float64)
        bx, by = [], []
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            mask = (mal_p >= lo) & (mal_p <= hi) if b == 0 else (mal_p > lo) & (mal_p <= hi)
            if mask.sum() > 0:
                bx.append(float(mal_p[mask].mean()))
                by.append(float(mal_y[mask].mean()))
        ax2.plot(bx, by, marker="s", linewidth=2, label=name)
    ax2.set_title("Malignant Class OvR Calibration (Val)")
    ax2.set_xlabel("Mean Predicted P(Malignant)")
    ax2.set_ylabel("Empirical Malignant Fraction")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def _plot_confidence_distributions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
) -> str:
    """Plot prediction confidence distributions by correctness and true class."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    y_pred = np.argmax(y_prob, axis=1)
    max_conf = np.max(y_prob, axis=1)
    correct = y_pred == y_true

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    # Panel 1: Max predicted prob for correct vs incorrect
    ax = axes[0]
    bins = np.linspace(0.3, 1.0, 15)
    ax.hist(max_conf[correct], bins=bins, alpha=0.65, label=f"Correct (n={correct.sum()})", color="#2e7d32")
    ax.hist(max_conf[~correct], bins=bins, alpha=0.65, label=f"Incorrect (n={(~correct).sum()})", color="#c62828")
    ax.set_title("E6 Max-Class Confidence: Correct vs Incorrect (Val)")
    ax.set_xlabel("Max Predicted Probability")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: P(Malignant) distribution by true class
    ax2 = axes[1]
    mal_bins = np.linspace(0.0, 1.0, 21)
    colors = ["#1f77b4", "#ff7f0e", "#d62728"]
    for idx, cname in enumerate(CLASS_3_NAMES):
        vals = y_prob[y_true == idx, 2]
        ax2.hist(vals, bins=mal_bins, alpha=0.5, label=f"True {cname} (n={len(vals)})", color=colors[idx])
    ax2.set_title("E6 P(Malignant) Distribution by True Class (Val)")
    ax2.set_xlabel("P(Malignant)")
    ax2.set_ylabel("Count")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


class _BoundMetaWrapper(nn.Module):
    """Wraps MetadataFusionClassifier with fixed sample metadata for Grad-CAM."""

    def __init__(self, fusion_model: nn.Module, meta_tensor: torch.Tensor) -> None:
        super().__init__()
        self.fusion_model = fusion_model
        self.meta_tensor = meta_tensor

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.fusion_model.get_gradcam_target_layer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fusion_model(x, metadata=self.meta_tensor)


def _generate_phase_a_gradcams(
    cases_df: pd.DataFrame,
    raw_dir: Path,
    out_dir: Path,
    meta_encoder: MetadataEncoder,
) -> List[Dict[str, Any]]:
    """Generate Grad-CAM overlays for curated correct and incorrect E6 validation cases."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model, payload = load_classifier_from_checkpoint("models/best_classifier.pth", device="cpu", strict=True)
    cfg = payload.get("config", {})
    img_sz = tuple(int(v) for v in cfg.get("image_size", [160, 160]))

    # Curate representative cases
    curated: List[Tuple[str, pd.Series]] = []

    mal_to_norm = cases_df[(cases_df["true_class"] == "Malignant") & (cases_df["pred_class"] == "Normal")]
    for _, row in mal_to_norm.head(3).iterrows():
        curated.append(("FN_Malignant_to_Normal", row))

    mal_to_ben = cases_df[(cases_df["true_class"] == "Malignant") & (cases_df["pred_class"] == "Benign")]
    for _, row in mal_to_ben.sort_values("prob_Malignant", ascending=True).head(3).iterrows():
        curated.append(("FN_Malignant_to_Benign", row))

    norm_to_mal = cases_df[(cases_df["true_class"] == "Normal") & (cases_df["pred_class"] == "Malignant")]
    for _, row in norm_to_mal.sort_values("prob_Malignant", ascending=False).head(3).iterrows():
        curated.append(("FP_Normal_to_Malignant", row))

    mal_tp = cases_df[(cases_df["true_class"] == "Malignant") & (cases_df["pred_class"] == "Malignant")]
    for _, row in mal_tp.sort_values("prob_Malignant", ascending=False).head(2).iterrows():
        curated.append(("TP_Malignant", row))

    ben_tp = cases_df[(cases_df["true_class"] == "Benign") & (cases_df["pred_class"] == "Benign")]
    for _, row in ben_tp.sort_values("prob_Benign", ascending=False).head(2).iterrows():
        curated.append(("TP_Benign", row))

    norm_tp = cases_df[(cases_df["true_class"] == "Normal") & (cases_df["pred_class"] == "Normal")]
    for _, row in norm_tp.sort_values("prob_Normal", ascending=False).head(1).iterrows():
        curated.append(("TP_Normal", row))

    records: List[Dict[str, Any]] = []
    panel_items: List[Dict[str, Any]] = []

    for idx_case, (cat, row) in enumerate(curated):
        img_id = str(row["image_id"])
        img_path = raw_dir / str(row["image_rel_path"])
        rgb, (ow, oh), _ = load_image_rgb(img_path)
        tensor, t_meta = preprocess_image(rgb, image_size=img_sz, keep_aspect_ratio=False)
        meta_vec = meta_encoder.encode_batch([row.to_dict()])
        wrapped = _BoundMetaWrapper(model, meta_vec)

        pred_idx = CLASS_3_TO_IDX[str(row["pred_class"])]
        gcam_res = generate_gradcam_artifacts(
            model=wrapped,
            input_tensor=tensor,
            original_image=rgb,
            transform_meta=t_meta,
            target_class=pred_idx,
            class_names=list(CLASS_3_NAMES),
            architecture="efficientnet_b0",
            alpha=0.40,
            output_dir=out_dir,
            prefix=f"{idx_case:02d}_{cat}_{Path(img_id).stem}",
            save_outputs=True,
        )

        # Compute fraction of Grad-CAM energy inside GT box if available
        gt_boxes: List[List[float]] = []
        cam_inside_box_ratio: Optional[float] = None
        cam_peak_inside_box: Optional[bool] = None
        ann_rel = row.get("annotation_rel_path")
        if pd.notna(ann_rel) and str(ann_rel).strip():
            ann_p = raw_dir / str(ann_rel)
            if ann_p.is_file():
                ann = parse_labelme_json(ann_p)
                parsed_boxes = extract_detection_boxes(ann, prefer_rectangles=True)
                gt_boxes = [list(b["bbox_xyxy"]) for b in parsed_boxes]
                if gt_boxes:
                    box_mask = np.zeros((oh, ow), dtype=bool)
                    for x1, y1, x2, y2 in gt_boxes:
                        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
                        ix2, iy2 = min(ow, int(round(x2))), min(oh, int(round(y2)))
                        box_mask[iy1:iy2, ix1:ix2] = True
                    cam_sum = float(gcam_res.cam_map.sum())
                    if cam_sum > 1e-8:
                        cam_inside_box_ratio = round(float(gcam_res.cam_map[box_mask].sum() / cam_sum), 4)
                    py, px = np.unravel_index(int(np.argmax(gcam_res.cam_map)), gcam_res.cam_map.shape)
                    cam_peak_inside_box = bool(box_mask[py, px])

        rec = {
            "category": cat,
            "image_id": img_id,
            "true_class": str(row["true_class"]),
            "pred_class": str(row["pred_class"]),
            "primary_subtype": str(row["primary_subtype"]),
            "prob_Normal": round(float(row["prob_Normal"]), 4),
            "prob_Benign": round(float(row["prob_Benign"]), 4),
            "prob_Malignant": round(float(row["prob_Malignant"]), 4),
            "anatomical_region": str(row["anatomical_region"]),
            "view_type": str(row["view_type"]),
            "gt_boxes": gt_boxes,
            "cam_energy_inside_gt_box": cam_inside_box_ratio,
            "cam_peak_inside_gt_box": cam_peak_inside_box,
            "overlay_path": gcam_res.overlay_path,
        }
        records.append(rec)
        panel_items.append(
            {
                "category": cat,
                "image_id": img_id,
                "overlay": gcam_res.overlay_image,
                "gt_boxes": gt_boxes,
                "title": (
                    f"{cat}\n{img_id} ({row['anatomical_region']}, {row['view_type']})\n"
                    f"T:{row['true_class']} P:{row['pred_class']} "
                    f"(pM={row['prob_Malignant']:.2f})"
                ),
            }
        )

    # Save summary grid with GT boxes drawn in lime
    n = len(panel_items)
    ncols = 4
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.4 * nrows), squeeze=False, dpi=140)
    for idx, ax in enumerate(axes.flat):
        if idx >= n:
            ax.axis("off")
            continue
        item = panel_items[idx]
        ax.imshow(item["overlay"])
        for x1, y1, x2, y2 in item["gt_boxes"]:
            rect = patches.Rectangle((x1, y1), max(1.0, x2 - x1), max(1.0, y2 - y1), linewidth=2, edgecolor="lime", facecolor="none")
            ax.add_patch(rect)
        ax.set_title(item["title"], fontsize=8)
        ax.axis("off")
    fig.suptitle("Phase A: E6 Grad-CAM Examples (Green Box = Ground Truth Lesion)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    grid_path = out_dir / "phase_a_gradcam_grid.png"
    fig.savefig(grid_path, bbox_inches="tight")
    plt.close(fig)

    del model
    return records


def _subgroup_metrics(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for val, grp in df.groupby(col, dropna=False):
        key = str(val)
        n = int(len(grp))
        acc = float((grp["true_idx"] == grp["pred_idx"]).mean())
        mal_grp = grp[grp["true_idx"] == 2]
        non_mal_grp = grp[grp["true_idx"] != 2]
        mal_n = int(len(mal_grp))
        mal_rec = float((mal_grp["pred_idx"] == 2).mean()) if mal_n > 0 else None
        mal_fn = int((mal_grp["pred_idx"] != 2).sum()) if mal_n > 0 else 0
        mal_to_norm = int((mal_grp["pred_idx"] == 0).sum()) if mal_n > 0 else 0
        mal_fp = int((non_mal_grp["pred_idx"] == 2).sum())
        norm_grp = grp[grp["true_idx"] == 0]
        norm_to_mal = int((norm_grp["pred_idx"] == 2).sum()) if len(norm_grp) > 0 else 0
        out[key] = {
            "count": n,
            "class_counts": {
                "Normal": int((grp["true_idx"] == 0).sum()),
                "Benign": int((grp["true_idx"] == 1).sum()),
                "Malignant": mal_n,
            },
            "accuracy": round(acc, 4),
            "malignant_recall": round(mal_rec, 4) if mal_rec is not None else None,
            "malignant_fn": mal_fn,
            "malignant_to_normal": mal_to_norm,
            "malignant_fp": mal_fp,
            "normal_to_malignant": norm_to_mal,
        }
    return out


def _run_e6_feature_dominance_ablations(
    val_feats: np.ndarray,
    val_labels: np.ndarray,
    val_df: pd.DataFrame,
    meta_encoder: MetadataEncoder,
) -> Dict[str, Any]:
    """Zero-training validation ablations on E6: branch removal & permutation importance."""
    model, payload = load_classifier_from_checkpoint("models/best_classifier.pth", device="cpu", strict=True)
    temp = float(payload.get("config", {}).get("temperature", 1.1))
    model.eval()

    val_rows = val_df.to_dict(orient="records")
    val_meta = meta_encoder.encode_batch(val_rows).numpy().astype(np.float32)

    def _eval_pair(img_f: np.ndarray, meta_f: np.ndarray) -> Dict[str, Any]:
        with torch.no_grad():
            logits = model.forward_from_features(
                torch.from_numpy(img_f),
                metadata=torch.from_numpy(meta_f),
            )
            probs = torch.softmax(logits / temp, dim=1).numpy()
        m = compute_classification_metrics(
            y_true=val_labels,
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
            "malignant_recall": round(float(m["malignant_sensitivity"]), 4),
            "malignant_precision": round(float(m["per_class"]["Malignant"]["precision"]), 4),
            "malignant_fn": int(m["malignant_false_negatives"]),
            "malignant_fp": int(m["malignant_false_positives"]),
            "malignant_to_normal": int(m["malignant_to_normal_errors"]),
            "confusion_matrix": m["confusion_matrix"],
        }

    baseline_full = _eval_pair(val_feats, val_meta)

    # Neutralize metadata to missing/default vector (image-only forward pass through E6)
    neutral_meta = np.repeat(meta_encoder.encode_row(None)[None, :], len(val_labels), axis=0).astype(np.float32)
    e6_neutral_meta = _eval_pair(val_feats, neutral_meta)

    # Neutralize image features to mean train/val embedding (metadata-only forward pass through E6)
    mean_img = np.repeat(val_feats.mean(axis=0, keepdims=True), len(val_labels), axis=0).astype(np.float32)
    e6_mean_img_only_meta = _eval_pair(mean_img, val_meta)

    # Zero image features
    zero_img = np.zeros_like(val_feats, dtype=np.float32)
    e6_zero_img_only_meta = _eval_pair(zero_img, val_meta)

    # Group permutation importance on clinical_11d groups
    rng = np.random.default_rng(42)
    feature_groups = {
        "age (dims 0..1)": [0, 1],
        "gender (dims 2..4)": [2, 3, 4],
        "region (dims 5..7)": [5, 6, 7],
        "view (dims 8..10)": [8, 9, 10],
    }
    perm_results: Dict[str, Any] = {}
    for gname, cols in feature_groups.items():
        deltas_f1 = []
        deltas_bacc = []
        deltas_auroc = []
        deltas_mrec = []
        for _ in range(10):
            perm_meta = val_meta.copy()
            perm_idx = rng.permutation(len(val_meta))
            perm_meta[:, cols] = perm_meta[perm_idx][:, cols]
            pm = _eval_pair(val_feats, perm_meta)
            deltas_f1.append(baseline_full["macro_f1"] - pm["macro_f1"])
            deltas_bacc.append(baseline_full["balanced_accuracy"] - pm["balanced_accuracy"])
            deltas_auroc.append(baseline_full["auroc_macro_ovr"] - pm["auroc_macro_ovr"])
            deltas_mrec.append(baseline_full["malignant_recall"] - pm["malignant_recall"])
        perm_results[gname] = {
            "mean_drop_macro_f1": round(float(np.mean(deltas_f1)), 4),
            "mean_drop_balanced_accuracy": round(float(np.mean(deltas_bacc)), 4),
            "mean_drop_auroc": round(float(np.mean(deltas_auroc)), 4),
            "mean_drop_malignant_recall": round(float(np.mean(deltas_mrec)), 4),
        }

    del model
    return {
        "e6_full_image_plus_clinical11d": baseline_full,
        "e6_metadata_neutralized_to_missing": e6_neutral_meta,
        "e6_image_replaced_with_mean_embedding": e6_mean_img_only_meta,
        "e6_image_zeroed": e6_zero_img_only_meta,
        "clinical_11d_group_permutation_importance": perm_results,
    }


def run_phase_a_error_analysis() -> Dict[str, Any]:
    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    raw_dir = Path("data/raw")
    val_df = pd.read_csv("data/splits/val.csv")
    fig_dir = Path("outputs/phase2/figures/phase_a")
    cm_dir = fig_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    # 1. Retained classifiers validation confusion matrices & per-class FP/FN
    retained_ids = [
        "E1_loss_ce",
        "E1_loss_weighted_ce_sqrt",
        "E1_loss_effective_num",
        "E1_loss_focal_sqrt",
        "E2",
        "E3",
        "E3b",
        "E4",
        "E4_meta",
        "E5",
        "E6",
    ]
    retained_reports: Dict[str, Any] = {}
    val_probs_store: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for eid in retained_ids:
        ckpt_dir = Path("outputs/checkpoints") / eid
        res_file = ckpt_dir / "experiment_result.json"
        if not res_file.is_file():
            continue
        with open(res_file, "r", encoding="utf-8") as fh:
            res = json.load(fh)
        val_m = res.get("val_metrics") or {}
        cm = val_m.get("confusion_matrix")
        if cm:
            plot_confusion_matrix(
                cm,
                class_names=CLASS_3_NAMES,
                output_path=cm_dir / f"{eid}_val_cm.png",
                normalize=False,
                title=f"{eid} Validation CM",
            )
            plot_confusion_matrix(
                cm,
                class_names=CLASS_3_NAMES,
                output_path=cm_dir / f"{eid}_val_cm_norm.png",
                normalize=True,
                title=f"{eid} Validation CM",
            )

        # Load logits if available for ROC/PR/Calibration curves
        logits_path = Path(res.get("val_logits_path", ckpt_dir / "val_logits.npz"))
        if logits_path.is_file():
            npz = np.load(logits_path, allow_pickle=False)
            logits = npz["logits"]
            labels = npz["labels"]
            temp = float(res.get("temperature", 1.0))
            probs = torch.softmax(torch.from_numpy(logits) / temp, dim=1).numpy()
            val_probs_store[eid] = (labels, probs)

        per_cls = val_m.get("per_class") or {}
        fp_fn = {
            cname: {
                "support": int(cinfo.get("support", 0)),
                "tp": int(cinfo.get("tp", 0)),
                "fp": int(cinfo.get("fp", 0)),
                "fn": int(cinfo.get("fn", 0)),
                "tn": int(cinfo.get("tn", 0)),
                "precision": round(float(cinfo.get("precision", 0.0)), 4),
                "recall": round(float(cinfo.get("recall", 0.0)), 4),
                "f1": round(float(cinfo.get("f1", 0.0)), 4),
                "auroc": round(float(cinfo.get("auroc", 0.0)), 4) if cinfo.get("auroc") is not None else None,
                "pr_auc": round(float(cinfo.get("pr_auc", 0.0)), 4) if cinfo.get("pr_auc") is not None else None,
            }
            for cname, cinfo in per_cls.items()
        }
        retained_reports[eid] = {
            "description": res.get("description"),
            "backbone": res.get("backbone"),
            "input_mode": res.get("input_mode"),
            "use_metadata_fusion": res.get("use_metadata_fusion"),
            "temperature": res.get("temperature", 1.0),
            "accuracy": round(float(val_m.get("accuracy", 0.0)), 4),
            "balanced_accuracy": round(float(val_m.get("balanced_accuracy", 0.0)), 4),
            "macro_f1": round(float(val_m.get("macro_f1", 0.0)), 4),
            "auroc_macro_ovr": round(float(val_m.get("auroc_macro_ovr", 0.0)), 4),
            "pr_auc_macro": round(float(val_m.get("pr_auc_macro", 0.0)), 4),
            "malignant_recall": round(float(val_m.get("malignant_sensitivity", 0.0)), 4),
            "malignant_fn": int(val_m.get("malignant_false_negatives", 0)),
            "malignant_fp": int(val_m.get("malignant_false_positives", 0)),
            "malignant_to_normal": int(val_m.get("malignant_to_normal_errors", 0)),
            "brier_score": round(float(val_m.get("brier_score", 0.0)), 4),
            "log_loss": round(float(val_m.get("log_loss", 0.0)), 4),
            "ece": round(float(val_m.get("expected_calibration_error", 0.0)), 4),
            "confusion_matrix": cm,
            "per_class_fp_fn": fp_fn,
        }

    # Add E7 ensemble from experiment_registry.json if present
    with open("outputs/experiments/experiment_registry.json", "r", encoding="utf-8") as fh:
        reg = json.load(fh)
    for rec in reg:
        if rec.get("experiment_id") == "E7":
            val_m = rec["val_metrics"]
            plot_confusion_matrix(
                val_m["confusion_matrix"],
                class_names=CLASS_3_NAMES,
                output_path=cm_dir / "E7_val_cm.png",
                normalize=False,
                title="E7 Validation CM",
            )
            if "E1_loss_effective_num" in val_probs_store and "E4_meta" in val_probs_store:
                y_e1, p_e1 = val_probs_store["E1_loss_effective_num"]
                _, p_e4m = val_probs_store["E4_meta"]
                val_probs_store["E7"] = (y_e1, 0.5 * p_e1 + 0.5 * p_e4m)
            retained_reports["E7"] = {
                "description": rec.get("description"),
                "backbone": rec.get("backbone"),
                "input_mode": rec.get("input_mode"),
                "use_metadata_fusion": rec.get("use_metadata_fusion"),
                "accuracy": round(float(val_m.get("accuracy", 0.0)), 4),
                "balanced_accuracy": round(float(val_m.get("balanced_accuracy", 0.0)), 4),
                "macro_f1": round(float(val_m.get("macro_f1", 0.0)), 4),
                "auroc_macro_ovr": round(float(val_m.get("auroc_macro_ovr", 0.0)), 4),
                "pr_auc_macro": round(float(val_m.get("pr_auc_macro", 0.0)), 4),
                "malignant_recall": round(float(val_m.get("malignant_sensitivity", 0.0)), 4),
                "malignant_fn": int(val_m.get("malignant_false_negatives", 0)),
                "malignant_fp": int(val_m.get("malignant_false_positives", 0)),
                "malignant_to_normal": int(val_m.get("malignant_to_normal_errors", 0)),
                "brier_score": round(float(val_m.get("brier_score", 0.0)), 4),
                "log_loss": round(float(val_m.get("log_loss", 0.0)), 4),
                "ece": round(float(val_m.get("expected_calibration_error", 0.0)), 4),
                "confusion_matrix": val_m.get("confusion_matrix"),
            }

    # Plot ROC, PR, Reliability, and Confidence Distributions
    for eid in ("E6", "E4", "E4_meta", "E1_loss_effective_num", "E3b", "E7"):
        if eid in val_probs_store:
            yt, yp = val_probs_store[eid]
            plot_roc_curves(yt, yp, CLASS_3_NAMES, fig_dir / f"{eid}_val_roc.png", title=f"{eid} Validation ROC Curves")
            plot_pr_curves(yt, yp, CLASS_3_NAMES, fig_dir / f"{eid}_val_pr.png", title=f"{eid} Validation PR Curves")

    rel_map = {}
    for label, key in [
        ("E4 (EffNet img-only)", "E4"),
        ("E4_meta (raw)", "E4_meta"),
        ("E6 (E4_meta T=1.10)", "E6"),
        ("E3b (Oracle ROI)", "E3b"),
        ("E7 (50/50 Ensemble)", "E7"),
    ]:
        if key in val_probs_store:
            rel_map[label] = val_probs_store[key]
    reliability_fig = _plot_reliability_diagram(rel_map, fig_dir / "val_reliability_diagrams.png")

    y_true_e6, y_prob_e6 = val_probs_store["E6"]
    conf_fig = _plot_confidence_distributions(y_true_e6, y_prob_e6, fig_dir / "E6_val_confidence_distributions.png")

    # 2. Build per-sample error cases DataFrame for E6 (+ E4 + E3b comparison)
    img_stats_df = _compute_image_quality_and_roi(val_df, raw_dir=raw_dir)
    cases_df = val_df.merge(img_stats_df, on="image_id", how="left")

    y_pred_e6 = np.argmax(y_prob_e6, axis=1)
    y_true_e4, y_prob_e4 = val_probs_store["E4"]
    y_pred_e4 = np.argmax(y_prob_e4, axis=1)
    y_true_e3b, y_prob_e3b = val_probs_store["E3b"]
    y_pred_e3b = np.argmax(y_prob_e3b, axis=1)

    cases_df["true_idx"] = y_true_e6
    cases_df["true_class"] = [CLASS_3_NAMES[i] for i in y_true_e6]
    cases_df["pred_idx"] = y_pred_e6
    cases_df["pred_class"] = [CLASS_3_NAMES[i] for i in y_pred_e6]
    cases_df["is_correct"] = cases_df["true_idx"] == cases_df["pred_idx"]
    cases_df["prob_Normal"] = np.round(y_prob_e6[:, 0], 6)
    cases_df["prob_Benign"] = np.round(y_prob_e6[:, 1], 6)
    cases_df["prob_Malignant"] = np.round(y_prob_e6[:, 2], 6)
    cases_df["pred_confidence"] = np.round(np.max(y_prob_e6, axis=1), 6)
    sorted_p = np.sort(y_prob_e6, axis=1)
    cases_df["top2_margin"] = np.round(sorted_p[:, -1] - sorted_p[:, -2], 6)
    cases_df["error_type"] = np.where(
        cases_df["is_correct"],
        "correct",
        cases_df["true_class"] + "_to_" + cases_df["pred_class"],
    )
    cases_df["e4_img_only_pred"] = [CLASS_3_NAMES[i] for i in y_pred_e4]
    cases_df["e4_img_only_prob_Malignant"] = np.round(y_prob_e4[:, 2], 6)
    cases_df["e3b_oracle_pred"] = [CLASS_3_NAMES[i] for i in y_pred_e3b]
    cases_df["e3b_oracle_prob_Malignant"] = np.round(y_prob_e3b[:, 2], 6)

    # Binned columns for subgroup analysis
    cases_df["age_bin"] = pd.cut(
        pd.to_numeric(cases_df["age"], errors="coerce"),
        bins=[-1, 18, 35, 55, 120],
        labels=["0-18", "19-35", "36-55", "56+"],
    ).astype(str)
    cases_df["max_dim_bin"] = pd.cut(
        np.maximum(cases_df["orig_width"], cases_df["orig_height"]),
        bins=[0, 500, 1000, 2000, 10000],
        labels=["<=500", "501-1000", "1001-2000", ">2000"],
    ).astype(str)
    cases_df["aspect_bin"] = pd.cut(
        cases_df["aspect_ratio"],
        bins=[0.0, 0.75, 1.05, 10.0],
        labels=["portrait(<0.75)", "near_square(0.75-1.05)", "landscape(>1.05)"],
    ).astype(str)
    cases_df["lap_var_bin"] = pd.qcut(
        cases_df["laplacian_var"],
        q=3,
        labels=["low_sharpness_q1", "med_sharpness_q2", "high_sharpness_q3"],
    ).astype(str)
    cases_df["contrast_std_bin"] = pd.qcut(
        cases_df["intensity_std"],
        q=3,
        labels=["low_contrast_q1", "med_contrast_q2", "high_contrast_q3"],
    ).astype(str)
    cases_df["roi_area_bin"] = pd.cut(
        cases_df["roi_area_ratio"].fillna(-1.0),
        bins=[-2.0, 0.0, 0.02, 0.08, 0.25, 1.1],
        labels=["no_roi(normal)", "tiny(<2%)", "small(2-8%)", "medium(8-25%)", "large(>25%)"],
    ).astype(str)

    # Save phase2_error_cases.csv (prioritize readable clinical & image columns)
    export_cols = [
        "image_id",
        "group_id",
        "true_class",
        "pred_class",
        "is_correct",
        "error_type",
        "prob_Normal",
        "prob_Benign",
        "prob_Malignant",
        "pred_confidence",
        "top2_margin",
        "e4_img_only_pred",
        "e4_img_only_prob_Malignant",
        "e3b_oracle_pred",
        "e3b_oracle_prob_Malignant",
        "primary_subtype",
        "anatomical_region",
        "anatomical_site",
        "view_type",
        "age",
        "age_bin",
        "gender",
        "center",
        "orig_width",
        "orig_height",
        "aspect_ratio",
        "file_size_kb",
        "intensity_mean",
        "intensity_std",
        "dynamic_range_p99_p1",
        "laplacian_var",
        "edge_density",
        "rgb_channel_diff",
        "num_gt_boxes",
        "roi_area_ratio",
        "roi_cx_norm",
        "roi_cy_norm",
        "roi_aspect",
        "image_rel_path",
    ]
    error_cases_csv = Path("outputs/reports/phase2_error_cases.csv")
    cases_df[export_cols].to_csv(error_cases_csv, index=False)

    # 3. Error deep-dives: Malignant FN, Malignant->Normal, Normal->Malignant FP
    mal_fn_df = cases_df[(cases_df["true_class"] == "Malignant") & (~cases_df["is_correct"])]
    mal_to_norm_df = cases_df[cases_df["error_type"] == "Malignant_to_Normal"]
    norm_to_mal_df = cases_df[cases_df["error_type"] == "Normal_to_Malignant"]
    ben_to_mal_df = cases_df[cases_df["error_type"] == "Benign_to_Malignant"]
    mal_tp_df = cases_df[(cases_df["true_class"] == "Malignant") & (cases_df["is_correct"])]

    def _summarize_subset(sub: pd.DataFrame) -> Dict[str, Any]:
        if len(sub) == 0:
            return {"count": 0}
        return {
            "count": int(len(sub)),
            "image_ids": sub["image_id"].tolist(),
            "mean_prob_Malignant": round(float(sub["prob_Malignant"].mean()), 4),
            "mean_prob_Benign": round(float(sub["prob_Benign"].mean()), 4),
            "mean_prob_Normal": round(float(sub["prob_Normal"].mean()), 4),
            "mean_age": round(float(pd.to_numeric(sub["age"], errors="coerce").mean()), 2),
            "gender_counts": sub["gender"].value_counts().to_dict(),
            "region_counts": sub["anatomical_region"].value_counts().to_dict(),
            "view_counts": sub["view_type"].value_counts().to_dict(),
            "center_counts": {str(k): int(v) for k, v in sub["center"].value_counts().to_dict().items()},
            "subtype_counts": sub["primary_subtype"].value_counts().to_dict(),
            "site_counts": sub["anatomical_site"].value_counts().to_dict(),
            "mean_orig_width": round(float(sub["orig_width"].mean()), 1),
            "mean_orig_height": round(float(sub["orig_height"].mean()), 1),
            "mean_intensity_std": round(float(sub["intensity_std"].mean()), 4),
            "mean_laplacian_var": round(float(sub["laplacian_var"].mean()), 2),
            "mean_roi_area_ratio": (
                round(float(sub["roi_area_ratio"].dropna().mean()), 5)
                if sub["roi_area_ratio"].notna().any()
                else None
            ),
            "e4_img_only_correct_count": int((sub["e4_img_only_pred"] == sub["true_class"]).sum()),
            "e3b_oracle_correct_count": int((sub["e3b_oracle_pred"] == sub["true_class"]).sum()),
        }

    # Confidence distribution summary
    conf_summary = {
        "correct": {
            "count": int(cases_df["is_correct"].sum()),
            "mean_conf": round(float(cases_df.loc[cases_df["is_correct"], "pred_confidence"].mean()), 4),
            "median_conf": round(float(cases_df.loc[cases_df["is_correct"], "pred_confidence"].median()), 4),
            "mean_margin": round(float(cases_df.loc[cases_df["is_correct"], "top2_margin"].mean()), 4),
        },
        "incorrect": {
            "count": int((~cases_df["is_correct"]).sum()),
            "mean_conf": round(float(cases_df.loc[~cases_df["is_correct"], "pred_confidence"].mean()), 4),
            "median_conf": round(float(cases_df.loc[~cases_df["is_correct"], "pred_confidence"].median()), 4),
            "mean_margin": round(float(cases_df.loc[~cases_df["is_correct"], "top2_margin"].mean()), 4),
        },
        "by_error_type_counts": cases_df["error_type"].value_counts().to_dict(),
    }

    # Subgroup breakdowns
    subgroups = {
        "anatomical_region": _subgroup_metrics(cases_df, "anatomical_region"),
        "view_type": _subgroup_metrics(cases_df, "view_type"),
        "age_bin": _subgroup_metrics(cases_df, "age_bin"),
        "gender": _subgroup_metrics(cases_df, "gender"),
        "center_audit_only": _subgroup_metrics(cases_df, "center"),
        "max_dim_bin": _subgroup_metrics(cases_df, "max_dim_bin"),
        "aspect_bin": _subgroup_metrics(cases_df, "aspect_bin"),
        "contrast_std_bin": _subgroup_metrics(cases_df, "contrast_std_bin"),
        "lap_var_bin": _subgroup_metrics(cases_df, "lap_var_bin"),
        "roi_area_bin": _subgroup_metrics(cases_df, "roi_area_bin"),
    }

    # Plot subgroup bar chart for report
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
    for ax, (col_key, title) in zip(
        axes.flat,
        [
            ("anatomical_region", "Error Breakdown by Anatomical Region"),
            ("view_type", "Error Breakdown by View Type"),
            ("age_bin", "Error Breakdown by Age Bin"),
            ("roi_area_bin", "Error Breakdown by GT ROI Area Ratio"),
        ],
    ):
        sg = subgroups[col_key]
        labels_sg = list(sg.keys())
        accs = [sg[k]["accuracy"] for k in labels_sg]
        mrecs = [sg[k]["malignant_recall"] if sg[k]["malignant_recall"] is not None else 0.0 for k in labels_sg]
        x = np.arange(len(labels_sg))
        w_bar = 0.35
        ax.bar(x - w_bar / 2, accs, w_bar, label="Accuracy", color="#3949ab")
        ax.bar(x + w_bar / 2, mrecs, w_bar, label="Malignant Recall", color="#d81b60")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k}\n(n={sg[k]['count']})" for k in labels_sg], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    subgroup_fig = fig_dir / "phase_a_subgroup_breakdown.png"
    fig.savefig(subgroup_fig, bbox_inches="tight")
    plt.close(fig)

    # 4. E6 Feature-Dominance & Branch Ablations on Validation Data (no training)
    eff_val_npz = np.load("data/cache/features/efficientnet_b0_full_160x160_val.npz", allow_pickle=False)
    eff_val_feats = eff_val_npz["features"].astype(np.float32)
    eff_val_labels = eff_val_npz["labels"].astype(np.int64)
    train_df = pd.read_csv("data/splits/train.csv")
    meta_enc_11d = MetadataEncoder.fit_from_dataframe(train_df, mode="clinical_11d")

    ablation_e6 = _run_e6_feature_dominance_ablations(
        val_feats=eff_val_feats,
        val_labels=eff_val_labels,
        val_df=val_df,
        meta_encoder=meta_enc_11d,
    )

    # Also summarize Phase 1 trained image-only vs image+meta comparisons & metadata-only shortcuts
    with open("outputs/reports/metadata_shortcut_audit.json", "r", encoding="utf-8") as fh:
        shortcut_audit = json.load(fh)

    trained_comparisons = {
        "mobilenet_image_only_E1": retained_reports.get("E1_loss_effective_num"),
        "mobilenet_plus_clinical11d_E2": retained_reports.get("E2"),
        "effnet_image_only_E4": retained_reports.get("E4"),
        "effnet_plus_clinical11d_E4_meta": retained_reports.get("E4_meta"),
        "effnet_plus_clinical11d_calibrated_E6": retained_reports.get("E6"),
        "oracle_roi_image_only_E3": retained_reports.get("E3"),
        "oracle_roi_plus_clinical11d_E3b": retained_reports.get("E3b"),
        "phase1_shortcut_audit_summary": shortcut_audit.get("experiments"),
    }

    # 5. Grad-CAM examples for correct and incorrect predictions
    gradcam_records = _generate_phase_a_gradcams(
        cases_df=cases_df,
        raw_dir=raw_dir,
        out_dir=Path("outputs/phase2/gradcam"),
        meta_encoder=meta_enc_11d,
    )

    # 6. Compile JSON report
    report = {
        "phase": "Phase 2 - Phase A Validation Error Analysis",
        "split": "val",
        "num_samples": int(len(cases_df)),
        "class_distribution": {k: int(v) for k, v in cases_df["true_class"].value_counts().to_dict().items()},
        "retained_classifiers_val_summary": retained_reports,
        "e6_error_deep_dive": {
            "malignant_fn_cases": _summarize_subset(mal_fn_df),
            "malignant_to_normal_cases": _summarize_subset(mal_to_norm_df),
            "normal_to_malignant_fp_cases": _summarize_subset(norm_to_mal_df),
            "benign_to_malignant_fp_cases": _summarize_subset(ben_to_mal_df),
            "malignant_tp_cases": _summarize_subset(mal_tp_df),
        },
        "confidence_distributions": conf_summary,
        "subgroup_error_analysis": subgroups,
        "e6_branch_ablation_and_dominance": ablation_e6,
        "image_only_vs_metadata_comparisons": trained_comparisons,
        "gradcam_examples": gradcam_records,
        "artifacts": {
            "error_cases_csv": str(error_cases_csv),
            "confusion_matrices_dir": str(cm_dir),
            "reliability_diagram": reliability_fig,
            "confidence_histogram": conf_fig,
            "subgroup_chart": str(subgroup_fig),
            "gradcam_grid": "outputs/phase2/gradcam/phase_a_gradcam_grid.png",
        },
    }
    out_json = Path("outputs/reports/phase2_validation_error_analysis.json")
    atomic_json_save(report, out_json)
    print(f"Phase A complete. Saved {out_json} and {error_cases_csv}")
    return report


if __name__ == "__main__":
    run_phase_a_error_analysis()
