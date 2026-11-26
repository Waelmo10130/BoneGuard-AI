"""Classification and segmentation evaluation metrics for BoneGuard AI."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss as sk_log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


def _normalize_label_array(
    values: Sequence[Any],
    class_names: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Optional[List[str]]]:
    """Convert integer or string label sequences into an integer numpy array."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        arr = arr.reshape(-1)

    if arr.size == 0:
        return arr.astype(np.int64), list(class_names) if class_names is not None else None

    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64), list(class_names) if class_names is not None else None

    # String or object labels
    str_vals = [str(v) for v in arr.tolist()]
    if class_names is not None:
        name_to_idx = {str(name): idx for idx, name in enumerate(class_names)}
        missing = sorted({v for v in str_vals if v not in name_to_idx})
        if missing:
            raise ValueError(f"Labels {missing} not found in class_names={list(class_names)}")
        return np.asarray([name_to_idx[v] for v in str_vals], dtype=np.int64), list(class_names)

    inferred = sorted(set(str_vals))
    name_to_idx = {name: idx for idx, name in enumerate(inferred)}
    return np.asarray([name_to_idx[v] for v in str_vals], dtype=np.int64), inferred


def _prepare_probabilities(y_prob: Optional[Sequence[Any]], num_classes: int) -> Optional[np.ndarray]:
    """Normalize probability predictions to float64 array of shape ``(N, num_classes)``."""
    if y_prob is None:
        return None
    prob = np.asarray(y_prob, dtype=np.float64)
    if prob.ndim == 1:
        if num_classes != 2:
            raise ValueError(
                f"1D probability array only valid for binary classification, got num_classes={num_classes}"
            )
        p1 = np.clip(prob, 0.0, 1.0)
        prob = np.stack([1.0 - p1, p1], axis=1)
    elif prob.ndim != 2 or prob.shape[1] != num_classes:
        raise ValueError(
            f"Expected y_prob of shape (N, {num_classes}), got {prob.shape}"
        )
    return prob


def compute_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Optional[Sequence[Any]] = None,
    y_prob: Optional[Sequence[Any]] = None,
    class_names: Optional[Sequence[str]] = None,
    malignant_class: Optional[Union[str, int]] = "Malignant",
) -> Dict[str, Any]:
    """Compute comprehensive multi-class/binary classification metrics.

    Includes accuracy, macro/weighted precision/recall/F1, OvR AUROC, PR-AUC,
    per-class sensitivity and specificity, confusion matrix, and explicit
    malignant-class sensitivity and false-negative count/rate.
    """
    y_true_arr, resolved_names = _normalize_label_array(y_true, class_names=class_names)

    prob_arr: Optional[np.ndarray] = None
    if y_prob is not None:
        raw_prob = np.asarray(y_prob, dtype=np.float64)
        inferred_classes = 2 if raw_prob.ndim == 1 else int(raw_prob.shape[1])
    else:
        inferred_classes = 0

    if y_pred is not None:
        y_pred_arr, resolved_names = _normalize_label_array(y_pred, class_names=resolved_names)
    elif y_prob is not None:
        raw_prob = np.asarray(y_prob, dtype=np.float64)
        if raw_prob.ndim == 1:
            y_pred_arr = (raw_prob >= 0.5).astype(np.int64)
        else:
            y_pred_arr = np.argmax(raw_prob, axis=1).astype(np.int64)
    else:
        raise ValueError("Either y_pred or y_prob must be provided.")

    if y_true_arr.shape[0] != y_pred_arr.shape[0]:
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_true_arr)} vs len(y_pred)={len(y_pred_arr)}"
        )

    if resolved_names is not None:
        num_classes = len(resolved_names)
        names_list = list(resolved_names)
    else:
        max_label = int(max(y_true_arr.max(initial=0), y_pred_arr.max(initial=0))) + 1
        num_classes = max(max_label, inferred_classes)
        names_list = [f"class_{i}" for i in range(num_classes)]

    prob_arr = _prepare_probabilities(y_prob, num_classes=num_classes)
    if prob_arr is not None and prob_arr.shape[0] != y_true_arr.shape[0]:
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_true_arr)} vs len(y_prob)={len(prob_arr)}"
        )

    n_samples = int(len(y_true_arr))
    labels = list(range(num_classes))

    if n_samples == 0:
        return {
            "num_samples": 0,
            "num_classes": num_classes,
            "class_names": names_list,
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "weighted_precision": None,
            "weighted_recall": None,
            "weighted_f1": None,
            "auroc_macro_ovr": None,
            "auroc_weighted_ovr": None,
            "pr_auc_macro": None,
            "brier_score": None,
            "log_loss": None,
            "expected_calibration_error": None,
            "confusion_matrix": [[0] * num_classes for _ in range(num_classes)],
            "per_class": {},
            "malignant_metrics": None,
            "malignant_sensitivity": None,
            "malignant_false_positives": None,
            "malignant_false_negatives": None,
            "malignant_false_negative_rate": None,
            "malignant_to_normal_errors": None,
        }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )

    per_class_auroc: List[Optional[float]] = [None] * num_classes
    per_class_pr_auc: List[Optional[float]] = [None] * num_classes
    auroc_macro: Optional[float] = None
    auroc_weighted: Optional[float] = None
    pr_auc_macro: Optional[float] = None

    if prob_arr is not None:
        valid_aurocs: List[float] = []
        valid_auroc_weights: List[int] = []
        valid_pr_aucs: List[float] = []

        for c in labels:
            y_bin = (y_true_arr == c).astype(np.int64)
            positives = int(y_bin.sum())
            negatives = int(n_samples - positives)
            if positives > 0 and negatives > 0:
                auc_c = float(roc_auc_score(y_bin, prob_arr[:, c]))
                per_class_auroc[c] = auc_c
                valid_aurocs.append(auc_c)
                valid_auroc_weights.append(positives)
            if positives > 0:
                ap_c = float(average_precision_score(y_bin, prob_arr[:, c]))
                per_class_pr_auc[c] = ap_c
                valid_pr_aucs.append(ap_c)

        if valid_aurocs:
            if len(valid_aurocs) == num_classes and num_classes > 2:
                auroc_macro = float(
                    roc_auc_score(
                        y_true_arr,
                        prob_arr,
                        labels=labels,
                        multi_class="ovr",
                        average="macro",
                    )
                )
                auroc_weighted = float(
                    roc_auc_score(
                        y_true_arr,
                        prob_arr,
                        labels=labels,
                        multi_class="ovr",
                        average="weighted",
                    )
                )
            elif num_classes == 2 and len(valid_aurocs) == 2:
                auroc_macro = float(roc_auc_score(y_true_arr, prob_arr[:, 1]))
                auroc_weighted = auroc_macro
            else:
                auroc_macro = float(np.mean(valid_aurocs))
                total_w = sum(valid_auroc_weights)
                auroc_weighted = (
                    float(np.average(valid_aurocs, weights=valid_auroc_weights))
                    if total_w > 0
                    else auroc_macro
                )

        if valid_pr_aucs:
            pr_auc_macro = float(np.mean(valid_pr_aucs))

    total_cm = int(cm.sum())
    per_class: Dict[str, Dict[str, Any]] = {}
    for c, name in enumerate(names_list):
        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        tn = int(total_cm - tp - fn - fp)
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else None
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
        fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else None
        per_class[name] = {
            "class_index": c,
            "support": int(per_support[c]),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "precision": float(per_p[c]),
            "recall": float(per_r[c]),
            "sensitivity": sensitivity,
            "specificity": specificity,
            "false_negative_rate": fnr,
            "f1": float(per_f1[c]),
            "auroc": per_class_auroc[c],
            "pr_auc": per_class_pr_auc[c],
        }

    malignant_idx: Optional[int] = None
    malignant_name: Optional[str] = None
    if isinstance(malignant_class, int):
        if 0 <= malignant_class < num_classes:
            malignant_idx = malignant_class
            malignant_name = names_list[malignant_idx]
    elif isinstance(malignant_class, str):
        lower_map = {n.lower(): (idx, n) for idx, n in enumerate(names_list)}
        if malignant_class.lower() in lower_map:
            malignant_idx, malignant_name = lower_map[malignant_class.lower()]

    malignant_metrics: Optional[Dict[str, Any]] = None
    malignant_sensitivity: Optional[float] = None
    malignant_false_positives: Optional[int] = None
    malignant_false_negatives: Optional[int] = None
    malignant_fnr: Optional[float] = None
    malignant_to_normal_errors: Optional[int] = None

    if malignant_idx is not None and malignant_name is not None:
        m_info = per_class[malignant_name]
        malignant_sensitivity = m_info["sensitivity"]
        malignant_false_positives = m_info["fp"]
        malignant_false_negatives = m_info["fn"]
        malignant_fnr = m_info["false_negative_rate"]
        normal_idx: Optional[int] = None
        for idx, n in enumerate(names_list):
            if n.lower() == "normal":
                normal_idx = idx
                break
        if normal_idx is not None:
            malignant_to_normal_errors = int(cm[malignant_idx, normal_idx])
        malignant_metrics = {
            "class_name": malignant_name,
            "class_index": malignant_idx,
            "support": m_info["support"],
            "true_positives": m_info["tp"],
            "false_negatives": m_info["fn"],
            "false_positives": m_info["fp"],
            "true_negatives": m_info["tn"],
            "sensitivity": m_info["sensitivity"],
            "specificity": m_info["specificity"],
            "false_negative_rate": m_info["false_negative_rate"],
            "malignant_to_normal_errors": malignant_to_normal_errors,
            "precision": m_info["precision"],
            "f1": m_info["f1"],
            "auroc": m_info["auroc"],
            "pr_auc": m_info["pr_auc"],
        }

    brier_score: Optional[float] = None
    log_loss_val: Optional[float] = None
    ece_val: Optional[float] = None
    if prob_arr is not None and n_samples > 0:
        row_sums = prob_arr.sum(axis=1, keepdims=True)
        norm_probs = np.where(row_sums > 0, prob_arr / np.maximum(row_sums, 1e-12), 1.0 / num_classes)
        norm_probs = np.clip(norm_probs, 1e-12, 1.0)
        y_onehot = np.eye(num_classes, dtype=np.float64)[y_true_arr]
        brier_score = float(np.mean(np.sum((norm_probs - y_onehot) ** 2, axis=1)))
        try:
            log_loss_val = float(sk_log_loss(y_true_arr, norm_probs, labels=labels))
        except ValueError:
            log_loss_val = None
        # 15-bin Expected Calibration Error (ECE) on top predicted probability
        conf = np.max(norm_probs, axis=1)
        preds_top = np.argmax(norm_probs, axis=1)
        correct = (preds_top == y_true_arr).astype(np.float64)
        ece_sum = 0.0
        bin_edges = np.linspace(0.0, 1.0, 16)
        for b_idx in range(15):
            lo, hi = bin_edges[b_idx], bin_edges[b_idx + 1]
            mask = (conf > lo) & (conf <= hi) if b_idx > 0 else (conf >= lo) & (conf <= hi)
            cnt = int(mask.sum())
            if cnt > 0:
                ece_sum += (cnt / n_samples) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
        ece_val = float(ece_sum)

    return {
        "num_samples": n_samples,
        "num_classes": num_classes,
        "class_names": names_list,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "auroc_macro_ovr": auroc_macro,
        "auroc_weighted_ovr": auroc_weighted,
        "pr_auc_macro": pr_auc_macro,
        "brier_score": brier_score,
        "log_loss": log_loss_val,
        "expected_calibration_error": ece_val,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "malignant_metrics": malignant_metrics,
        "malignant_sensitivity": malignant_sensitivity,
        "malignant_false_positives": malignant_false_positives,
        "malignant_false_negatives": malignant_false_negatives,
        "malignant_false_negative_rate": malignant_fnr,
        "malignant_to_normal_errors": malignant_to_normal_errors,
    }


def _to_binary_mask(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert probability, uint8, or boolean mask array to a 2D boolean mask."""
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D mask (or singleton channel 3D mask), got shape {arr.shape}")

    if arr.dtype == np.bool_:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return arr >= float(threshold)
    return arr > 0


def extract_mask_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel surface boundary from a 2D boolean mask safely.

    Uses ``border_value=0`` during 8-connected binary erosion so foreground regions
    touching the image border retain boundary pixels.
    """
    binary = np.asarray(mask, dtype=bool)
    if not np.any(binary):
        return np.zeros_like(binary, dtype=bool)
    structure = np.ones((3, 3), dtype=bool)
    eroded = ndimage.binary_erosion(binary, structure=structure, border_value=0)
    return np.logical_xor(binary, eroded)


def _min_surface_distances(
    points_a: np.ndarray,
    points_b: np.ndarray,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Compute exact minimum Euclidean distance from each point in A to set B using ``cdist``."""
    n_a = points_a.shape[0]
    n_b = points_b.shape[0]
    if n_a * n_b <= 4_000_000:
        return cdist(points_a, points_b, metric="euclidean").min(axis=1)

    mins = np.empty(n_a, dtype=np.float64)
    for start in range(0, n_a, chunk_size):
        end = min(start + chunk_size, n_a)
        mins[start:end] = cdist(points_a[start:end], points_b, metric="euclidean").min(axis=1)
    return mins


def compute_hd95(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
    spacing: Tuple[float, float] = (1.0, 1.0),
) -> Optional[float]:
    """Compute symmetric 95th-percentile Hausdorff Distance (HD95) in pixel/spacing units.

    Empty-mask handling:
    - Both ``pred_mask`` and ``gt_mask`` empty: returns ``0.0``.
    - Exactly one mask empty: HD95 is undefined/infinite, returns ``None``.
    """
    pred = _to_binary_mask(pred_mask, threshold=threshold)
    gt = _to_binary_mask(gt_mask, threshold=0.5)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred={pred.shape} vs gt={gt.shape}")

    pred_any = bool(np.any(pred))
    gt_any = bool(np.any(gt))
    if not pred_any and not gt_any:
        return 0.0
    if pred_any != gt_any:
        return None

    pred_boundary = extract_mask_boundary(pred)
    gt_boundary = extract_mask_boundary(gt)

    pred_pts = np.argwhere(pred_boundary).astype(np.float64)
    gt_pts = np.argwhere(gt_boundary).astype(np.float64)

    sy, sx = float(spacing[0]), float(spacing[1])
    pred_pts[:, 0] *= sy
    pred_pts[:, 1] *= sx
    gt_pts[:, 0] *= sy
    gt_pts[:, 1] *= sx

    d_pred_to_gt = _min_surface_distances(pred_pts, gt_pts)
    d_gt_to_pred = _min_surface_distances(gt_pts, pred_pts)
    all_distances = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    return float(np.percentile(all_distances, 95))


def compute_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
    spacing: Tuple[float, float] = (1.0, 1.0),
) -> Dict[str, Any]:
    """Compute Dice, IoU (Jaccard), pixel precision, pixel recall, and HD95 for one mask pair."""
    pred = _to_binary_mask(pred_mask, threshold=threshold)
    gt = _to_binary_mask(gt_mask, threshold=0.5)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred={pred.shape} vs gt={gt.shape}")

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())

    pred_empty = (tp + fp) == 0
    gt_empty = (tp + fn) == 0
    both_empty = pred_empty and gt_empty

    if both_empty:
        dice = 1.0
        iou = 1.0
        precision = 1.0
        recall = 1.0
    else:
        dice = float((2.0 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    hd95 = compute_hd95(pred, gt, threshold=0.5, spacing=spacing)

    return {
        "dice": dice,
        "iou": iou,
        "pixel_precision": precision,
        "pixel_recall": recall,
        "hd95": hd95,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "gt_empty": gt_empty,
        "pred_empty": pred_empty,
        "both_empty": both_empty,
    }


def compute_segmentation_dataset_metrics(
    pred_masks: Iterable[np.ndarray],
    gt_masks: Iterable[np.ndarray],
    threshold: float = 0.5,
    spacing: Tuple[float, float] = (1.0, 1.0),
) -> Dict[str, Any]:
    """Aggregate segmentation metrics over a dataset (all samples + positive-GT subset)."""
    per_sample: List[Dict[str, Any]] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    for pred_m, gt_m in zip(pred_masks, gt_masks):
        m = compute_segmentation_metrics(pred_m, gt_m, threshold=threshold, spacing=spacing)
        per_sample.append(m)
        total_tp += m["tp"]
        total_fp += m["fp"]
        total_fn += m["fn"]
        total_tn += m["tn"]

    n = len(per_sample)
    if n == 0:
        return {
            "num_samples": 0,
            "dice_mean": None,
            "iou_mean": None,
            "pixel_precision_mean": None,
            "pixel_recall_mean": None,
            "hd95_mean": None,
            "hd95_median": None,
            "hd95_undefined_count": 0,
            "positive_gt_count": 0,
            "positive_gt_metrics": None,
            "micro_dice": None,
            "micro_iou": None,
        }

    def _mean(values: List[float]) -> Optional[float]:
        return float(np.mean(values)) if values else None

    def _std(values: List[float]) -> Optional[float]:
        return float(np.std(values)) if values else None

    hd95_vals = [m["hd95"] for m in per_sample if m["hd95"] is not None]
    hd95_undef = sum(1 for m in per_sample if m["hd95"] is None)

    pos_samples = [m for m in per_sample if not m["gt_empty"]]
    pos_hd95 = [m["hd95"] for m in pos_samples if m["hd95"] is not None]
    pos_metrics: Optional[Dict[str, Any]] = None
    if pos_samples:
        pos_metrics = {
            "num_samples": len(pos_samples),
            "dice_mean": _mean([m["dice"] for m in pos_samples]),
            "iou_mean": _mean([m["iou"] for m in pos_samples]),
            "pixel_precision_mean": _mean([m["pixel_precision"] for m in pos_samples]),
            "pixel_recall_mean": _mean([m["pixel_recall"] for m in pos_samples]),
            "hd95_mean": _mean(pos_hd95),
            "hd95_median": float(np.median(pos_hd95)) if pos_hd95 else None,
            "hd95_undefined_count": sum(1 for m in pos_samples if m["hd95"] is None),
        }

    micro_dice_den = 2 * total_tp + total_fp + total_fn
    micro_iou_den = total_tp + total_fp + total_fn

    return {
        "num_samples": n,
        "empty_gt_count": sum(1 for m in per_sample if m["gt_empty"]),
        "empty_pred_count": sum(1 for m in per_sample if m["pred_empty"]),
        "both_empty_count": sum(1 for m in per_sample if m["both_empty"]),
        "dice_mean": _mean([m["dice"] for m in per_sample]),
        "dice_std": _std([m["dice"] for m in per_sample]),
        "iou_mean": _mean([m["iou"] for m in per_sample]),
        "iou_std": _std([m["iou"] for m in per_sample]),
        "pixel_precision_mean": _mean([m["pixel_precision"] for m in per_sample]),
        "pixel_recall_mean": _mean([m["pixel_recall"] for m in per_sample]),
        "hd95_mean": _mean(hd95_vals),
        "hd95_median": float(np.median(hd95_vals)) if hd95_vals else None,
        "hd95_undefined_count": hd95_undef,
        "micro_dice": float((2.0 * total_tp) / micro_dice_den) if micro_dice_den > 0 else 1.0,
        "micro_iou": float(total_tp / micro_iou_den) if micro_iou_den > 0 else 1.0,
        "positive_gt_count": len(pos_samples),
        "positive_gt_metrics": pos_metrics,
    }
