"""Publication-quality evaluation and diagnostic plots for BoneGuard AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, auc, precision_recall_curve, roc_curve

from src.data.preprocessing import load_image_rgb
from src.explainability.gradcam import GRADCAM_DISCLAIMER, GradCAMResult


def _ensure_parent(output_path: Union[str, Path]) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _load_history_df(
    history: Union[str, Path, pd.DataFrame, Sequence[Dict[str, Any]], Dict[str, Sequence[Any]]],
) -> pd.DataFrame:
    """Normalize training history input into a DataFrame."""
    if isinstance(history, pd.DataFrame):
        df = history.copy()
    elif isinstance(history, (str, Path)):
        df = pd.read_csv(history)
    elif isinstance(history, dict):
        df = pd.DataFrame(history)
    else:
        df = pd.DataFrame(list(history))
    if "epoch" not in df.columns and len(df) > 0:
        df["epoch"] = np.arange(1, len(df) + 1)
    return df


def _load_rgb(image_or_path: Union[str, Path, np.ndarray]) -> np.ndarray:
    """Load an image path or ndarray as uint8 RGB ``(H, W, 3)``."""
    if isinstance(image_or_path, np.ndarray):
        arr = image_or_path
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if float(arr.max()) <= 1.0 else 1.0
            arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
        return arr
    rgb, _, _ = load_image_rgb(image_or_path)
    return rgb


def _pick_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def plot_loss_curves(
    history: Union[str, Path, pd.DataFrame, Sequence[Dict[str, Any]], Dict[str, Sequence[Any]]],
    output_path: Union[str, Path],
    title: str = "Training & Validation Loss",
) -> str:
    """Plot training and validation loss curves across epochs."""
    out = _ensure_parent(output_path)
    df = _load_history_df(history)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    if len(df) == 0:
        ax.text(0.5, 0.5, "No training history available", ha="center", va="center")
    else:
        epochs = df["epoch"]
        train_col = _pick_column(df, ("train_loss", "loss"))
        val_col = _pick_column(df, ("val_loss", "validation_loss"))
        if train_col:
            ax.plot(epochs, df[train_col], marker="o", linewidth=2, label="Train Loss")
        if val_col:
            ax.plot(epochs, df[val_col], marker="s", linewidth=2, label="Val Loss")
        if train_col or val_col:
            ax.legend(frameon=True)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.4)

    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def plot_accuracy_f1_curves(
    history: Union[str, Path, pd.DataFrame, Sequence[Dict[str, Any]], Dict[str, Sequence[Any]]],
    output_path: Union[str, Path],
    title: str = "Accuracy & Macro-F1 Curves",
) -> str:
    """Plot training/validation accuracy and macro-F1 curves across epochs."""
    out = _ensure_parent(output_path)
    df = _load_history_df(history)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    if len(df) == 0:
        ax.text(0.5, 0.5, "No training history available", ha="center", va="center")
    else:
        epochs = df["epoch"]
        plotted = False
        for col, label, marker in (
            (_pick_column(df, ("train_acc", "train_accuracy", "accuracy")), "Train Accuracy", "o"),
            (_pick_column(df, ("val_acc", "val_accuracy")), "Val Accuracy", "s"),
            (_pick_column(df, ("train_macro_f1", "train_f1")), "Train Macro-F1", "^"),
            (_pick_column(df, ("val_macro_f1", "val_f1")), "Val Macro-F1", "d"),
        ):
            if col:
                ax.plot(epochs, df[col], marker=marker, linewidth=2, label=label)
                plotted = True
        if plotted:
            ax.legend(frameon=True)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)

    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def plot_training_curves(
    history: Union[str, Path, pd.DataFrame, Sequence[Dict[str, Any]], Dict[str, Sequence[Any]]],
    output_path: Union[str, Path],
    title: str = "Training & Validation Curves",
) -> str:
    """Plot side-by-side loss curves and accuracy/F1 curves from training history."""
    out = _ensure_parent(output_path)
    df = _load_history_df(history)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    if len(df) == 0:
        for ax in axes:
            ax.text(0.5, 0.5, "No training history available", ha="center", va="center")
    else:
        epochs = df["epoch"]

        # Left panel: Loss
        ax_loss = axes[0]
        train_loss_col = _pick_column(df, ("train_loss", "loss"))
        val_loss_col = _pick_column(df, ("val_loss", "validation_loss"))
        if train_loss_col:
            ax_loss.plot(epochs, df[train_loss_col], marker="o", linewidth=2, label="Train Loss")
        if val_loss_col:
            ax_loss.plot(epochs, df[val_loss_col], marker="s", linewidth=2, label="Val Loss")
        if train_loss_col or val_loss_col:
            ax_loss.legend(frameon=True)
        ax_loss.set_title("Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, linestyle="--", alpha=0.4)

        # Right panel: Accuracy & F1
        ax_score = axes[1]
        plotted = False
        for col, label, marker in (
            (_pick_column(df, ("train_acc", "train_accuracy", "accuracy")), "Train Acc", "o"),
            (_pick_column(df, ("val_acc", "val_accuracy")), "Val Acc", "s"),
            (_pick_column(df, ("train_macro_f1", "train_f1")), "Train Macro-F1", "^"),
            (_pick_column(df, ("val_macro_f1", "val_f1")), "Val Macro-F1", "d"),
        ):
            if col:
                ax_score.plot(epochs, df[col], marker=marker, linewidth=2, label=label)
                plotted = True
        if plotted:
            ax_score.legend(frameon=True)
        ax_score.set_title("Accuracy & Macro-F1")
        ax_score.set_xlabel("Epoch")
        ax_score.set_ylabel("Score")
        ax_score.set_ylim(0.0, 1.05)
        ax_score.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def plot_confusion_matrix(
    cm: Union[np.ndarray, Sequence[Sequence[int]]],
    class_names: Sequence[str],
    output_path: Union[str, Path],
    normalize: bool = False,
    title: str = "Confusion Matrix",
) -> str:
    """Plot a confusion matrix heatmap with class counts (or row-normalized proportions)."""
    out = _ensure_parent(output_path)
    cm_arr = np.asarray(cm, dtype=np.float64)

    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        plot_arr = np.divide(cm_arr, np.where(row_sums == 0, 1.0, row_sums))
        fmt = ".2f"
        vmin, vmax = 0.0, 1.0
    else:
        plot_arr = cm_arr.astype(np.int64)
        fmt = "d"
        vmin, vmax = 0, None

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    sns.heatmap(
        plot_arr,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        vmin=vmin,
        vmax=vmax,
        square=True,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title + (" (Normalized)" if normalize else ""))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def plot_roc_curves(
    y_true: Sequence[int],
    y_prob: Sequence[Sequence[float]],
    class_names: Sequence[str],
    output_path: Union[str, Path],
    title: str = "Multi-Class ROC Curves (One-vs-Rest)",
) -> str:
    """Plot per-class OvR ROC curves and macro-average AUROC."""
    out = _ensure_parent(output_path)
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    prob_arr = np.asarray(y_prob, dtype=np.float64)
    if prob_arr.ndim == 1:
        prob_arr = np.stack([1.0 - prob_arr, prob_arr], axis=1)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    class_aucs: List[float] = []

    for c, name in enumerate(class_names):
        y_bin = (y_true_arr == c).astype(np.int64)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            ax.plot([], [], label=f"{name} (AUROC = N/A)")
            continue
        fpr, tpr, _ = roc_curve(y_bin, prob_arr[:, c])
        roc_auc = float(auc(fpr, tpr))
        class_aucs.append(roc_auc)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUROC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random (0.500)")
    if class_aucs:
        ax.set_title(f"{title}\nMacro OvR AUROC = {np.mean(class_aucs):.3f}")
    else:
        ax.set_title(title)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def plot_pr_curves(
    y_true: Sequence[int],
    y_prob: Sequence[Sequence[float]],
    class_names: Sequence[str],
    output_path: Union[str, Path],
    title: str = "Precision-Recall Curves",
) -> str:
    """Plot per-class Precision-Recall curves with Average Precision (PR-AUC)."""
    out = _ensure_parent(output_path)
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    prob_arr = np.asarray(y_prob, dtype=np.float64)
    if prob_arr.ndim == 1:
        prob_arr = np.stack([1.0 - prob_arr, prob_arr], axis=1)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    aps: List[float] = []

    for c, name in enumerate(class_names):
        y_bin = (y_true_arr == c).astype(np.int64)
        if y_bin.sum() == 0:
            ax.plot([], [], label=f"{name} (AP = N/A)")
            continue
        precision, recall, _ = precision_recall_curve(y_bin, prob_arr[:, c])
        ap = float(average_precision_score(y_bin, prob_arr[:, c]))
        aps.append(ap)
        ax.plot(recall, precision, linewidth=2, label=f"{name} (AP = {ap:.3f})")

    if aps:
        ax.set_title(f"{title}\nMacro PR-AUC = {np.mean(aps):.3f}")
    else:
        ax.set_title(title)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def plot_detection_grid(
    samples: Sequence[Dict[str, Any]],
    output_path: Union[str, Path],
    max_images: int = 8,
    cols: int = 4,
    title: str = "Tumor Detection Examples (Green=GT, Red=Pred)",
) -> str:
    """Render a grid of images with ground-truth and/or predicted bounding boxes."""
    out = _ensure_parent(output_path)
    items = list(samples)[:max_images]
    if not items:
        fig, ax = plt.subplots(figsize=(6, 3), dpi=150)
        ax.text(0.5, 0.5, "No detection samples provided", ha="center", va="center")
        ax.axis("off")
        ax.set_title(title)
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return str(out)

    cols = max(1, min(cols, len(items)))
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat[len(items) :]:
        ax.axis("off")

    for ax, sample in zip(axes_flat, items):
        img = _load_rgb(sample["image"])
        ax.imshow(img)

        gt_boxes = sample.get("gt_boxes") or []
        gt_labels = sample.get("gt_labels") or []
        for idx, box in enumerate(gt_boxes):
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
            rect = patches.Rectangle(
                (x1, y1),
                max(1.0, x2 - x1),
                max(1.0, y2 - y1),
                linewidth=2,
                edgecolor="lime",
                facecolor="none",
                linestyle="--",
            )
            ax.add_patch(rect)
            lbl = str(gt_labels[idx]) if idx < len(gt_labels) else "GT"
            ax.text(
                x1,
                max(0.0, y1 - 4.0),
                lbl,
                color="black",
                fontsize=7,
                bbox=dict(facecolor="lime", alpha=0.75, pad=1, edgecolor="none"),
            )

        pred_boxes = sample.get("pred_boxes", sample.get("boxes")) or []
        pred_labels = sample.get("pred_labels", sample.get("labels")) or []
        pred_scores = sample.get("pred_scores", sample.get("scores")) or []
        for idx, box in enumerate(pred_boxes):
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
            rect = patches.Rectangle(
                (x1, y1),
                max(1.0, x2 - x1),
                max(1.0, y2 - y1),
                linewidth=2,
                edgecolor="red",
                facecolor="none",
            )
            ax.add_patch(rect)
            lbl = str(pred_labels[idx]) if idx < len(pred_labels) else "Pred"
            if idx < len(pred_scores) and pred_scores[idx] is not None:
                lbl = f"{lbl} {float(pred_scores[idx]):.2f}"
            ax.text(
                x1,
                y2 + 10.0,
                lbl,
                color="white",
                fontsize=7,
                bbox=dict(facecolor="red", alpha=0.75, pad=1, edgecolor="none"),
            )

        sample_title = sample.get("title") or sample.get("image_id") or ""
        ax.set_title(str(sample_title), fontsize=9)
        ax.axis("off")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def _overlay_binary_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int],
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a binary mask onto an RGB image using a solid highlight color."""
    out = rgb.astype(np.float32).copy()
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m.squeeze()
    binary = (m >= 0.5) if np.issubdtype(m.dtype, np.floating) else (m > 0)
    if binary.shape[:2] != rgb.shape[:2]:
        try:
            import cv2

            binary = cv2.resize(
                binary.astype(np.uint8),
                (rgb.shape[1], rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
        except ImportError:
            from PIL import Image

            resized_mask = Image.fromarray(binary.astype(np.uint8) * 255).resize(
                (rgb.shape[1], rgb.shape[0]),
                resample=Image.Resampling.NEAREST,
            )
            binary = np.asarray(resized_mask) > 0
    col = np.asarray(color, dtype=np.float32).reshape(1, 3)
    out[binary] = (1.0 - alpha) * out[binary] + alpha * col
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def plot_segmentation_grid(
    samples: Sequence[Dict[str, Any]],
    output_path: Union[str, Path],
    max_images: int = 6,
    title: str = "Tumor Segmentation: Ground Truth vs Prediction",
) -> str:
    """Render a 3-column comparison grid: [Original | GT Mask | Predicted Mask]."""
    out = _ensure_parent(output_path)
    items = list(samples)[:max_images]
    if not items:
        fig, ax = plt.subplots(figsize=(6, 3), dpi=150)
        ax.text(0.5, 0.5, "No segmentation samples provided", ha="center", va="center")
        ax.axis("off")
        ax.set_title(title)
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return str(out)

    rows = len(items)
    fig, axes = plt.subplots(rows, 3, figsize=(11.5, 3.6 * rows), dpi=150)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_headers = ("Original Radiograph", "Ground Truth Overlay", "Prediction Overlay")
    for r, sample in enumerate(items):
        rgb = _load_rgb(sample["image"])
        gt_overlay = _overlay_binary_mask(rgb, sample["gt_mask"], color=(0, 220, 90))
        pred_overlay = _overlay_binary_mask(rgb, sample["pred_mask"], color=(255, 60, 60))

        panels = (rgb, gt_overlay, pred_overlay)
        sample_label = sample.get("title") or sample.get("image_id") or f"Sample {r + 1}"
        dice_val = sample.get("dice")
        pred_subtitle = f"Dice={float(dice_val):.3f}" if dice_val is not None else ""

        for c, panel in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(panel)
            ax.axis("off")
            if r == 0:
                ax.set_title(col_headers[c], fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(str(sample_label), fontsize=9)
            if c == 2 and pred_subtitle:
                ax.set_xlabel(pred_subtitle, fontsize=9)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def plot_gradcam_grid(
    samples: Sequence[Union[GradCAMResult, Dict[str, Any]]],
    output_path: Union[str, Path],
    max_images: int = 6,
    title: str = "Grad-CAM Model Sensitivity Visualization",
) -> str:
    """Render a 3-column Grad-CAM grid: [Original | Heatmap | Overlay]."""
    out = _ensure_parent(output_path)
    items = list(samples)[:max_images]
    if not items:
        fig, ax = plt.subplots(figsize=(6, 3), dpi=150)
        ax.text(0.5, 0.5, "No Grad-CAM samples provided", ha="center", va="center")
        ax.axis("off")
        ax.set_title(title)
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return str(out)

    rows = len(items)
    fig, axes = plt.subplots(rows, 3, figsize=(11.5, 3.7 * rows), dpi=150)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_headers = ("Original Radiograph", "Grad-CAM Heatmap", "Grad-CAM Overlay")
    for r, item in enumerate(items):
        if isinstance(item, GradCAMResult):
            orig = item.original_image
            heat = item.heatmap_image
            over = item.overlay_image
            pred_name = item.predicted_class_name or str(item.predicted_class_idx)
            row_title = f"Pred: {pred_name} ({item.confidence:.2f})"
        else:
            def _pick_panel(keys: Tuple[str, ...]) -> Any:
                for k in keys:
                    if k in item and item[k] is not None:
                        return item[k]
                raise KeyError(f"Expected one of {keys} in Grad-CAM sample dict, got {list(item.keys())}")

            orig = _load_rgb(_pick_panel(("original", "original_image", "image")))
            heat = _load_rgb(_pick_panel(("heatmap", "heatmap_image")))
            over = _load_rgb(_pick_panel(("overlay", "overlay_image")))
            row_title = str(item.get("title") or "")
            if not row_title and "predicted_class" in item:
                conf = item.get("confidence")
                conf_str = f" ({float(conf):.2f})" if conf is not None else ""
                true_cls = item.get("true_class")
                true_str = f" | True: {true_cls}" if true_cls is not None else ""
                row_title = f"Pred: {item['predicted_class']}{conf_str}{true_str}"

        for c, panel in enumerate((orig, heat, over)):
            ax = axes[r, c]
            ax.imshow(panel)
            ax.axis("off")
            if r == 0:
                ax.set_title(col_headers[c], fontsize=10, fontweight="bold")
            if c == 2 and row_title:
                ax.set_title(
                    f"{col_headers[c]}\n{row_title}" if r == 0 else row_title,
                    fontsize=9,
                )

    fig.suptitle(title, fontsize=12)
    fig.text(
        0.5,
        0.005,
        f"Note: {GRADCAM_DISCLAIMER}",
        ha="center",
        va="bottom",
        fontsize=8,
        style="italic",
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)
