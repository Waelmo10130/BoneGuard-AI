"""Evaluation script and CLI for BoneGuard AI radiograph classification."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.classification.fusion import MetadataEncoder
from src.classification.model import load_classifier_from_checkpoint
from src.classification.train import (
    CachedResizedClassificationDataset,
    _batch_meta_to_tensor,
    load_yaml_config,
    prepare_resized_cache,
    resolve_class_names,
)
from src.data.dataset import BTXRDClassificationDataset
from src.data.preprocessing import DEFAULT_IMAGE_SIZE, build_eval_transform
from src.utils.device import (
    amp_autocast,
    get_device,
    is_amp_supported,
    pin_memory_enabled,
    recommend_num_workers,
)
from src.utils.logging import get_logger

logger = get_logger("boneguard.classification.evaluate")


def _load_class_names(
    class_mapping_path: Path,
    checkpoint_payload: Dict[str, Any],
    task: str,
) -> List[str]:
    if "class_names" in checkpoint_payload and isinstance(checkpoint_payload["class_names"], list):
        return [str(c) for c in checkpoint_payload["class_names"]]
    if class_mapping_path.is_file():
        with open(class_mapping_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "class_names" in data:
            return [str(c) for c in data["class_names"]]
    return resolve_class_names(task)


@torch.no_grad()
def run_split_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool = False,
    max_steps: Optional[int] = None,
    tta: bool = False,
    return_logits: bool = False,
    metadata_encoder: Optional[MetadataEncoder] = None,
    temperature: float = 1.0,
) -> Tuple[Any, ...]:
    """Run deterministic inference on a DataLoader with optional horizontal-flip TTA & temperature."""
    model.eval()
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    all_logits: List[np.ndarray] = []
    all_meta: List[Dict[str, Any]] = []
    temp = float(max(0.05, float(temperature)))
    t0 = time.perf_counter()

    for step_idx, batch in enumerate(loader):
        if max_steps is not None and step_idx >= max_steps:
            break
        if len(batch) == 3:
            images, targets, meta = batch
        else:
            images, targets = batch
            meta = {}

        images = images.to(device, non_blocking=True)
        meta_tensor = (
            _batch_meta_to_tensor(meta, int(images.shape[0]), metadata_encoder, device)
            if (metadata_encoder is not None and meta)
            else None
        )
        with amp_autocast(device=device, enabled=amp_enabled):
            logits = model(images, metadata=meta_tensor) if meta_tensor is not None else model(images)
            scaled_logits = logits / temp
            probs = torch.softmax(scaled_logits, dim=1)
            if tta:
                flipped = torch.flip(images, dims=[-1])
                logits_flip = model(flipped, metadata=meta_tensor) if meta_tensor is not None else model(flipped)
                probs_flip = torch.softmax(logits_flip / temp, dim=1)
                probs = 0.5 * (probs + probs_flip)

        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        if return_logits:
            all_logits.append(logits.cpu().numpy())

        bs = int(images.shape[0])
        if meta:
            for i in range(bs):
                row_meta = {
                    k: (v[i].item() if hasattr(v[i], "item") else v[i])
                    for k, v in meta.items()
                }
                all_meta.append(row_meta)

    elapsed_sec = time.perf_counter() - t0
    y_true = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0,), dtype=np.int64)
    y_prob = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, 0), dtype=np.float64)
    y_pred = np.argmax(y_prob, axis=1) if y_prob.size > 0 else np.zeros((0,), dtype=np.int64)
    if return_logits:
        y_logits = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 0), dtype=np.float64)
        return y_true, y_pred, y_prob, all_meta, elapsed_sec, y_logits
    return y_true, y_pred, y_prob, all_meta, elapsed_sec


def _compute_distribution(values: np.ndarray, class_names: Sequence[str]) -> Dict[str, Any]:
    total = int(len(values))
    counts = np.bincount(values, minlength=len(class_names)) if total > 0 else np.zeros(len(class_names), dtype=int)
    return {
        class_names[i]: {
            "count": int(counts[i]),
            "proportion": round(float(counts[i] / max(1, total)), 6),
        }
        for i in range(len(class_names))
    }


def _compute_logits_stats(
    logits: np.ndarray,
    y_true: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    if logits.size == 0:
        return {"overall_per_channel": {}, "by_true_class": {}, "collapsed_logits_warning": False}

    overall: Dict[str, Dict[str, float]] = {}
    stds: List[float] = []
    for c, name in enumerate(class_names):
        col = logits[:, c]
        s = float(np.std(col))
        stds.append(s)
        overall[name] = {
            "mean": round(float(np.mean(col)), 6),
            "std": round(s, 6),
            "min": round(float(np.min(col)), 6),
            "max": round(float(np.max(col)), 6),
        }

    by_true: Dict[str, Dict[str, Any]] = {}
    for c, name in enumerate(class_names):
        mask = y_true == c
        if int(mask.sum()) == 0:
            continue
        sub = logits[mask]
        by_true[name] = {
            "count": int(mask.sum()),
            "channel_means": {
                class_names[j]: round(float(np.mean(sub[:, j])), 6) for j in range(len(class_names))
            },
            "channel_stds": {
                class_names[j]: round(float(np.std(sub[:, j])), 6) for j in range(len(class_names))
            },
        }

    return {
        "overall_per_channel": overall,
        "by_true_class": by_true,
        "collapsed_logits_warning": any(s < 1e-5 for s in stds),
    }


def save_sample_predictions_grid(
    meta_rows: List[Dict[str, Any]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    output_path: Union[str, Path],
    max_images: int = 12,
    cols: int = 4,
) -> Optional[str]:
    """Render a grid of sample radiographs labeled with true and predicted classes."""
    if not meta_rows or len(y_true) == 0:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.data.preprocessing import load_image_rgb, resize_image

    # Pick balanced indices across classes first
    selected: List[int] = []
    per_cls = max(1, max_images // max(1, len(class_names)))
    for c in range(len(class_names)):
        cls_idxs = np.where(y_true == c)[0].tolist()
        selected.extend(cls_idxs[:per_cls])
    if len(selected) < max_images:
        for i in range(len(y_true)):
            if i not in selected:
                selected.append(i)
            if len(selected) >= max_images:
                break
    selected = selected[:max_images]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = max(1, min(cols, len(selected)))
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.8 * rows), dpi=140)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat[len(selected) :]:
        ax.axis("off")

    for ax, idx in zip(axes_flat, selected):
        img_path = str(meta_rows[idx].get("image_path", ""))
        rgb, _, _ = load_image_rgb(img_path)
        thumb, _ = resize_image(rgb, target_size=(224, 224), keep_aspect_ratio=True)
        ax.imshow(thumb)
        t_lbl = class_names[int(y_true[idx])]
        p_idx = int(y_pred[idx])
        p_lbl = class_names[p_idx] if p_idx < len(class_names) else str(p_idx)
        conf = float(y_prob[idx, p_idx]) if y_prob.size > 0 else 0.0
        correct = int(y_true[idx]) == p_idx
        img_id = meta_rows[idx].get("image_id", f"#{idx}")
        ax.set_title(
            f"{img_id}\nTrue: {t_lbl} | Pred: {p_lbl} ({conf:.2f})",
            fontsize=8.5,
            color="#1b7f3a" if correct else "#b3261e",
        )
        ax.axis("off")

    fig.suptitle("Classification Sample Predictions (True vs Predicted)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def calibrate_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    malignant_class: str = "Malignant",
    min_malignant_recall: float = 0.80,
) -> Dict[str, Any]:
    """Calibrate Malignant probability threshold prioritizing Malignant Recall, PR-AUC, and Macro F1."""
    from src.evaluation.metrics import compute_classification_metrics

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    prob_arr = np.asarray(y_prob, dtype=np.float64)
    names = list(class_names)
    baseline = compute_classification_metrics(
        y_true=y_true_arr, y_prob=prob_arr, class_names=names, malignant_class=malignant_class
    )

    if prob_arr.size == 0 or malignant_class not in names:
        return {
            "malignant_threshold": None,
            "min_malignant_recall_target": float(min_malignant_recall),
            "baseline_metrics": baseline,
            "calibrated_metrics": baseline,
        }

    mal_idx = names.index(malignant_class)
    non_mal_indices = [i for i in range(len(names)) if i != mal_idx]
    best_meeting: Optional[Tuple[float, float, float, Dict[str, Any]]] = None
    best_fallback: Optional[Tuple[float, float, float, Dict[str, Any]]] = None

    for t in np.linspace(0.10, 0.70, 61):
        thresh = float(round(float(t), 4))
        preds = np.empty(len(y_true_arr), dtype=np.int64)
        for i in range(len(y_true_arr)):
            if prob_arr[i, mal_idx] >= thresh:
                preds[i] = mal_idx
            else:
                best_other = max(non_mal_indices, key=lambda c: float(prob_arr[i, c]))
                preds[i] = best_other

        m = compute_classification_metrics(
            y_true=y_true_arr,
            y_pred=preds,
            y_prob=prob_arr,
            class_names=names,
            malignant_class=malignant_class,
        )
        mal_rec = float(m.get("malignant_sensitivity") or 0.0)
        macro_f1 = float(m.get("macro_f1") or 0.0)
        pr_auc = float(m.get("pr_auc_macro") or 0.0)

        if mal_rec >= min_malignant_recall:
            score_tuple = (macro_f1, mal_rec, pr_auc)
            if best_meeting is None or score_tuple > best_meeting[:3]:
                best_meeting = (*score_tuple, {"threshold": thresh, "metrics": m})
        fb_tuple = (mal_rec, macro_f1, pr_auc)
        if best_fallback is None or fb_tuple > best_fallback[:3]:
            best_fallback = (*fb_tuple, {"threshold": thresh, "metrics": m})

    chosen = (best_meeting or best_fallback)[3]  # type: ignore[index]
    return {
        "malignant_threshold": chosen["threshold"],
        "min_malignant_recall_target": float(min_malignant_recall),
        "target_met": best_meeting is not None,
        "baseline_metrics": {
            "accuracy": baseline.get("accuracy"),
            "macro_f1": baseline.get("macro_f1"),
            "pr_auc_macro": baseline.get("pr_auc_macro"),
            "malignant_sensitivity": baseline.get("malignant_sensitivity"),
            "malignant_false_negatives": baseline.get("malignant_false_negatives"),
        },
        "calibrated_metrics": chosen["metrics"],
    }


def evaluate_classifier(
    checkpoint_path: Union[str, Path] = "models/best_classifier.pth",
    config_path: Union[str, Path] = "configs/classification.yaml",
    classifier_config_path: Union[str, Path] = "models/classifier_config.json",
    class_mapping_path: Union[str, Path] = "models/class_mapping.json",
    splits_dir: Optional[Union[str, Path]] = None,
    raw_dir: Optional[Union[str, Path]] = None,
    split: str = "test",
    batch_size: Optional[int] = None,
    device_name: Optional[str] = None,
    output_report_path: Optional[Union[str, Path]] = None,
    figures_dir: Optional[Union[str, Path]] = None,
    history_csv_path: Optional[Union[str, Path]] = None,
    max_eval_steps: Optional[int] = None,
    tta: Optional[bool] = None,
    cache_resized_dir: Optional[Union[str, Path]] = None,
    diagnostics_dir: Optional[Union[str, Path]] = None,
    do_calibrate_thresholds: Optional[bool] = None,
) -> Dict[str, Any]:
    """Evaluate a trained classifier checkpoint on val/test split and emit report + plots."""
    yaml_cfg: Dict[str, Any] = {}
    if Path(config_path).is_file():
        yaml_cfg = load_yaml_config(Path(config_path))

    data_cfg = yaml_cfg.get("data", {})
    eval_cfg = yaml_cfg.get("evaluation", {})
    out_cfg = yaml_cfg.get("outputs", {})

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Classifier checkpoint not found at '{ckpt_path}'. Train the model first."
        )

    device = get_device(device_name)
    model, payload = load_classifier_from_checkpoint(ckpt_path, device=device, strict=True)
    ckpt_cfg = payload.get("config", {}) if isinstance(payload, dict) else {}

    saved_cfg: Dict[str, Any] = {}
    if Path(classifier_config_path).is_file():
        with open(classifier_config_path, "r", encoding="utf-8") as fh:
            saved_cfg = json.load(fh)

    merged_cfg = {**ckpt_cfg, **saved_cfg}
    task = str(merged_cfg.get("task", data_cfg.get("task", "3class")))
    class_names = _load_class_names(Path(class_mapping_path), payload, task=task)

    raw_size = merged_cfg.get("image_size", data_cfg.get("image_size", list(DEFAULT_IMAGE_SIZE)))
    if isinstance(raw_size, (list, tuple)) and len(raw_size) == 2:
        image_size = (int(raw_size[0]), int(raw_size[1]))
    else:
        s = int(raw_size)
        image_size = (s, s)
    keep_aspect_ratio = bool(
        merged_cfg.get("keep_aspect_ratio", data_cfg.get("keep_aspect_ratio", False))
    )

    resolved_splits_dir = Path(splits_dir or data_cfg.get("splits_dir", "data/splits"))
    resolved_raw_dir = Path(raw_dir or data_cfg.get("raw_dir", "data/raw"))
    split_csv = resolved_splits_dir / f"{split}.csv"
    if not split_csv.is_file():
        raise FileNotFoundError(f"Split file not found: {split_csv}")

    eval_tf = build_eval_transform(image_size=image_size, keep_aspect_ratio=keep_aspect_ratio)
    roi_mode = str(merged_cfg.get("roi_mode", data_cfg.get("roi_mode", "none"))).strip().lower()
    roi_padding = float(merged_cfg.get("roi_padding", data_cfg.get("roi_padding", 0.25 if roi_mode == "oracle_roi" else 0.15)))
    resolved_cache_dir = cache_resized_dir if cache_resized_dir is not None else data_cfg.get("cache_resized_dir")
    cache_sub: Optional[Path] = None
    if roi_mode == "none" and resolved_cache_dir is not None and str(resolved_cache_dir).strip():
        cache_sub = prepare_resized_cache(
            split_csvs=[split_csv],
            raw_dir=resolved_raw_dir,
            cache_dir=Path(resolved_cache_dir),
            image_size=image_size,
            keep_aspect_ratio=keep_aspect_ratio,
        )

    if cache_sub is not None or roi_mode in ("box_crop", "oracle_roi"):
        dataset: Any = CachedResizedClassificationDataset(
            split_csv,
            cache_subdir=cache_sub,
            raw_dir=resolved_raw_dir,
            task=task,
            transform=eval_tf,
            return_metadata=True,
            roi_mode=roi_mode,
            roi_padding=roi_padding,
            is_train=False,
        )
    else:
        dataset = BTXRDClassificationDataset(
            split_csv,
            raw_dir=resolved_raw_dir,
            task=task,
            transform=eval_tf,
            return_metadata=True,
        )

    use_fusion = bool(merged_cfg.get("use_metadata_fusion", False))
    metadata_encoder: Optional[MetadataEncoder] = None
    if use_fusion:
        enc_cfg = merged_cfg.get("metadata_encoder") or {}
        metadata_encoder = MetadataEncoder.from_dict(enc_cfg)

    temperature = float(max(0.05, float(merged_cfg.get("temperature", 1.0))))
    bs = int(batch_size or eval_cfg.get("batch_size", 16))
    eval_ds: Any = dataset
    if max_eval_steps is not None and max_eval_steps > 0:
        max_samples = min(len(dataset), int(max_eval_steps) * bs)
        # Evenly spaced deterministic indices preserve class distribution across ordered splits
        indices = np.linspace(0, len(dataset) - 1, num=max_samples, dtype=int).tolist()
        eval_ds = torch.utils.data.Subset(dataset, indices)

    num_workers = recommend_num_workers(device=device)
    loader = DataLoader(
        eval_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory_enabled(device),
    )

    use_tta = bool(tta if tta is not None else eval_cfg.get("tta", merged_cfg.get("tta", True)))
    amp_enabled = is_amp_supported(device)
    y_true, y_pred, y_prob, meta_rows, elapsed_sec, y_logits = run_split_inference(
        model=model,
        loader=loader,
        device=device,
        amp_enabled=amp_enabled,
        max_steps=max_eval_steps,
        tta=use_tta,
        return_logits=True,
        metadata_encoder=metadata_encoder,
        temperature=temperature,
    )

    from src.evaluation.metrics import compute_classification_metrics

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=class_names,
        malignant_class="Malignant",
    )

    # Generate diagnostic plots
    fig_root = Path(figures_dir or out_cfg.get("figures_dir", "outputs/figures"))
    fig_root.mkdir(parents=True, exist_ok=True)
    generated_figures: Dict[str, str] = {}

    try:
        from src.evaluation.plots import (
            plot_confusion_matrix,
            plot_loss_curves,
            plot_pr_curves,
            plot_roc_curves,
            plot_training_curves,
        )
    except ImportError as exc:
        logger.warning("Skipping evaluation plots because plotting/cv2 dependencies are unavailable: %s", exc)
    else:
        cm_path = fig_root / f"classification_{split}_confusion_matrix.png"
        generated_figures["confusion_matrix"] = plot_confusion_matrix(
            metrics["confusion_matrix"],
            class_names=class_names,
            output_path=cm_path,
            normalize=False,
            title=f"Classification Confusion Matrix ({split.capitalize()})",
        )

        cm_norm_path = fig_root / f"classification_{split}_confusion_matrix_normalized.png"
        generated_figures["confusion_matrix_normalized"] = plot_confusion_matrix(
            metrics["confusion_matrix"],
            class_names=class_names,
            output_path=cm_norm_path,
            normalize=True,
            title=f"Classification Confusion Matrix ({split.capitalize()})",
        )

        if y_prob.size > 0 and len(np.unique(y_true)) >= 2:
            roc_path = fig_root / f"classification_{split}_roc_curves.png"
            generated_figures["roc_curves"] = plot_roc_curves(
                y_true=y_true,
                y_prob=y_prob,
                class_names=class_names,
                output_path=roc_path,
                title=f"Multi-Class ROC Curves ({split.capitalize()})",
            )

            pr_path = fig_root / f"classification_{split}_pr_curves.png"
            generated_figures["pr_curves"] = plot_pr_curves(
                y_true=y_true,
                y_prob=y_prob,
                class_names=class_names,
                output_path=pr_path,
                title=f"Precision-Recall Curves ({split.capitalize()})",
            )

        hist_path = Path(
            history_csv_path or out_cfg.get("training_history_path", "outputs/logs/training_history.csv")
        )
        if hist_path.is_file():
            curves_path = fig_root / "classification_training_curves.png"
            generated_figures["training_curves"] = plot_training_curves(
                history=hist_path,
                output_path=curves_path,
                title="Classification Training & Validation Curves",
            )
            loss_curves_path = fig_root / "classification_loss_curves.png"
            generated_figures["loss_curves"] = plot_loss_curves(
                history=hist_path,
                output_path=loss_curves_path,
                title="Classification Training & Validation Loss",
            )

    logits_stats = _compute_logits_stats(y_logits, y_true=y_true, class_names=class_names)
    true_dist = _compute_distribution(y_true, class_names=class_names)
    pred_dist = _compute_distribution(y_pred, class_names=class_names)
    collapsed_pred = sum(1 for v in pred_dist.values() if v["count"] > 0) <= 1 and len(y_pred) > 0

    per_class_fp_fn = {
        cname: {
            "false_positives": int(cinfo.get("fp", 0)),
            "false_negatives": int(cinfo.get("fn", 0)),
        }
        for cname, cinfo in (metrics.get("per_class") or {}).items()
    }
    mal_fp = (
        int((metrics.get("malignant_metrics") or {}).get("false_positives", 0))
        if metrics.get("malignant_metrics")
        else None
    )

    should_calibrate = (
        bool(do_calibrate_thresholds)
        if do_calibrate_thresholds is not None
        else bool(eval_cfg.get("calibrate_thresholds", False))
    )
    threshold_calibration: Optional[Dict[str, Any]] = None
    if should_calibrate and y_prob.size > 0:
        min_mal_rec = float(eval_cfg.get("min_malignant_recall", 0.80))
        threshold_calibration = calibrate_thresholds(
            y_true=y_true,
            y_prob=y_prob,
            class_names=class_names,
            malignant_class="Malignant",
            min_malignant_recall=min_mal_rec,
        )

    diagnostics_output: Optional[Dict[str, Any]] = None
    if diagnostics_dir is not None:
        diag_root = Path(diagnostics_dir)
        diag_root.mkdir(parents=True, exist_ok=True)
        sample_grid_path = save_sample_predictions_grid(
            meta_rows=meta_rows,
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob,
            class_names=class_names,
            output_path=diag_root / "sample_predictions_grid.png",
        )
        if sample_grid_path:
            generated_figures["sample_predictions_grid"] = sample_grid_path

        train_diag_file = Path(
            history_csv_path or out_cfg.get("training_history_path", "outputs/logs/training_history.csv")
        ).parent / "training_diagnostics.json"
        train_diag_data: Optional[Dict[str, Any]] = None
        if train_diag_file.is_file():
            with open(train_diag_file, "r", encoding="utf-8") as fh:
                train_diag_data = json.load(fh)

        diagnostics_output = {
            "split": split,
            "num_samples": int(len(y_true)),
            "true_class_distribution": true_dist,
            "prediction_distribution": pred_dist,
            "collapsed_to_single_class": collapsed_pred,
            "logits_stats": logits_stats,
            "per_class_metrics": metrics.get("per_class", {}),
            "per_class_fp_fn": per_class_fp_fn,
            "malignant_false_positives": mal_fp,
            "malignant_false_negatives": metrics.get("malignant_false_negatives"),
            "threshold_calibration": threshold_calibration,
            "confusion_matrix": metrics.get("confusion_matrix", []),
            "training_diagnostics": train_diag_data,
            "figures": generated_figures,
        }
        diag_json_path = diag_root / "diagnostics.json"
        with open(diag_json_path, "w", encoding="utf-8") as fh:
            json.dump(diagnostics_output, fh, indent=2)
        generated_figures["diagnostics_json"] = str(diag_json_path)

    report_path = Path(
        output_report_path
        or out_cfg.get("evaluation_report_path", "outputs/reports/evaluation_report.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)

    eval_mode_label = (
        "ORACLE_ROI — GROUND_TRUTH_ANNOTATIONS_AVAILABLE"
        if roi_mode in ("box_crop", "oracle_roi")
        else "REAL_FULL_IMAGE"
    )
    report = {
        "task": task,
        "split": split,
        "checkpoint_path": str(ckpt_path),
        "backbone": merged_cfg.get("backbone", model.backbone_name),
        "model_version": merged_cfg.get("model_version", "unknown"),
        "image_size": list(image_size),
        "keep_aspect_ratio": keep_aspect_ratio,
        "roi_mode": roi_mode,
        "evaluation_mode_label": eval_mode_label,
        "use_metadata_fusion": use_fusion,
        "temperature": temperature,
        "tta": use_tta,
        "device": str(device),
        "num_samples": int(len(y_true)),
        "evaluation_time_sec": round(elapsed_sec, 3),
        "avg_ms_per_image": round((elapsed_sec * 1000.0) / max(1, len(y_true)), 3),
        **metrics,
        "malignant_false_positives": mal_fp,
        "per_class_fp_fn": per_class_fp_fn,
        "threshold_calibration": threshold_calibration,
        "metrics": metrics,
        "logits_stats": logits_stats,
        "true_class_distribution": true_dist,
        "prediction_distribution": pred_dist,
        "collapsed_to_single_class": collapsed_pred,
        "figures": generated_figures,
        "meta_sample_count": len(meta_rows),
    }

    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    logger.info(
        "Evaluation complete (%s, n=%d): acc=%.4f macro_f1=%.4f mal_sens=%.4f mal_fn=%s auroc=%.4f | saved %s",
        split,
        report["num_samples"],
        metrics["accuracy"] or 0.0,
        metrics["macro_f1"] or 0.0,
        metrics["malignant_sensitivity"] or 0.0,
        metrics["malignant_false_negatives"],
        metrics["auroc_macro_ovr"] or 0.0,
        report_path,
    )
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate BoneGuard AI Radiograph Classifier")
    parser.add_argument("--config", type=str, default="configs/classification.yaml")
    parser.add_argument("--checkpoint", type=str, default="models/best_classifier.pth")
    parser.add_argument("--classifier-config", type=str, default="models/classifier_config.json")
    parser.add_argument("--class-mapping", type=str, default="models/class_mapping.json")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=str, default=None, help="Output JSON report path.")
    parser.add_argument("--figures-dir", type=str, default=None)
    parser.add_argument("--history-csv", type=str, default=None)
    parser.add_argument("--max-eval-steps", type=int, default=None, help="Cap evaluation batches (evenly spaced samples).")
    parser.add_argument("--cache-resized-dir", type=str, default=None, help="Pre-resized image cache directory.")
    parser.add_argument("--diagnostics-dir", type=str, default=None, help="Save diagnostic JSON and sample predictions grid.")
    parser.add_argument("--calibrate-thresholds", action="store_true", default=None, help="Run malignant threshold calibration.")
    tta_group = parser.add_mutually_exclusive_group()
    tta_group.add_argument("--tta", action="store_true", default=None, help="Enable horizontal-flip TTA.")
    tta_group.add_argument("--no-tta", action="store_true", help="Disable horizontal-flip TTA.")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    tta_override: Optional[bool] = False if args.no_tta else (True if args.tta else None)
    report = evaluate_classifier(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        classifier_config_path=args.classifier_config,
        class_mapping_path=args.class_mapping,
        splits_dir=args.splits_dir,
        raw_dir=args.raw_dir,
        split=args.split,
        batch_size=args.batch_size,
        device_name=args.device,
        output_report_path=args.output,
        figures_dir=args.figures_dir,
        history_csv_path=args.history_csv,
        max_eval_steps=args.max_eval_steps,
        tta=tta_override,
        cache_resized_dir=args.cache_resized_dir,
        diagnostics_dir=args.diagnostics_dir,
        do_calibrate_thresholds=args.calibrate_thresholds,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
