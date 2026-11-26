"""Sequential low-RAM CPU experiment runner for BoneGuard AI classification."""

from __future__ import annotations

import csv
import gc
import json
import math
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.classification.feature_cache import (
    ensure_disk_image_cache,
    extract_and_cache_backbone_features,
)
from src.classification.fusion import MetadataEncoder, MetadataFusionClassifier
from src.classification.model import (
    GRADCAM_TARGET_LAYER_DOCS,
    BoneTumorClassifier,
    build_classifier,
)
from src.classification.roi import ORACLE_ROI_LABEL
from src.classification.train import (
    _build_loss,
    compute_smoothed_class_weights,
    load_yaml_config,
    train_classifier,
)
from src.data.annotations import CLASS_3_NAMES
from src.evaluation.metrics import compute_classification_metrics
from src.reliability.calibration import fit_temperature_scaling
from src.utils.device import get_device_info
from src.utils.logging import get_logger
from src.utils.reproducibility import get_reproducibility_state, set_seed
from src.utils.resource_monitor import (
    ResourceMonitor,
    atomic_json_save,
    atomic_torch_save,
    configure_cpu_environment,
)


def _load_feature_npz(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    data = np.load(npz_path, allow_pickle=False)
    feats = data["features"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    image_ids = [str(x) for x in data["image_ids"].tolist()]
    return feats, labels, image_ids


def _encode_metadata_for_split(
    split_csv: Path,
    encoder: MetadataEncoder,
) -> np.ndarray:
    df = pd.read_csv(split_csv)
    rows = df.to_dict(orient="records")
    return encoder.encode_batch(rows).numpy().astype(np.float32)


def _head_selection_score(metrics: Dict[str, Any]) -> float:
    bal_acc = float(metrics.get("balanced_accuracy") or 0.0)
    macro_f1 = float(metrics.get("macro_f1") or 0.0)
    mal_rec = float(metrics.get("malignant_sensitivity") or 0.0)
    auroc = float(metrics.get("auroc_macro_ovr") or 0.0)
    return 0.35 * bal_acc + 0.35 * macro_f1 + 0.20 * mal_rec + 0.10 * auroc


def train_frozen_head_experiment(
    exp_id: str,
    description: str,
    backbone_name: str,
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    val_feats: np.ndarray,
    val_labels: np.ndarray,
    output_dir: Path,
    class_names: Sequence[str] = CLASS_3_NAMES,
    image_size: Tuple[int, int] = (160, 160),
    roi_mode: str = "none",
    roi_padding: float = 0.25,
    use_metadata_fusion: bool = False,
    metadata_encoder: Optional[MetadataEncoder] = None,
    train_meta: Optional[np.ndarray] = None,
    val_meta: Optional[np.ndarray] = None,
    loss_type: str = "weighted_ce",
    class_weight_mode: str = "sqrt",
    effective_num_beta: float = 0.999,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.05,
    head_hidden_dim: int = 128,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    epochs: int = 40,
    patience: int = 10,
    seed: int = 42,
    pretrained: bool = True,
    resume_auto: bool = True,
    resource_monitor: Optional[ResourceMonitor] = None,
    logger: Any = None,
) -> Dict[str, Any]:
    """Train a lightweight head on disk-cached features and export a full end-to-end checkpoint."""
    set_seed(seed=seed, deterministic=True)
    device = torch.device("cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = output_dir / "best_classifier.pth"
    last_ckpt_path = output_dir / "last_classifier.pth"
    cfg_path = output_dir / "classifier_config.json"
    map_path = output_dir / "class_mapping.json"
    hist_path = output_dir / "training_history.csv"
    val_logits_path = output_dir / "val_logits.npz"

    if resume_auto and best_ckpt_path.is_file() and (output_dir / "experiment_result.json").is_file():
        with open(output_dir / "experiment_result.json", "r", encoding="utf-8") as fh:
            cached_res = json.load(fh)
        if cached_res.get("status") == "completed":
            if logger:
                logger.info("[%s] Found completed checkpoint & result; reusing (%s).", exp_id, best_ckpt_path)
            return cached_res

    num_classes = len(class_names)
    if use_metadata_fusion and metadata_encoder is not None:
        model: Any = MetadataFusionClassifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            metadata_dim=metadata_encoder.output_dim,
            pretrained=pretrained,
            dropout=dropout,
            backend="torchvision",
            metadata_hidden_dim=64,
            metadata_mode=metadata_encoder.mode,
        ).to(device)
        model.set_backbone_trainable(False)
        trainable_params = [
            p for m in (model.metadata_mlp, model.fusion_head) for p in m.parameters()
        ]
    else:
        model = build_classifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            backend="torchvision",
            head_hidden_dim=head_hidden_dim,
        ).to(device)
        model.set_backbone_trainable(False)
        trainable_params = [
            p for head in model.get_head_modules() for p in head.parameters()
        ]

    class_weights = compute_smoothed_class_weights(
        train_labels,
        num_classes=num_classes,
        mode=class_weight_mode if loss_type != "ce" else "none",
        beta=effective_num_beta,
    )
    criterion = _build_loss(
        loss_type=loss_type,
        class_weights=class_weights,
        focal_gamma=focal_gamma,
        label_smoothing=label_smoothing,
        device=device,
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)

    model_version = f"{backbone_name}-cpu-{exp_id}"
    eval_mode_label = (
        ORACLE_ROI_LABEL if roi_mode in ("oracle_roi", "box_crop") else "REAL_FULL_IMAGE"
    )
    saved_config = {
        "experiment_id": exp_id,
        "description": description,
        "backbone": model.backbone_name,
        "backend": model.backend,
        "task": "3class",
        "num_classes": num_classes,
        "class_names": list(class_names),
        "image_size": list(image_size),
        "keep_aspect_ratio": False,
        "roi_mode": roi_mode,
        "roi_padding": roi_padding,
        "evaluation_mode_label": eval_mode_label,
        "use_metadata_fusion": use_metadata_fusion,
        "metadata_mode": metadata_encoder.mode if metadata_encoder is not None else None,
        "metadata_dim": metadata_encoder.output_dim if metadata_encoder is not None else 0,
        "metadata_encoder": metadata_encoder.to_dict() if metadata_encoder is not None else None,
        "metadata_hidden_dim": 64 if use_metadata_fusion else 0,
        "head_hidden_dim": 0 if use_metadata_fusion else head_hidden_dim,
        "dropout": dropout,
        "pretrained_requested": pretrained,
        "pretrained_loaded": model.pretrained_loaded,
        "tta": False,
        "temperature": 1.0,
        "model_version": model_version,
        "gradcam_target_layer": GRADCAM_TARGET_LAYER_DOCS[model.backbone_name],
        "training": {
            "mode": "frozen_feature_cache",
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "loss_type": loss_type,
            "class_weight_mode": class_weight_mode,
            "effective_num_beta": effective_num_beta,
            "focal_gamma": focal_gamma,
            "label_smoothing": label_smoothing,
            "seed": seed,
        },
        "hardware": get_device_info(device).to_dict(),
    }
    atomic_json_save(saved_config, cfg_path)
    atomic_json_save(
        {
            "task": "3class",
            "class_names": list(class_names),
            "class_to_idx": {n: i for i, n in enumerate(class_names)},
            "idx_to_class": {str(i): n for i, n in enumerate(class_names)},
        },
        map_path,
    )

    if use_metadata_fusion and train_meta is not None and val_meta is not None:
        train_ds = TensorDataset(
            torch.from_numpy(train_feats),
            torch.from_numpy(train_meta),
            torch.from_numpy(train_labels),
        )
        val_ds = TensorDataset(
            torch.from_numpy(val_feats),
            torch.from_numpy(val_meta),
            torch.from_numpy(val_labels),
        )
    else:
        train_ds = TensorDataset(torch.from_numpy(train_feats), torch.from_numpy(train_labels))
        val_ds = TensorDataset(torch.from_numpy(val_feats), torch.from_numpy(val_labels))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    start_epoch = 1
    best_score = -math.inf
    best_epoch = 0
    best_metrics: Dict[str, Any] = {}
    best_val_logits: Optional[np.ndarray] = None
    epochs_no_improve = 0
    history_rows: List[Dict[str, Any]] = []
    global_step = 0

    if resume_auto and last_ckpt_path.is_file():
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        rng_states = ckpt.get("rng_states") or {}
        try:
            if "python" in rng_states:
                random.setstate(rng_states["python"])
            if "numpy" in rng_states:
                np.random.set_state(rng_states["numpy"])
            if "torch" in rng_states:
                torch.set_rng_state(rng_states["torch"])
        except Exception as exc:
            if logger:
                logger.warning("[%s] Failed to restore RNG state cleanly: %s", exp_id, exc)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", -math.inf))
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_metrics = dict(ckpt.get("best_metrics", {}))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history_rows = list(ckpt.get("history", []))
        global_step = int(ckpt.get("global_step", 0))

    def _build_last_head_payload(ep_num: int) -> Dict[str, Any]:
        return {
            "epoch": ep_num,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "epochs_no_improve": epochs_no_improve,
            "history": history_rows,
            "config": saved_config,
            "class_names": list(class_names),
            "rng_states": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            },
        }

    def _forward_head(batch_feats: torch.Tensor, batch_meta: Optional[torch.Tensor]) -> torch.Tensor:
        if use_metadata_fusion:
            return model.forward_from_features(batch_feats, metadata=batch_meta)
        if model.backbone_name == "resnet50":
            return model.backbone.fc(batch_feats)
        return model.backbone.classifier(batch_feats)

    t0 = time.perf_counter()
    stopped_reason: Optional[str] = None
    try:
        for epoch in range(start_epoch, epochs + 1):
            if resource_monitor is not None:
                chk = resource_monitor.check()
                if chk.should_stop:
                    stopped_reason = chk.reason
                    atomic_torch_save(_build_last_head_payload(max(0, epoch - 1)), last_ckpt_path)
                    break

            model.train()
            tr_loss = 0.0
            tr_n = 0
            for batch in train_loader:
                if use_metadata_fusion:
                    bf, bm, by = batch
                else:
                    bf, by = batch
                    bm = None
                optimizer.zero_grad(set_to_none=True)
                logits = _forward_head(bf, bm)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                bs = int(bf.shape[0])
                tr_loss += float(loss.item()) * bs
                tr_n += bs
                global_step += 1

            scheduler.step()

            model.eval()
            val_loss = 0.0
            val_n = 0
            logits_list: List[np.ndarray] = []
            with torch.no_grad():
                for batch in val_loader:
                    if use_metadata_fusion:
                        bf, bm, by = batch
                    else:
                        bf, by = batch
                        bm = None
                    logits = _forward_head(bf, bm)
                    loss = criterion(logits, by)
                    bs = int(bf.shape[0])
                    val_loss += float(loss.item()) * bs
                    val_n += bs
                    logits_list.append(logits.numpy())

            val_logits = np.concatenate(logits_list, axis=0)
            val_probs = torch.softmax(torch.from_numpy(val_logits), dim=1).numpy()
            val_metrics = compute_classification_metrics(
                y_true=val_labels,
                y_prob=val_probs,
                class_names=class_names,
                malignant_class="Malignant",
            )
            score = _head_selection_score(val_metrics)
            row = {
                "epoch": epoch,
                "train_loss": round(tr_loss / max(1, tr_n), 6),
                "val_loss": round(val_loss / max(1, val_n), 6),
                "val_accuracy": round(float(val_metrics["accuracy"] or 0.0), 6),
                "val_balanced_accuracy": round(float(val_metrics["balanced_accuracy"] or 0.0), 6),
                "val_macro_f1": round(float(val_metrics["macro_f1"] or 0.0), 6),
                "val_malignant_recall": round(float(val_metrics["malignant_sensitivity"] or 0.0), 6),
                "val_malignant_fn": int(val_metrics["malignant_false_negatives"] or 0),
                "val_auroc": round(float(val_metrics["auroc_macro_ovr"] or 0.0), 6),
                "selection_score": round(score, 6),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history_rows.append(row)

            if score > best_score + 1e-4:
                best_score = score
                best_epoch = epoch
                best_metrics = val_metrics
                best_val_logits = val_logits
                epochs_no_improve = 0
                atomic_torch_save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": saved_config,
                        "class_names": list(class_names),
                        "epoch": epoch,
                        "global_step": global_step,
                        "best_score": best_score,
                        "val_metrics": val_metrics,
                        "metadata_encoder": metadata_encoder.to_dict() if metadata_encoder is not None else None,
                        "reproducibility": get_reproducibility_state(seed),
                    },
                    best_ckpt_path,
                )
            else:
                epochs_no_improve += 1

            atomic_torch_save(_build_last_head_payload(epoch), last_ckpt_path)

            if epochs_no_improve >= patience:
                break
    except KeyboardInterrupt:
        completed_ep = history_rows[-1]["epoch"] if history_rows else max(0, start_epoch - 1)
        atomic_torch_save(_build_last_head_payload(int(completed_ep)), last_ckpt_path)
        stopped_reason = "KeyboardInterrupt (Ctrl+C)"

    if history_rows:
        with open(hist_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(history_rows[0].keys()))
            writer.writeheader()
            writer.writerows(history_rows)

    if best_val_logits is None and best_ckpt_path.is_file():
        ckpt_b = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt_b["model_state_dict"])
        model.eval()
        logits_list = []
        with torch.no_grad():
            for batch in val_loader:
                if use_metadata_fusion:
                    bf, bm, _ = batch
                else:
                    bf, _ = batch
                    bm = None
                logits_list.append(_forward_head(bf, bm).numpy())
        best_val_logits = np.concatenate(logits_list, axis=0)

    if best_val_logits is not None:
        np.savez_compressed(val_logits_path, logits=best_val_logits, labels=val_labels)

    elapsed = round(time.perf_counter() - t0, 3)
    res_payload = {
        "experiment_id": exp_id,
        "description": description,
        "status": "stopped" if stopped_reason else "completed",
        "stopped_reason": stopped_reason,
        "backbone": model.backbone_name,
        "pretrained_loaded": bool(model.pretrained_loaded),
        "input_mode": eval_mode_label,
        "roi_mode": roi_mode,
        "use_metadata_fusion": use_metadata_fusion,
        "metadata_mode": metadata_encoder.mode if metadata_encoder is not None else None,
        "loss_type": loss_type,
        "class_weight_mode": class_weight_mode,
        "training_mode": "frozen_backbone_cached_features",
        "image_size": list(image_size),
        "seed": seed,
        "epochs_completed": len(history_rows),
        "best_epoch": best_epoch,
        "selection_score": round(float(best_score), 6),
        "train_time_sec": elapsed,
        "checkpoint_path": str(best_ckpt_path),
        "config_path": str(cfg_path),
        "class_mapping_path": str(map_path),
        "val_logits_path": str(val_logits_path),
        "val_metrics": best_metrics,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json_save(res_payload, output_dir / "experiment_result.json")
    if logger:
        logger.info(
            "[%s] Done in %.2fs | best_ep=%d | acc=%.4f | bal_acc=%.4f | macro_f1=%.4f | mal_rec=%.4f | mal_fn=%s | auroc=%.4f",
            exp_id,
            elapsed,
            best_epoch,
            best_metrics.get("accuracy") or 0.0,
            best_metrics.get("balanced_accuracy") or 0.0,
            best_metrics.get("macro_f1") or 0.0,
            best_metrics.get("malignant_sensitivity") or 0.0,
            best_metrics.get("malignant_false_negatives"),
            best_metrics.get("auroc_macro_ovr") or 0.0,
        )
    return res_payload


def run_local_classification_suite(
    profile_cfg_path: Path = Path("configs/cpu_low_ram.yaml"),
    resume_auto: bool = True,
    run_partial_finetune: bool = True,
) -> Dict[str, Any]:
    """Execute the sequential low-RAM CPU classification benchmark & experiments E1-E7."""
    cfg = load_yaml_config(profile_cfg_path)
    hw_cfg = cfg.get("hardware", {})
    rm_cfg = cfg.get("resource_monitor", {})
    data_cfg = cfg.get("data", {})
    cls_cfg = cfg.get("classification", {})
    out_cfg = cfg.get("outputs", {})

    cpu_env = configure_cpu_environment(
        num_threads=int(hw_cfg.get("torch_num_threads", 2)),
        num_interop_threads=int(hw_cfg.get("torch_num_interop_threads", 1)),
    )

    log_file = Path(out_cfg.get("log_file", "logs/local_training.log"))
    logger = get_logger("boneguard.local_cpu", log_file=log_file)
    logger.info("Starting local CPU classification suite. CPU env: %s", json.dumps(cpu_env))

    rm = ResourceMonitor(
        warn_ram_percent=float(rm_cfg.get("warn_ram_percent", 80.0)),
        stop_ram_percent=float(rm_cfg.get("stop_ram_percent", 85.0)),
        min_available_ram_mb=float(rm_cfg.get("min_available_ram_mb", 350.0)),
    )

    raw_dir = Path(data_cfg.get("raw_dir", "data/raw"))
    splits_dir = Path(data_cfg.get("splits_dir", "data/splits"))
    cache_dir = Path(data_cfg.get("cache_dir", "data/cache"))
    feat_cache_dir = cache_dir / "features"
    ckpt_root = Path(out_cfg.get("checkpoints_dir", "outputs/checkpoints"))
    exp_dir = Path(out_cfg.get("experiments_dir", "outputs/experiments"))
    reports_dir = Path(out_cfg.get("reports_dir", "outputs/reports"))
    models_dir = Path(out_cfg.get("models_dir", "models"))

    for d in (cache_dir, feat_cache_dir, ckpt_root, exp_dir, reports_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    img_size = (int(cls_cfg.get("image_size", [160, 160])[0]), int(cls_cfg.get("image_size", [160, 160])[1]))
    seed = int(cls_cfg.get("seed", 42))
    extract_bs = int(cls_cfg.get("batch_size", 2))
    head_bs = int(cls_cfg.get("head_batch_size", 64))
    head_epochs = int(cls_cfg.get("head_epochs", 40))
    patience = int(cls_cfg.get("patience", 10))
    roi_padding = float(cls_cfg.get("oracle_roi_padding", 0.25))
    center_frac = float(cls_cfg.get("normal_center_crop_fraction", 0.80))

    # 1. Build disk-backed image caches (160x160 full & oracle ROI)
    t_cache0 = time.perf_counter()
    full_img_cache = ensure_disk_image_cache(
        train_csv, raw_dir, cache_dir, image_size=img_size, roi_mode="none", resource_monitor=rm
    )
    ensure_disk_image_cache(
        val_csv, raw_dir, cache_dir, image_size=img_size, roi_mode="none", resource_monitor=rm
    )
    oracle_img_cache = ensure_disk_image_cache(
        train_csv,
        raw_dir,
        cache_dir,
        image_size=img_size,
        roi_mode="oracle_roi",
        roi_padding=roi_padding,
        normal_center_fraction=center_frac,
        resource_monitor=rm,
    )
    ensure_disk_image_cache(
        val_csv,
        raw_dir,
        cache_dir,
        image_size=img_size,
        roi_mode="oracle_roi",
        roi_padding=roi_padding,
        normal_center_fraction=center_frac,
        resource_monitor=rm,
    )
    logger.info("Disk image caches ready in %.2fs", time.perf_counter() - t_cache0)

    # 2. Extract frozen backbone features (MobileNetV3-Small full + oracle_roi; EfficientNet-B0 full)
    set_seed(seed)
    mob_model = build_classifier("mobilenet_v3_small", num_classes=3, pretrained=True, head_hidden_dim=128)
    mob_full_tr_npz = extract_and_cache_backbone_features(
        mob_model, "mobilenet_v3_small", "train", train_csv, raw_dir, full_img_cache, feat_cache_dir, img_size, "none", extract_bs, rm
    )
    mob_full_va_npz = extract_and_cache_backbone_features(
        mob_model, "mobilenet_v3_small", "val", val_csv, raw_dir, full_img_cache, feat_cache_dir, img_size, "none", extract_bs, rm
    )
    mob_roi_tr_npz = extract_and_cache_backbone_features(
        mob_model, "mobilenet_v3_small", "train", train_csv, raw_dir, oracle_img_cache, feat_cache_dir, img_size, "oracle_roi", extract_bs, rm
    )
    mob_roi_va_npz = extract_and_cache_backbone_features(
        mob_model, "mobilenet_v3_small", "val", val_csv, raw_dir, oracle_img_cache, feat_cache_dir, img_size, "oracle_roi", extract_bs, rm
    )
    del mob_model
    gc.collect()

    eff_model = build_classifier("efficientnet_b0", num_classes=3, pretrained=True, head_hidden_dim=128)
    eff_full_tr_npz = extract_and_cache_backbone_features(
        eff_model, "efficientnet_b0", "train", train_csv, raw_dir, full_img_cache, feat_cache_dir, img_size, "none", extract_bs, rm
    )
    eff_full_va_npz = extract_and_cache_backbone_features(
        eff_model, "efficientnet_b0", "val", val_csv, raw_dir, full_img_cache, feat_cache_dir, img_size, "none", extract_bs, rm
    )
    del eff_model
    gc.collect()

    mob_full_tr_f, mob_full_tr_y, _ = _load_feature_npz(mob_full_tr_npz)
    mob_full_va_f, mob_full_va_y, _ = _load_feature_npz(mob_full_va_npz)
    mob_roi_tr_f, mob_roi_tr_y, _ = _load_feature_npz(mob_roi_tr_npz)
    mob_roi_va_f, mob_roi_va_y, _ = _load_feature_npz(mob_roi_va_npz)
    eff_full_tr_f, eff_full_tr_y, _ = _load_feature_npz(eff_full_tr_npz)
    eff_full_va_f, eff_full_va_y, _ = _load_feature_npz(eff_full_va_npz)

    # Fit train-only 11-dim clinical metadata encoder (NO hospital center ID, NO tumor-only site leak!)
    train_df = pd.read_csv(train_csv)
    meta_enc_11d = MetadataEncoder.fit_from_dataframe(train_df, mode="clinical_11d")
    tr_meta_11d = _encode_metadata_for_split(train_csv, meta_enc_11d)
    va_meta_11d = _encode_metadata_for_split(val_csv, meta_enc_11d)
    logger.info("Fitted train-only MetadataEncoder (%s, dim=%d, age_mean=%.2f, age_std=%.2f)",
                meta_enc_11d.mode, meta_enc_11d.output_dim, meta_enc_11d.age_mean, meta_enc_11d.age_std)

    registry: List[Dict[str, Any]] = []

    # Controlled imbalance loss comparison on E1 baseline
    loss_configs = [
        ("E1_loss_ce", "MobileNetV3-Small frozen (CE)", "ce", "none"),
        ("E1_loss_weighted_ce_sqrt", "MobileNetV3-Small frozen (Weighted CE sqrt)", "weighted_ce", "sqrt"),
        ("E1_loss_effective_num", "MobileNetV3-Small frozen (Effective-Num CE)", "weighted_ce", "effective_num"),
        ("E1_loss_focal_sqrt", "MobileNetV3-Small frozen (Focal gamma=2 + sqrt)", "focal", "sqrt"),
    ]
    loss_results: List[Dict[str, Any]] = []
    for lid, ldesc, ltype, cw_mode in loss_configs:
        res = train_frozen_head_experiment(
            exp_id=lid,
            description=ldesc,
            backbone_name="mobilenet_v3_small",
            train_feats=mob_full_tr_f,
            train_labels=mob_full_tr_y,
            val_feats=mob_full_va_f,
            val_labels=mob_full_va_y,
            output_dir=ckpt_root / lid,
            image_size=img_size,
            roi_mode="none",
            loss_type=ltype,
            class_weight_mode=cw_mode,
            batch_size=head_bs,
            epochs=head_epochs,
            patience=patience,
            seed=seed,
            resume_auto=resume_auto,
            resource_monitor=rm,
            logger=logger,
        )
        loss_results.append(res)
        registry.append(res)

    best_e1 = max(loss_results, key=lambda r: float(r.get("selection_score") or 0.0))
    best_loss_type = str(best_e1["loss_type"])
    best_cw_mode = str(best_e1["class_weight_mode"])
    logger.info("Best loss from controlled comparison: %s (%s + %s, score=%.4f)",
                best_e1["experiment_id"], best_loss_type, best_cw_mode, best_e1["selection_score"])

    # Canonical E1 record referencing the winning loss baseline
    e1_alias = dict(best_e1)
    e1_alias["experiment_id"] = "E1"
    e1_alias["description"] = f"MobileNetV3-Small frozen features baseline ({best_loss_type}/{best_cw_mode})"
    registry.append(e1_alias)

    # E2: MobileNetV3-Small + clinical_11d metadata (hospital-free, site-leak-free)
    e2_res = train_frozen_head_experiment(
        exp_id="E2",
        description="MobileNetV3-Small frozen + clinical_11d metadata (train-fitted, no hospital center)",
        backbone_name="mobilenet_v3_small",
        train_feats=mob_full_tr_f,
        train_labels=mob_full_tr_y,
        val_feats=mob_full_va_f,
        val_labels=mob_full_va_y,
        output_dir=ckpt_root / "E2",
        image_size=img_size,
        roi_mode="none",
        use_metadata_fusion=True,
        metadata_encoder=meta_enc_11d,
        train_meta=tr_meta_11d,
        val_meta=va_meta_11d,
        loss_type=best_loss_type,
        class_weight_mode=best_cw_mode,
        batch_size=head_bs,
        epochs=head_epochs,
        patience=patience,
        seed=seed,
        resume_auto=resume_auto,
        resource_monitor=rm,
        logger=logger,
    )
    registry.append(e2_res)

    # E3: MobileNetV3-Small + Oracle ROI (GROUND_TRUTH_ANNOTATIONS_AVAILABLE)
    e3_res = train_frozen_head_experiment(
        exp_id="E3",
        description="MobileNetV3-Small frozen + Oracle ROI (25% margin / 80% normal center crop)",
        backbone_name="mobilenet_v3_small",
        train_feats=mob_roi_tr_f,
        train_labels=mob_roi_tr_y,
        val_feats=mob_roi_va_f,
        val_labels=mob_roi_va_y,
        output_dir=ckpt_root / "E3",
        image_size=img_size,
        roi_mode="oracle_roi",
        roi_padding=roi_padding,
        loss_type=best_loss_type,
        class_weight_mode=best_cw_mode,
        batch_size=head_bs,
        epochs=head_epochs,
        patience=patience,
        seed=seed,
        resume_auto=resume_auto,
        resource_monitor=rm,
        logger=logger,
    )
    registry.append(e3_res)

    # E3b: Oracle ROI + clinical_11d metadata
    e3b_res = train_frozen_head_experiment(
        exp_id="E3b",
        description="MobileNetV3-Small frozen + Oracle ROI + clinical_11d metadata",
        backbone_name="mobilenet_v3_small",
        train_feats=mob_roi_tr_f,
        train_labels=mob_roi_tr_y,
        val_feats=mob_roi_va_f,
        val_labels=mob_roi_va_y,
        output_dir=ckpt_root / "E3b",
        image_size=img_size,
        roi_mode="oracle_roi",
        roi_padding=roi_padding,
        use_metadata_fusion=True,
        metadata_encoder=meta_enc_11d,
        train_meta=tr_meta_11d,
        val_meta=va_meta_11d,
        loss_type=best_loss_type,
        class_weight_mode=best_cw_mode,
        batch_size=head_bs,
        epochs=head_epochs,
        patience=patience,
        seed=seed,
        resume_auto=resume_auto,
        resource_monitor=rm,
        logger=logger,
    )
    registry.append(e3b_res)

    # E4: EfficientNet-B0 frozen features (backbone comparison, full image)
    e4_res = train_frozen_head_experiment(
        exp_id="E4",
        description="EfficientNet-B0 frozen features comparison (full image 160x160)",
        backbone_name="efficientnet_b0",
        train_feats=eff_full_tr_f,
        train_labels=eff_full_tr_y,
        val_feats=eff_full_va_f,
        val_labels=eff_full_va_y,
        output_dir=ckpt_root / "E4",
        image_size=img_size,
        roi_mode="none",
        loss_type=best_loss_type,
        class_weight_mode=best_cw_mode,
        batch_size=head_bs,
        epochs=head_epochs,
        patience=patience,
        seed=seed,
        resume_auto=resume_auto,
        resource_monitor=rm,
        logger=logger,
    )
    registry.append(e4_res)

    # E4_meta: EfficientNet-B0 + clinical_11d metadata
    e4_meta_res = train_frozen_head_experiment(
        exp_id="E4_meta",
        description="EfficientNet-B0 frozen + clinical_11d metadata (full image 160x160)",
        backbone_name="efficientnet_b0",
        train_feats=eff_full_tr_f,
        train_labels=eff_full_tr_y,
        val_feats=eff_full_va_f,
        val_labels=eff_full_va_y,
        output_dir=ckpt_root / "E4_meta",
        image_size=img_size,
        roi_mode="none",
        use_metadata_fusion=True,
        metadata_encoder=meta_enc_11d,
        train_meta=tr_meta_11d,
        val_meta=va_meta_11d,
        loss_type=best_loss_type,
        class_weight_mode=best_cw_mode,
        batch_size=head_bs,
        epochs=head_epochs,
        patience=patience,
        seed=seed,
        resume_auto=resume_auto,
        resource_monitor=rm,
        logger=logger,
    )
    registry.append(e4_meta_res)

    # E5: Partial fine-tuning of final backbone stage on best lightweight full-image model
    if run_partial_finetune:
        e5_dir = ckpt_root / "E5"
        e5_res_file = e5_dir / "experiment_result.json"
        if resume_auto and e5_res_file.is_file() and (e5_dir / "best_classifier.pth").is_file():
            with open(e5_res_file, "r", encoding="utf-8") as fh:
                e5_res = json.load(fh)
            logger.info("[E5] Reusing completed partial fine-tuning result.")
        else:
            best_full_frozen = max([e1_alias, e2_res, e4_res, e4_meta_res], key=lambda r: float(r.get("selection_score") or 0.0))
            ft_backbone = str(best_full_frozen["backbone"])
            ft_fusion = bool(best_full_frozen.get("use_metadata_fusion"))
            ft_init_ckpt = str(best_full_frozen.get("checkpoint_path") or "")
            ft_epochs = int(cls_cfg.get("finetune_epochs", 3))
            ft_bs = int(cls_cfg.get("finetune_batch_size", 4))
            ft_lr = float(cls_cfg.get("finetune_lr", 1e-4))
            ft_blocks = int(cls_cfg.get("finetune_unfreeze_last_blocks", 2))

            base_yaml = load_yaml_config(Path("configs/classification.yaml"))
            base_yaml["experiment"]["seed"] = seed
            base_yaml["data"]["image_size"] = list(img_size)
            base_yaml["data"]["cache_resized_dir"] = str(cache_dir)
            base_yaml["data"]["roi_mode"] = "none"
            base_yaml["data"]["num_workers"] = 0
            base_yaml["model"]["backbone"] = ft_backbone
            base_yaml["model"]["pretrained"] = True
            base_yaml["model"]["use_metadata_fusion"] = ft_fusion
            base_yaml["model"]["metadata_mode"] = "clinical_11d"
            base_yaml["model"]["head_hidden_dim"] = 0 if ft_fusion else 128
            base_yaml["model"]["partial_finetune_blocks"] = ft_blocks
            base_yaml["model"]["freeze_backbone_epochs"] = 0
            base_yaml["model"]["init_from_checkpoint"] = ft_init_ckpt or None
            base_yaml["training"]["epochs"] = ft_epochs
            base_yaml["training"]["batch_size"] = ft_bs
            base_yaml["training"]["auto_adjust_batch_size"] = False
            base_yaml["training"]["learning_rate"] = ft_lr
            base_yaml["training"]["head_warmup_lr"] = 5e-4
            base_yaml["training"]["backbone_lr_scale"] = 0.25
            base_yaml["training"]["use_amp"] = False
            base_yaml["imbalance"]["loss_type"] = best_loss_type
            base_yaml["imbalance"]["class_weight_mode"] = best_cw_mode
            base_yaml["early_stopping"]["patience"] = 3
            base_yaml["evaluation"]["tta"] = False
            base_yaml["inference"]["tta"] = False
            base_yaml["resource_monitor"] = rm_cfg

            t_e5 = time.perf_counter()
            ft_out = train_classifier(
                base_yaml,
                cli_overrides={
                    "output_dir": str(e5_dir),
                    "device": "cpu",
                    "resume_from": "auto" if resume_auto else None,
                    "cache_resized_dir": str(cache_dir),
                    "init_from_checkpoint": ft_init_ckpt or None,
                },
            )
            # Re-evaluate best E5 checkpoint with full metrics & save val_logits
            from src.classification.evaluate import evaluate_classifier, run_split_inference
            from src.classification.model import load_classifier_from_checkpoint
            from src.classification.train import CachedResizedClassificationDataset
            from src.data.preprocessing import build_eval_transform

            e5_model, e5_payload = load_classifier_from_checkpoint(e5_dir / "best_classifier.pth", device="cpu")
            eval_ds = CachedResizedClassificationDataset(
                val_csv,
                cache_subdir=full_img_cache,
                raw_dir=raw_dir,
                task="3class",
                transform=build_eval_transform(img_size, keep_aspect_ratio=False),
                return_metadata=ft_fusion,
                roi_mode="none",
            )
            eval_loader = DataLoader(eval_ds, batch_size=ft_bs, shuffle=False, num_workers=0, pin_memory=False)
            y_true_e5, _, y_prob_e5, _, _, y_logits_e5 = run_split_inference(
                model=e5_model,
                loader=eval_loader,
                device=torch.device("cpu"),
                amp_enabled=False,
                tta=False,
                return_logits=True,
                metadata_encoder=meta_enc_11d if ft_fusion else None,
            )
            e5_metrics = compute_classification_metrics(
                y_true=y_true_e5,
                y_prob=y_prob_e5,
                class_names=list(CLASS_3_NAMES),
                malignant_class="Malignant",
            )
            np.savez_compressed(e5_dir / "val_logits.npz", logits=y_logits_e5, labels=y_true_e5)
            e5_res = {
                "experiment_id": "E5",
                "description": f"{ft_backbone} partial fine-tuning (last {ft_blocks} blocks, fusion={ft_fusion}, init={best_full_frozen['experiment_id']})",
                "status": "stopped" if ft_out.get("stopped_reason") else "completed",
                "stopped_reason": ft_out.get("stopped_reason"),
                "backbone": ft_backbone,
                "pretrained_loaded": True,
                "input_mode": "REAL_FULL_IMAGE",
                "roi_mode": "none",
                "use_metadata_fusion": ft_fusion,
                "metadata_mode": "clinical_11d" if ft_fusion else None,
                "loss_type": best_loss_type,
                "class_weight_mode": best_cw_mode,
                "training_mode": f"partial_finetune_last_{ft_blocks}_blocks",
                "image_size": list(img_size),
                "seed": seed,
                "epochs_completed": ft_out["epochs_completed"],
                "best_epoch": ft_out["best_epoch"],
                "selection_score": round(_head_selection_score(e5_metrics), 6),
                "train_time_sec": round(time.perf_counter() - t_e5, 3),
                "checkpoint_path": str(e5_dir / "best_classifier.pth"),
                "config_path": str(e5_dir / "classifier_config.json"),
                "class_mapping_path": str(e5_dir / "class_mapping.json"),
                "val_logits_path": str(e5_dir / "val_logits.npz"),
                "val_metrics": e5_metrics,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            atomic_json_save(e5_res, e5_res_file)
            del e5_model
            gc.collect()
        registry.append(e5_res)

    # E6: Temperature Scaling Calibration on best real full-image model (val logits ONLY!)
    real_candidates = [r for r in registry if r.get("input_mode") == "REAL_FULL_IMAGE" and r.get("experiment_id") != "E1"]
    best_real = max(real_candidates, key=lambda r: float(r.get("selection_score") or 0.0))
    e6_dir = ckpt_root / "E6"
    e6_dir.mkdir(parents=True, exist_ok=True)
    val_npz = np.load(best_real["val_logits_path"])
    val_logits_raw = val_npz["logits"]
    val_labels_raw = val_npz["labels"]
    calib_res = fit_temperature_scaling(val_logits_raw, val_labels_raw, class_names=list(CLASS_3_NAMES))

    scaled_probs = torch.softmax(torch.from_numpy(val_logits_raw) / calib_res.temperature, dim=1).numpy()
    e6_metrics = compute_classification_metrics(
        y_true=val_labels_raw,
        y_prob=scaled_probs,
        class_names=list(CLASS_3_NAMES),
        malignant_class="Malignant",
    )

    shutil.copy2(best_real["checkpoint_path"], e6_dir / "best_classifier.pth")
    shutil.copy2(best_real["class_mapping_path"], e6_dir / "class_mapping.json")
    with open(best_real["config_path"], "r", encoding="utf-8") as fh:
        e6_cfg = json.load(fh)
    e6_cfg["experiment_id"] = "E6"
    e6_cfg["temperature"] = calib_res.temperature
    e6_cfg["temperature_calibration"] = calib_res.to_dict()
    e6_cfg["model_version"] = f"{best_real['backbone']}-cpu-E6-calibrated"
    atomic_json_save(e6_cfg, e6_dir / "classifier_config.json")

    ckpt_payload = torch.load(e6_dir / "best_classifier.pth", map_location="cpu", weights_only=False)
    ckpt_payload["config"] = e6_cfg
    atomic_torch_save(ckpt_payload, e6_dir / "best_classifier.pth")

    e6_res = {
        "experiment_id": "E6",
        "description": f"Best real full-image model ({best_real['experiment_id']}) + val Temperature Scaling (T={calib_res.temperature:.3f})",
        "status": "completed",
        "stopped_reason": None,
        "backbone": best_real["backbone"],
        "pretrained_loaded": best_real["pretrained_loaded"],
        "input_mode": "REAL_FULL_IMAGE",
        "roi_mode": best_real["roi_mode"],
        "use_metadata_fusion": best_real["use_metadata_fusion"],
        "metadata_mode": best_real["metadata_mode"],
        "loss_type": best_real["loss_type"],
        "class_weight_mode": best_real["class_weight_mode"],
        "training_mode": f"calibrated_from_{best_real['experiment_id']}",
        "image_size": list(img_size),
        "seed": seed,
        "epochs_completed": best_real["epochs_completed"],
        "best_epoch": best_real["best_epoch"],
        "selection_score": round(_head_selection_score(e6_metrics), 6),
        "train_time_sec": 0.1,
        "temperature": calib_res.temperature,
        "calibration_summary": calib_res.to_dict(),
        "checkpoint_path": str(e6_dir / "best_classifier.pth"),
        "config_path": str(e6_dir / "classifier_config.json"),
        "class_mapping_path": str(e6_dir / "class_mapping.json"),
        "val_logits_path": best_real["val_logits_path"],
        "val_metrics": e6_metrics,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json_save(e6_res, e6_dir / "experiment_result.json")
    registry.append(e6_res)

    # E7: Optional ensemble of best MobileNetV3-Small + best EfficientNet-B0 on validation logits
    mob_cands = [r for r in real_candidates if r["backbone"] == "mobilenet_v3_small"]
    eff_cands = [r for r in real_candidates if r["backbone"] == "efficientnet_b0"]
    e7_retained = False
    if mob_cands and eff_cands:
        best_mob = max(mob_cands, key=lambda r: float(r.get("selection_score") or 0.0))
        best_eff = max(eff_cands, key=lambda r: float(r.get("selection_score") or 0.0))
        p_mob = torch.softmax(torch.from_numpy(np.load(best_mob["val_logits_path"])["logits"]), dim=1).numpy()
        p_eff = torch.softmax(torch.from_numpy(np.load(best_eff["val_logits_path"])["logits"]), dim=1).numpy()
        p_ens = 0.5 * (p_mob + p_eff)
        e7_metrics = compute_classification_metrics(
            y_true=val_labels_raw,
            y_prob=p_ens,
            class_names=list(CLASS_3_NAMES),
            malignant_class="Malignant",
        )
        e7_score = _head_selection_score(e7_metrics)
        e7_retained = e7_score > float(best_real["selection_score"]) + 0.002
        e7_res = {
            "experiment_id": "E7",
            "description": f"Optional 50/50 ensemble ({best_mob['experiment_id']} + {best_eff['experiment_id']}); retained={e7_retained}",
            "status": "completed",
            "stopped_reason": None,
            "backbone": f"{best_mob['backbone']}+{best_eff['backbone']}",
            "pretrained_loaded": True,
            "input_mode": "REAL_FULL_IMAGE",
            "roi_mode": "none",
            "use_metadata_fusion": bool(best_mob["use_metadata_fusion"] or best_eff["use_metadata_fusion"]),
            "metadata_mode": "clinical_11d",
            "loss_type": best_loss_type,
            "class_weight_mode": best_cw_mode,
            "training_mode": "validation_probability_ensemble",
            "retained": e7_retained,
            "image_size": list(img_size),
            "seed": seed,
            "epochs_completed": 0,
            "best_epoch": 0,
            "selection_score": round(e7_score, 6),
            "train_time_sec": 0.05,
            "members": [best_mob["experiment_id"], best_eff["experiment_id"]],
            "val_metrics": e7_metrics,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        registry.append(e7_res)

    # Promote best calibrated real-inference model (E6) to models/ for API & predict_image.py
    shutil.copy2(e6_dir / "best_classifier.pth", models_dir / "best_classifier.pth")
    shutil.copy2(e6_dir / "classifier_config.json", models_dir / "classifier_config.json")
    shutil.copy2(e6_dir / "class_mapping.json", models_dir / "class_mapping.json")
    logger.info("Promoted best real-inference model (%s) to %s", e6_res["experiment_id"], models_dir)

    # Save experiment registry & classification_comparison.csv
    atomic_json_save(registry, exp_dir / "experiment_registry.json")

    comp_rows: List[Dict[str, Any]] = []
    for r in registry:
        m = r.get("val_metrics") or {}
        comp_rows.append(
            {
                "experiment_id": r["experiment_id"],
                "description": r["description"],
                "backbone": r["backbone"],
                "input_mode": r["input_mode"],
                "use_metadata_fusion": r["use_metadata_fusion"],
                "loss_type": r["loss_type"],
                "class_weight_mode": r["class_weight_mode"],
                "training_mode": r["training_mode"],
                "accuracy": round(float(m.get("accuracy") or 0.0), 4),
                "balanced_accuracy": round(float(m.get("balanced_accuracy") or 0.0), 4),
                "macro_precision": round(float(m.get("macro_precision") or 0.0), 4),
                "macro_recall": round(float(m.get("macro_recall") or 0.0), 4),
                "macro_f1": round(float(m.get("macro_f1") or 0.0), 4),
                "auroc_macro_ovr": round(float(m.get("auroc_macro_ovr") or 0.0), 4),
                "pr_auc_macro": round(float(m.get("pr_auc_macro") or 0.0), 4),
                "malignant_recall": round(float(m.get("malignant_sensitivity") or 0.0), 4),
                "malignant_fn": m.get("malignant_false_negatives"),
                "malignant_to_normal": m.get("malignant_to_normal_errors"),
                "brier_score": round(float(m.get("brier_score") or 0.0), 4) if m.get("brier_score") is not None else None,
                "log_loss": round(float(m.get("log_loss") or 0.0), 4) if m.get("log_loss") is not None else None,
                "ece": round(float(m.get("expected_calibration_error") or 0.0), 4) if m.get("expected_calibration_error") is not None else None,
                "selection_score": r.get("selection_score"),
                "train_time_sec": r.get("train_time_sec"),
            }
        )

    comp_csv_path = reports_dir / "classification_comparison.csv"
    with open(comp_csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": "low_ram_cpu",
        "cpu_env": cpu_env,
        "resource_monitor": rm.summary(),
        "metadata_encoder_11d": meta_enc_11d.to_dict(),
        "best_real_inference_model": e6_res,
        "best_oracle_roi_model": max([e3_res, e3b_res], key=lambda r: float(r.get("selection_score") or 0.0)),
        "experiments_count": len(registry),
        "comparison_csv": str(comp_csv_path),
        "registry_json": str(exp_dir / "experiment_registry.json"),
    }
    atomic_json_save(summary, reports_dir / "local_training_summary.json")
    return summary
