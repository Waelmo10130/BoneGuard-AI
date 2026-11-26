"""Phase 2 initialization, Phase 1 backup, and baseline artifact verification."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torchvision

from src.classification.model import load_classifier_from_checkpoint
from src.data.annotations import CLASS_3_NAMES
from src.evaluation.metrics import compute_classification_metrics
from src.utils.resource_monitor import configure_cpu_environment, get_memory_snapshot


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def backup_phase1_artifacts(backup_root: Path = Path("outputs/phase1_backup")) -> Dict[str, Any]:
    """Create immutable backup copies of Phase 1 checkpoints, splits, and reports."""
    (backup_root / "models").mkdir(parents=True, exist_ok=True)
    (backup_root / "outputs_models").mkdir(parents=True, exist_ok=True)
    (backup_root / "splits").mkdir(parents=True, exist_ok=True)
    (backup_root / "reports").mkdir(parents=True, exist_ok=True)

    backed_up: List[Dict[str, Any]] = []
    targets = [
        (Path("models/best_classifier.pth"), backup_root / "models/best_classifier.pth"),
        (Path("models/classifier_config.json"), backup_root / "models/classifier_config.json"),
        (Path("models/class_mapping.json"), backup_root / "models/class_mapping.json"),
        (Path("models/best_segmenter.pth"), backup_root / "models/best_segmenter.pth"),
        (Path("models/last_segmenter.pth"), backup_root / "models/last_segmenter.pth"),
        (Path("models/segmentation_config.json"), backup_root / "models/segmentation_config.json"),
        (Path("outputs/models/best_classifier_cpu.pt"), backup_root / "outputs_models/best_classifier_cpu.pt"),
    ]
    for src, dst in targets:
        if src.is_file():
            if not dst.is_file():
                shutil.copy2(src, dst)
            backed_up.append({"src": str(src), "dst": str(dst), "bytes": src.stat().st_size, "sha256": sha256_file(src)})

    for p in sorted(Path("data/splits").glob("*")):
        if p.is_file():
            dst = backup_root / "splits" / p.name
            if not dst.is_file():
                shutil.copy2(p, dst)
            backed_up.append({"src": str(p), "dst": str(dst), "bytes": p.stat().st_size})

    for p in sorted(Path("outputs/reports").glob("*")):
        if p.is_file():
            dst = backup_root / "reports" / p.name
            if not dst.is_file():
                shutil.copy2(p, dst)

    for sub in ["checkpoints", "figures", "reports", "cache", "models", "gradcam", "segmentation", "detection"]:
        Path("outputs/phase2", sub).mkdir(parents=True, exist_ok=True)

    return {"backup_root": str(backup_root), "backed_up_files": backed_up}


def verify_phase1_baseline() -> Dict[str, Any]:
    """Verify saved Phase 1 checkpoints, val logits metric recalculation, and environment."""
    configure_cpu_environment(num_threads=2, num_interop_threads=1)
    pkgs = {}
    for name in ["torch", "torchvision", "cv2", "PIL", "sklearn", "scipy", "albumentations", "timm", "ultralytics", "segmentation_models_pytorch", "psutil"]:
        try:
            m = __import__(name)
            pkgs[name] = getattr(m, "__version__", "installed")
        except ImportError:
            pkgs[name] = None

    # Verify E6 / best_classifier.pth loads and val_logits reproduce val metrics
    cls_ckpt = Path("models/best_classifier.pth")
    cls_model, cls_payload = load_classifier_from_checkpoint(cls_ckpt, device="cpu", strict=True)
    cls_cfg = cls_payload.get("config", {})
    temp = float(cls_cfg.get("temperature", 1.0))

    e4_meta_npz = Path("outputs/checkpoints/E4_meta/val_logits.npz")
    val_data = np.load(e4_meta_npz, allow_pickle=False)
    val_logits = val_data["logits"]
    val_labels = val_data["labels"]
    val_probs = torch.softmax(torch.from_numpy(val_logits) / temp, dim=1).numpy()
    recomputed_val = compute_classification_metrics(
        y_true=val_labels,
        y_prob=val_probs,
        class_names=list(CLASS_3_NAMES),
        malignant_class="Malignant",
    )

    with open("outputs/reports/evaluation_validation_report.json", "r", encoding="utf-8") as fh:
        reported_val = json.load(fh)
    with open("outputs/reports/evaluation_test_final_report.json", "r", encoding="utf-8") as fh:
        reported_test = json.load(fh)

    rep_val_real = reported_val["classification_real_full_image"]
    val_diff = {
        "accuracy_diff": abs(recomputed_val["accuracy"] - rep_val_real["accuracy"]),
        "balanced_accuracy_diff": abs(recomputed_val["balanced_accuracy"] - rep_val_real["balanced_accuracy"]),
        "macro_f1_diff": abs(recomputed_val["macro_f1"] - rep_val_real["macro_f1"]),
        "auroc_diff": abs(recomputed_val["auroc_macro_ovr"] - rep_val_real["auroc_macro_ovr"]),
        "cm_match": recomputed_val["confusion_matrix"] == rep_val_real["confusion_matrix"],
    }

    # Verify E3b oracle val logits
    e3b_npz = Path("outputs/checkpoints/E3b/val_logits.npz")
    e3b_data = np.load(e3b_npz, allow_pickle=False)
    e3b_probs = torch.softmax(torch.from_numpy(e3b_data["logits"]), dim=1).numpy()
    recomputed_e3b = compute_classification_metrics(
        y_true=e3b_data["labels"],
        y_prob=e3b_probs,
        class_names=list(CLASS_3_NAMES),
        malignant_class="Malignant",
    )
    rep_val_ora = reported_val["classification_oracle_roi"]
    e3b_diff = {
        "accuracy_diff": abs(recomputed_e3b["accuracy"] - rep_val_ora["accuracy"]),
        "macro_f1_diff": abs(recomputed_e3b["macro_f1"] - rep_val_ora["macro_f1"]),
        "cm_match": recomputed_e3b["confusion_matrix"] == rep_val_ora["confusion_matrix"],
    }

    # Check segmentation checkpoint load
    seg_ckpt = torch.load("models/best_segmenter.pth", map_location="cpu", weights_only=False)
    seg_keys = list(seg_ckpt.keys()) if isinstance(seg_ckpt, dict) else []

    # Check detection models available in torchvision
    tv_det_avail = [
        name for name in ["ssdlite320_mobilenet_v3_large", "ssd300_vgg16", "fasterrcnn_mobilenet_v3_large_320_fpn", "retinanet_resnet50_fpn_v2"]
        if hasattr(torchvision.models.detection, name)
    ]

    del cls_model, seg_ckpt
    return {
        "memory_snapshot": get_memory_snapshot().to_dict(),
        "packages": pkgs,
        "torchvision_detection_models": tv_det_avail,
        "best_classifier_config_summary": {
            "experiment_id": cls_cfg.get("experiment_id"),
            "backbone": cls_cfg.get("backbone"),
            "temperature": temp,
            "image_size": cls_cfg.get("image_size"),
            "metadata_mode": cls_cfg.get("metadata_mode"),
        },
        "val_real_recomputation_check": val_diff,
        "val_oracle_e3b_recomputation_check": e3b_diff,
        "reported_test_real_summary": {
            "accuracy": reported_test["classification_real_full_image"]["accuracy"],
            "balanced_accuracy": reported_test["classification_real_full_image"]["balanced_accuracy"],
            "macro_f1": reported_test["classification_real_full_image"]["macro_f1"],
            "auroc_macro_ovr": reported_test["classification_real_full_image"]["auroc_macro_ovr"],
            "pr_auc_macro": reported_test["classification_real_full_image"]["pr_auc_macro"],
            "malignant_sensitivity": reported_test["classification_real_full_image"]["malignant_sensitivity"],
            "malignant_false_negatives": reported_test["classification_real_full_image"]["malignant_false_negatives"],
            "malignant_to_normal_errors": reported_test["classification_real_full_image"]["malignant_to_normal_errors"],
            "brier_score": reported_test["classification_real_full_image"]["brier_score"],
            "log_loss": reported_test["classification_real_full_image"]["log_loss"],
            "ece": reported_test["classification_real_full_image"]["expected_calibration_error"],
            "cm": reported_test["classification_real_full_image"]["confusion_matrix"],
        },
        "reported_test_oracle_summary": {
            "accuracy": reported_test["classification_oracle_roi"]["accuracy"],
            "balanced_accuracy": reported_test["classification_oracle_roi"]["balanced_accuracy"],
            "macro_f1": reported_test["classification_oracle_roi"]["macro_f1"],
            "auroc_macro_ovr": reported_test["classification_oracle_roi"]["auroc_macro_ovr"],
            "malignant_sensitivity": reported_test["classification_oracle_roi"]["malignant_sensitivity"],
        },
        "reported_test_seg_summary": reported_test["segmentation"]["positive_gt_metrics"],
        "seg_checkpoint_keys": seg_keys,
    }


if __name__ == "__main__":
    backup_info = backup_phase1_artifacts()
    verify_info = verify_phase1_baseline()
    out = {"backup": backup_info, "verification": verify_info}
    out_path = Path("outputs/phase2/reports/phase1_baseline_verification.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(verify_info, indent=2))
