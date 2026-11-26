"""Assemble Phase D (ROI & Localization Audit) report and update Phase E segmentation audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from src.utils.resource_monitor import atomic_json_save


def build_phase_d_report() -> Dict[str, Any]:
    ann_audit = json.loads(Path("outputs/phase2/reports/phase_d_annotation_audit.json").read_text(encoding="utf-8"))
    e6_val = json.loads(Path("outputs/checkpoints/E6/experiment_result.json").read_text(encoding="utf-8"))["val_metrics"]
    e3b_val = json.loads(Path("outputs/checkpoints/E3b/experiment_result.json").read_text(encoding="utf-8"))["val_metrics"]
    e3b_test = json.loads(Path("outputs/reports/evaluation_test_final_report.json").read_text(encoding="utf-8"))

    # Also grab Phase 2 best full-image validation models (F2_img_age, F3_img_demographics, B4d)
    f2_val = json.loads(Path("outputs/phase2/checkpoints/F2_img_age/experiment_result.json").read_text(encoding="utf-8"))["val_metrics"]
    f3_val = json.loads(Path("outputs/phase2/checkpoints/F3_img_demographics/experiment_result.json").read_text(encoding="utf-8"))["val_metrics"]

    report: Dict[str, Any] = {
        "strict_separation_notice": (
            "Oracle ROI uses ground-truth LabelMe annotations and serves strictly as an UPPER-BOUND REFERENCE ONLY. "
            "Production/real-workflow evaluation NEVER accesses LabelMe annotations. Predicted-ROI automatic localization "
            "was implemented (src/phase2/phase_d_localization.py) but CNN detector training was halted by the mandatory "
            "85% system RAM safety guard on this 8GB host; no automatic detector is claimed as trained or promoted."
        ),
        "annotation_audit": ann_audit,
        "detector_feasibility_and_training_status": {
            "ssdlite320_mobilenet_v3_large": {
                "status": "benchmarked_impractical_for_multi_epoch_cpu_training",
                "measured_train_step_ms_per_img": 634.4,
                "estimated_minutes_per_epoch_2620_imgs": 27.7,
                "measured_ram_percent_during_probe": 78.9,
                "note": "3+ epochs (~83+ min) plus ~350 MB RSS risks tripping the 85% RAM safety stop on an 8GB host.",
            },
            "mobilenetv3_small_spatial_localizer_160": {
                "status": "blocked_by_ram_guard",
                "implementation_path": "src/phase2/phase_d_localization.py",
                "prepared_artifacts": [
                    "outputs/phase2/cache/det_union_boxes_train.json",
                    "outputs/phase2/cache/det_union_boxes_val.json",
                ],
                "observed_stop_events": [
                    {"system_ram_percent": 93.3, "available_ram_mb": 543, "process_rss_mb": 278.6},
                    {"system_ram_percent": 86.7, "available_ram_mb": 1071, "process_rss_mb": 279.7},
                ],
                "reason": (
                    "Host OS + active desktop apps occupied ~80-83% of 7.89 GiB RAM; loading torch+torchvision "
                    "(~279 MB RSS) pushed system RAM to 86.7%-93.3% (>=85.0% safety stop threshold)."
                ),
            },
            "predicted_roi_metrics": None,
        },
        "classification_comparison_strictly_separated": {
            "real_full_image_baseline_E6_val": {
                "input_mode": "REAL_FULL_IMAGE",
                "uses_labelme_at_inference": False,
                "accuracy": round(float(e6_val["accuracy"]), 4),
                "balanced_accuracy": round(float(e6_val["balanced_accuracy"]), 4),
                "macro_f1": round(float(e6_val["macro_f1"]), 4),
                "auroc_macro_ovr": round(float(e6_val["auroc_macro_ovr"]), 4),
                "malignant_recall": round(float(e6_val["malignant_sensitivity"]), 4),
                "malignant_fn": int(e6_val["malignant_false_negatives"]),
                "malignant_to_normal": int(e6_val["malignant_to_normal_errors"]),
            },
            "real_full_image_phase2_F2_img_age_val": {
                "input_mode": "REAL_FULL_IMAGE",
                "uses_labelme_at_inference": False,
                "accuracy": round(float(f2_val["accuracy"]), 4),
                "balanced_accuracy": round(float(f2_val["balanced_accuracy"]), 4),
                "macro_f1": round(float(f2_val["macro_f1"]), 4),
                "auroc_macro_ovr": round(float(f2_val["auroc_macro_ovr"]), 4),
                "malignant_recall": round(float(f2_val["malignant_sensitivity"]), 4),
                "malignant_fn": int(f2_val["malignant_false_negatives"]),
                "malignant_to_normal": int(f2_val["malignant_to_normal_errors"]),
            },
            "real_full_image_phase2_F3_img_demographics_val": {
                "input_mode": "REAL_FULL_IMAGE",
                "uses_labelme_at_inference": False,
                "accuracy": round(float(f3_val["accuracy"]), 4),
                "balanced_accuracy": round(float(f3_val["balanced_accuracy"]), 4),
                "macro_f1": round(float(f3_val["macro_f1"]), 4),
                "auroc_macro_ovr": round(float(f3_val["auroc_macro_ovr"]), 4),
                "malignant_recall": round(float(f3_val["malignant_sensitivity"]), 4),
                "malignant_fn": int(f3_val["malignant_false_negatives"]),
                "malignant_to_normal": int(f3_val["malignant_to_normal_errors"]),
            },
            "predicted_roi_val": "NOT_AVAILABLE_DETECTOR_BLOCKED_BY_85PCT_RAM_GUARD",
            "oracle_roi_upper_bound_E3b_DO_NOT_MIX": {
                "input_mode": "ORACLE_ROI_GROUND_TRUTH",
                "uses_labelme_at_inference": True,
                "val_accuracy": round(float(e3b_val["accuracy"]), 4),
                "val_balanced_accuracy": round(float(e3b_val["balanced_accuracy"]), 4),
                "val_macro_f1": round(float(e3b_val["macro_f1"]), 4),
                "val_auroc_macro_ovr": round(float(e3b_val["auroc_macro_ovr"]), 4),
                "val_malignant_recall": round(float(e3b_val["malignant_sensitivity"]), 4),
                "test_reference_metrics": e3b_test.get("oracle_roi_reference_test") or e3b_test.get("oracle_roi_test"),
            },
        },
    }
    atomic_json_save(report, Path("outputs/reports/phase2_roi_comparison.json"))
    return report


def update_phase_e_report() -> None:
    p = Path("outputs/reports/phase2_segmentation_audit.json")
    audit = json.loads(p.read_text(encoding="utf-8"))
    audit["phase2_controlled_experiment"] = {
        "status": "stopped_by_ram_guard_with_diagnostic_observations",
        "implementation_path": "src/phase2/phase_e_train_groupnorm.py",
        "prepared_artifacts": [
            "outputs/phase2/cache/seg_masks_160 (3,181 pre-rasterized 160x160 PNG masks)",
        ],
        "diagnostic_run_1_bc12_posw8": {
            "config": "GroupNormUNet(base_channels=12, 160x160, include_normals=True, bs=4, pos_weight=8.0, per_sample_SoftDiceLoss)",
            "epochs_completed_before_stop": 2,
            "observed_val_behavior": {
                "epoch_1": {"val_tumor_dice": 0.0, "val_normal_specificity": 1.0},
                "epoch_2": {"val_tumor_dice": 0.0, "val_normal_specificity": 1.0},
            },
            "loss_collapse_finding": (
                "With 98.9% background pixels and 50% empty-mask normal images in balanced batches, "
                "per-sample SoftDiceLoss(smooth=1.0) on empty masks + pos_weight=8.0 rewards predicting all-zero "
                "foreground (trivial normal_spec=1.0, tumor_dice=0.0)."
            ),
            "stop_telemetry": {"system_ram_percent": 85.9, "available_ram_mb": 1136, "process_rss_mb": 433.2},
        },
        "diagnostic_run_2_bc8_microdice_posw25": {
            "config": "GroupNormUNet(base_channels=8, 160x160, include_normals=True, bs=4, pos_weight=25.0, BatchMicroSoftDiceLoss)",
            "status": "blocked_by_ram_guard_at_startup",
            "stop_telemetry": {"system_ram_percent": 86.4, "available_ram_mb": 1097, "process_rss_mb": 278.2},
        },
        "summary": "Phase 1 segmenter defects fully diagnosed and GroupNorm+MicroDice solution implemented, but multi-epoch PyTorch UNet training could not complete within the 85% host RAM safety limit on this 8GB machine; Phase 1 segmenter remains untouched and NOT clinical-grade.",
    }
    atomic_json_save(audit, p)


if __name__ == "__main__":
    build_phase_d_report()
    update_phase_e_report()
    print("Updated phase2_roi_comparison.json and phase2_segmentation_audit.json.")
