"""Unified local CPU evaluation entrypoint for BoneGuard AI."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.resource_monitor import atomic_json_save, configure_cpu_environment

configure_cpu_environment(num_threads=2, num_interop_threads=1)

import torch
from torch.utils.data import DataLoader

from src.classification.evaluate import evaluate_classifier
from src.evaluation.report import (
    _discover_existing_figures,
    _load_json_if_exists,
    build_evaluation_report,
    save_evaluation_report,
)
from src.segmentation.dataset import BTXRDSegmentationDataset, build_seg_eval_transform
from src.segmentation.model import build_segmentation_model
from src.segmentation.train import CombinedSegmentationLoss, evaluate_segmentation


def evaluate_segmentation_checkpoint(
    checkpoint_path: Path,
    config_path: Path,
    split_name: str,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    meta = dict(ckpt.get("model_meta") or {})
    img_sz = cfg.get("image_size", [128, 128])
    image_size = (int(img_sz[0]), int(img_sz[1]))
    model, _ = build_segmentation_model(
        encoder_name=str(cfg.get("encoder_name", "pure_pytorch_unet")),
        encoder_weights=None,
        in_channels=int(cfg.get("in_channels", 3)),
        classes=int(cfg.get("classes", 1)),
        force_fallback=(cfg.get("backend") == "pure_pytorch_unet"),
        base_channels=int(meta.get("base_channels", 8)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    split_csv = Path("data/splits") / f"{split_name}.csv"
    ds_all = BTXRDSegmentationDataset(
        split_csv,
        raw_dir="data/raw",
        image_size=image_size,
        include_normals=True,
        transform=build_seg_eval_transform(image_size),
    )
    loader = DataLoader(ds_all, batch_size=1, shuffle=False, num_workers=0, pin_memory=False)
    crit = CombinedSegmentationLoss(0.5, 0.5, classes=1)
    summary, _ = evaluate_segmentation(
        model=model,
        loader=loader,
        criterion=crit,
        device=torch.device("cpu"),
        threshold=float(cfg.get("threshold", 0.5)),
        amp_enabled=False,
    )
    return {
        "status": "measured",
        "split": split_name,
        "checkpoint_path": str(checkpoint_path),
        "image_size": list(image_size),
        "num_samples": summary["all_samples"]["count"],
        "dice_mean": summary["all_samples"]["dice"],
        "iou_mean": summary["all_samples"]["iou"],
        "pixel_precision_mean": summary["all_samples"].get("precision", summary["all_samples"].get("pixel_precision")),
        "pixel_recall_mean": summary["all_samples"].get("recall", summary["all_samples"].get("pixel_recall")),
        "hd95_mean": summary["all_samples"]["hd95"],
        "positive_gt_count": summary["tumor_only"]["count"],
        "positive_gt_metrics": {
            "num_samples": summary["tumor_only"]["count"],
            "dice_mean": summary["tumor_only"]["dice"],
            "iou_mean": summary["tumor_only"]["iou"],
            "pixel_precision_mean": summary["tumor_only"].get("precision", summary["tumor_only"].get("pixel_precision")),
            "pixel_recall_mean": summary["tumor_only"].get("recall", summary["tumor_only"].get("pixel_recall")),
            "hd95_mean": summary["tumor_only"]["hd95"],
        },
        "normal_empty_metrics": summary["normal_only"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BoneGuard AI — Unified Local Evaluation")
    parser.add_argument("--split", type=str, default="validation", choices=["validation", "val", "test"])
    parser.add_argument("--final", action="store_true", help="Required flag to unlock held-out test set evaluation.")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    norm_split = "val" if args.split in ("validation", "val") else "test"
    if norm_split == "test" and not args.final:
        raise SystemExit(
            "Refusing to evaluate on held-out 'test' split without '--final'. "
            "Use '--split validation' during model development or pass '--split test --final'."
        )

    reports_dir = Path("outputs/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = "data/cache"

    # 1. Real Full-Image Classifier Evaluation
    cls_ckpt = Path("models/best_classifier.pth")
    cls_cfg = Path("models/classifier_config.json")
    cls_map = Path("models/class_mapping.json")
    if cls_ckpt.is_file():
        cls_report = evaluate_classifier(
            checkpoint_path=cls_ckpt,
            config_path="configs/classification.yaml",
            classifier_config_path=cls_cfg,
            class_mapping_path=cls_map,
            split=norm_split,
            batch_size=args.batch_size,
            device_name="cpu",
            output_report_path=reports_dir / f"classification_{norm_split}_real_report.json",
            figures_dir=f"outputs/figures/{norm_split}_real",
            tta=False,
            cache_resized_dir=cache_dir,
            diagnostics_dir=reports_dir / f"diagnostics_{norm_split}_real",
        )
    else:
        cls_report = {"status": "NOT_TRAINED", "reason": f"Missing checkpoint {cls_ckpt}"}

    # 2. Oracle ROI Benchmark Evaluation (strictly separated)
    oracle_report: Optional[Dict[str, Any]] = None
    for cand in ("E3b", "E3"):
        o_ckpt = Path(f"outputs/checkpoints/{cand}/best_classifier.pth")
        if o_ckpt.is_file():
            oracle_report = evaluate_classifier(
                checkpoint_path=o_ckpt,
                config_path="configs/classification.yaml",
                classifier_config_path=o_ckpt.parent / "classifier_config.json",
                class_mapping_path=o_ckpt.parent / "class_mapping.json",
                split=norm_split,
                batch_size=args.batch_size,
                device_name="cpu",
                output_report_path=reports_dir / f"classification_{norm_split}_oracle_roi_{cand}.json",
                figures_dir=f"outputs/figures/{norm_split}_oracle_roi_{cand}",
                tta=False,
                cache_resized_dir=None,
                diagnostics_dir=reports_dir / f"diagnostics_{norm_split}_oracle_{cand}",
            )
            break

    # 3. Segmentation Evaluation
    seg_ckpt = Path("models/best_segmenter.pth")
    seg_cfg = Path("models/segmentation_config.json")
    if seg_ckpt.is_file() and seg_cfg.is_file():
        seg_report = evaluate_segmentation_checkpoint(seg_ckpt, seg_cfg, split_name=norm_split)
    else:
        seg_report = None

    # 4. Detection Evaluation
    det_ckpt = Path("models/best_detector.pt")
    det_report: Optional[Dict[str, Any]] = None
    if det_ckpt.is_file():
        det_report = _load_json_if_exists(reports_dir / "detection_metrics.json")

    unified_out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": norm_split,
        "final_test_evaluation": bool(norm_split == "test" and args.final),
        "classification_real_full_image": cls_report,
        "classification_oracle_roi": oracle_report,
        "segmentation": seg_report or {"status": "NOT_TRAINED", "reason": "No trained segmentation checkpoint in models/best_segmenter.pth."},
        "detection": det_report or {"status": "NOT_TRAINED", "reason": "ultralytics not installed / no trained detector checkpoint in models/best_detector.pt."},
    }
    out_name = "evaluation_test_final_report.json" if norm_split == "test" else "evaluation_validation_report.json"
    atomic_json_save(unified_out, reports_dir / out_name)

    if norm_split == "test":
        std_report = build_evaluation_report(
            classification_metrics=cls_report if cls_report.get("status") != "NOT_TRAINED" else None,
            detection_metrics=det_report,
            segmentation_metrics=seg_report,
            dataset_summary=_load_json_if_exists(reports_dir / "dataset_inspection.json"),
            split_summary=_load_json_if_exists(Path("data/splits/split_summary.json")),
            detection_data_summary=_load_json_if_exists(reports_dir / "detection_data_summary.json"),
            hardware_benchmarks=_load_json_if_exists(reports_dir / "local_cpu_benchmark.json"),
            illustrative_examples=_discover_existing_figures(Path("outputs/figures")),
            not_measured_reason="Not trained locally due to CPU/dependency constraints.",
        )
        save_evaluation_report(std_report, output_dir=reports_dir, basename="evaluation_report")

    print(json.dumps(unified_out, indent=2))


if __name__ == "__main__":
    main()
