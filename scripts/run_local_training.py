"""Unified local CPU training entrypoint for BoneGuard AI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.resource_monitor import configure_cpu_environment

configure_cpu_environment(num_threads=2, num_interop_threads=1)

import yaml

from src.classification.local_cpu_runner import run_local_classification_suite
from src.segmentation.train import train_segmentation
from src.utils.logging import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="BoneGuard AI — Local CPU Training Runner")
    parser.add_argument("--profile", type=str, default="low_ram_cpu", choices=["low_ram_cpu"])
    parser.add_argument(
        "--task",
        type=str,
        default="classification",
        choices=["classification", "segmentation", "detection", "all"],
    )
    parser.add_argument("--resume", type=str, default="auto", help="'auto' or explicit checkpoint path.")
    parser.add_argument("--skip-finetune", action="store_true", help="Skip E5 partial fine-tuning.")
    parser.add_argument("--seg-epochs", type=int, default=None, help="Override segmentation epochs.")
    args = parser.parse_args()

    profile_path = Path("configs/cpu_low_ram.yaml")
    with open(profile_path, "r", encoding="utf-8") as fh:
        prof = yaml.safe_load(fh) or {}

    logger = get_logger("boneguard.local_training", log_file=Path("logs/local_training.log"))
    resume_auto = str(args.resume).strip().lower() == "auto"

    results: Dict[str, Any] = {"profile": args.profile, "task": args.task, "device": "cpu"}

    if args.task in ("classification", "all"):
        logger.info("Running local CPU classification suite (E1-E7)...")
        cls_summary = run_local_classification_suite(
            profile_cfg_path=profile_path,
            resume_auto=resume_auto,
            run_partial_finetune=not args.skip_finetune,
        )
        results["classification"] = cls_summary

    if args.task in ("segmentation", "all"):
        seg_cfg = prof.get("segmentation", {})
        logger.info("Running low-RAM CPU U-Net segmentation (PurePyTorchUNet, base_channels=%s, imgsz=%s, bs=%s)...",
                    seg_cfg.get("base_channels", 8), seg_cfg.get("image_size", [128, 128]), seg_cfg.get("batch_size", 1))
        seg_summary = train_segmentation(
            config_path="configs/segmentation.yaml",
            epochs_override=args.seg_epochs or int(seg_cfg.get("epochs", 4)),
            batch_size_override=int(seg_cfg.get("batch_size", 1)),
            imgsz_override="128x128",
            encoder_override=str(seg_cfg.get("encoder_name", "pure_pytorch_unet")),
            lr_override=float(seg_cfg.get("learning_rate", 1e-3)),
            device_override="cpu",
            resume_path=args.resume,
            no_pretrained=True,
            skip_test=True,
            base_channels_override=int(seg_cfg.get("base_channels", 8)),
            include_normals_override=bool(seg_cfg.get("include_normals", False)),
            resource_monitor_cfg=prof.get("resource_monitor"),
        )
        results["segmentation"] = seg_summary

    if args.task in ("detection", "all"):
        try:
            import ultralytics  # type: ignore[import-not-found]  # noqa: F401
            has_yolo = True
        except ImportError:
            has_yolo = False

        if not has_yolo:
            msg = (
                "Detection status: NOT TRAINED. 'ultralytics' is not installed in .venv and "
                "YOLOv8 training on 2-core Intel i5-6300U CPU is impractical. "
                "Detection annotations (3,742 images, 2,322 boxes) are preserved in data/processed/detection/. "
                "To train when ultralytics is installed: "
                "python -m src.detection.train --config configs/detection.yaml --imgsz 320 --batch 1 --workers 0 --device cpu --epochs 5"
            )
            logger.warning(msg)
            results["detection"] = {"status": "NOT_TRAINED", "reason": msg}
        else:
            from src.detection.train import load_detection_config, train_detector

            det_prof = prof.get("detection", {})
            det_cfg = load_detection_config("configs/detection.yaml")
            det_res = train_detector(
                config=det_cfg,
                epochs_override=int(det_prof.get("epochs", 5)),
                batch_override=int(det_prof.get("batch", 1)),
                imgsz_override=int(det_prof.get("imgsz", 320)),
                device_override="cpu",
                workers_override=0,
                resume_override=True if resume_auto else None,
            )
            results["detection"] = det_res

    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
