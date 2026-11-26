"""Benchmark local Windows CPU, RAM, and model throughput before full training."""

from __future__ import annotations

import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.resource_monitor import (
    ResourceMonitor,
    atomic_json_save,
    configure_cpu_environment,
    get_memory_snapshot,
)

cpu_env = configure_cpu_environment(num_threads=2, num_interop_threads=1)

import numpy as np
import pandas as pd
import torch
import yaml

from src.classification.model import build_classifier
from src.data.preprocessing import load_image_rgb, normalize_to_tensor, resize_image
from src.segmentation.dataset import BTXRDSegmentationDataset, build_seg_eval_transform
from src.segmentation.model import build_segmentation_model
from src.segmentation.train import CombinedSegmentationLoss
from src.utils.device import get_device_info


def run_benchmark(
    profile_path: Path = Path("configs/cpu_low_ram.yaml"),
    output_path: Path = Path("outputs/reports/local_cpu_benchmark.json"),
    sample_count: int = 32,
    seg_sample_count: int = 16,
) -> Dict[str, Any]:
    with open(profile_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    rm = ResourceMonitor(
        warn_ram_percent=float(cfg.get("resource_monitor", {}).get("warn_ram_percent", 80.0)),
        stop_ram_percent=float(cfg.get("resource_monitor", {}).get("stop_ram_percent", 85.0)),
    )
    snap_start = get_memory_snapshot()
    dev_info = get_device_info("cpu")

    train_csv = Path("data/splits/train.csv")
    raw_dir = Path("data/raw")
    df_train = pd.read_csv(train_csv)
    n_train_total = len(df_train)
    n_val_total = len(pd.read_csv("data/splits/val.csv"))
    sample_df = df_train.head(sample_count)

    # 1. Raw JPEG decode + resize(160x160) benchmark
    t0 = time.perf_counter()
    tensors_160 = []
    for rel in sample_df["image_rel_path"]:
        rgb, _, _ = load_image_rgb(raw_dir / str(rel))
        res, _ = resize_image(rgb, target_size=(160, 160), keep_aspect_ratio=False)
        tensors_160.append(normalize_to_tensor(res))
    decode_sec = time.perf_counter() - t0
    batch_160 = torch.stack(tensors_160, dim=0)
    del tensors_160

    # 2. MobileNetV3-Small frozen feature extraction + 1 partial fine-tune benchmark (bs=2, 160x160)
    mob = build_classifier("mobilenet_v3_small", num_classes=3, pretrained=True, head_hidden_dim=128)
    mob.eval()
    with torch.no_grad():
        t1 = time.perf_counter()
        for i in range(0, len(batch_160), 2):
            _ = mob.extract_features(batch_160[i : i + 2])
        mob_feat_sec = time.perf_counter() - t1

    mob.set_partial_finetune(2)
    mob.train()
    opt_mob = torch.optim.AdamW([p for p in mob.parameters() if p.requires_grad], lr=1e-4)
    crit = torch.nn.CrossEntropyLoss()
    dummy_y = torch.zeros(2, dtype=torch.long)
    t_ft0 = time.perf_counter()
    for i in range(0, min(8, len(batch_160)), 2):
        opt_mob.zero_grad()
        loss = crit(mob(batch_160[i : i + 2]), dummy_y)
        loss.backward()
        opt_mob.step()
    mob_ft_sec = time.perf_counter() - t_ft0
    del mob, opt_mob
    gc.collect()

    # 3. EfficientNet-B0 frozen feature extraction benchmark (bs=2, 160x160)
    eff = build_classifier("efficientnet_b0", num_classes=3, pretrained=True, head_hidden_dim=128)
    eff.eval()
    with torch.no_grad():
        t2 = time.perf_counter()
        for i in range(0, len(batch_160), 2):
            _ = eff.extract_features(batch_160[i : i + 2])
        eff_feat_sec = time.perf_counter() - t2
    del eff, batch_160
    gc.collect()

    # 4. Segmentation PurePyTorchUNet (base_channels=8, 128x128, bs=1) benchmark
    seg_ds = BTXRDSegmentationDataset(
        train_csv,
        raw_dir=raw_dir,
        image_size=(128, 128),
        include_normals=False,
        transform=build_seg_eval_transform((128, 128)),
    )
    n_seg_tumor_train = len(seg_ds)
    seg_model, seg_meta = build_segmentation_model(
        encoder_name="pure_pytorch_unet",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        force_fallback=True,
        base_channels=8,
    )
    seg_opt = torch.optim.AdamW(seg_model.parameters(), lr=1e-3)
    seg_crit = CombinedSegmentationLoss(0.5, 0.5, classes=1)
    seg_model.train()
    t_seg0 = time.perf_counter()
    for idx in range(min(seg_sample_count, len(seg_ds))):
        sx, sm = seg_ds[idx]
        seg_opt.zero_grad()
        out = seg_model(sx.unsqueeze(0))
        loss = seg_crit(out, sm.unsqueeze(0))
        loss.backward()
        seg_opt.step()
    seg_sec = time.perf_counter() - t_seg0
    del seg_model, seg_opt
    gc.collect()

    # 5. Check ultralytics availability for Detection
    try:
        import ultralytics  # type: ignore[import-not-found]
        ultralytics_info = {"installed": True, "version": getattr(ultralytics, "__version__", "unknown")}
    except ImportError as exc:
        ultralytics_info = {
            "installed": False,
            "reason": str(exc),
            "training_feasible": False,
            "note": "ultralytics is not installed in .venv and CPU YOLOv8 training is prohibitive on 2-core i5-6300U; detection remains NOT TRAINED.",
        }

    snap_end = get_memory_snapshot()
    rm.check()

    n_extract_total = n_train_total + n_val_total
    mob_ms_per_img = (mob_feat_sec / sample_count) * 1000.0
    eff_ms_per_img = (eff_feat_sec / sample_count) * 1000.0
    decode_ms_per_img = (decode_sec / sample_count) * 1000.0
    mob_ft_ms_per_img = (mob_ft_sec / min(8, sample_count)) * 1000.0
    seg_ms_per_img = (seg_sec / min(seg_sample_count, n_seg_tumor_train)) * 1000.0

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": dev_info.to_dict(),
        "cpu_env": cpu_env,
        "memory_start": snap_start.to_dict(),
        "memory_end": snap_end.to_dict(),
        "resource_monitor": rm.summary(),
        "dataset_counts": {
            "train_active": n_train_total,
            "val_active": n_val_total,
            "train_plus_val": n_extract_total,
            "seg_train_tumor_only": n_seg_tumor_train,
        },
        "benchmarks": {
            "decode_and_resize_160x160": {
                "samples": sample_count,
                "elapsed_sec": round(decode_sec, 3),
                "ms_per_image": round(decode_ms_per_img, 2),
                "est_one_time_cache_min": round((decode_ms_per_img / 1000.0) * n_extract_total / 60.0, 2),
            },
            "mobilenet_v3_small_frozen_160x160_bs2": {
                "samples": sample_count,
                "elapsed_sec": round(mob_feat_sec, 3),
                "ms_per_image": round(mob_ms_per_img, 2),
                "est_feature_extract_min": round((mob_ms_per_img / 1000.0) * n_extract_total / 60.0, 2),
                "feasible_locally": True,
            },
            "mobilenet_v3_small_partial_finetune_160x160_bs2": {
                "samples": min(8, sample_count),
                "elapsed_sec": round(mob_ft_sec, 3),
                "ms_per_image": round(mob_ft_ms_per_img, 2),
                "est_epoch_min_cached": round((mob_ft_ms_per_img / 1000.0) * n_train_total / 60.0, 2),
                "feasible_locally": True,
            },
            "efficientnet_b0_frozen_160x160_bs2": {
                "samples": sample_count,
                "elapsed_sec": round(eff_feat_sec, 3),
                "ms_per_image": round(eff_ms_per_img, 2),
                "est_feature_extract_min": round((eff_ms_per_img / 1000.0) * n_extract_total / 60.0, 2),
                "feasible_locally": True,
            },
            "segmentation_pure_unet_bc8_128x128_bs1": {
                "samples": min(seg_sample_count, n_seg_tumor_train),
                "elapsed_sec": round(seg_sec, 3),
                "ms_per_image": round(seg_ms_per_img, 2),
                "est_epoch_min_tumor_only": round((seg_ms_per_img / 1000.0) * n_seg_tumor_train / 60.0, 2),
                "feasible_locally": bool((seg_ms_per_img / 1000.0) * n_seg_tumor_train / 60.0 < 15.0),
            },
            "detection_yolov8_cpu": ultralytics_info,
        },
    }
    atomic_json_save(report, output_path)
    return report


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
