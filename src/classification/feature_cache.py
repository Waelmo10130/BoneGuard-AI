"""Disk-backed image and feature caching with resume and RAM monitoring for CPU training."""

from __future__ import annotations

import gc
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

from src.classification.roi import crop_oracle_roi
from src.data.annotations import CLASS_3_TO_IDX
from src.data.preprocessing import load_image_rgb, normalize_to_tensor, resize_image
from src.utils.resource_monitor import ResourceMonitor, atomic_torch_save

logger = logging.getLogger("boneguard.classification.feature_cache")


def ensure_disk_image_cache(
    split_csv: Path,
    raw_dir: Path,
    cache_dir: Path,
    image_size: Tuple[int, int] = (160, 160),
    roi_mode: str = "none",
    roi_padding: float = 0.25,
    normal_center_fraction: float = 0.80,
    resource_monitor: Optional[ResourceMonitor] = None,
) -> Path:
    """Resize images once to disk PNGs one-by-one without loading the dataset into RAM."""
    mode_tag = "oracle_roi" if roi_mode == "oracle_roi" else "sq"
    sub = cache_dir / f"{image_size[0]}x{image_size[1]}_{mode_tag}"
    sub.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(split_csv)
    built = 0
    for idx, row in df.iterrows():
        rel = str(row["image_rel_path"])
        stem = Path(rel).stem
        out_png = sub / f"{stem}.png"
        if out_png.is_file():
            continue

        rgb, _, _ = load_image_rgb(raw_dir / rel)
        if roi_mode == "oracle_roi":
            ann_rel = row.get("annotation_rel_path")
            ann_path = (
                raw_dir / str(ann_rel)
                if ann_rel is not None and str(ann_rel).strip()
                else raw_dir / "Annotations" / f"{stem}.json"
            )
            rgb, _ = crop_oracle_roi(
                rgb,
                ann_path=ann_path,
                base_margin=roi_padding,
                jitter=0.0,
                is_train=False,
                normal_center_fraction=normal_center_fraction,
            )

        resized, _ = resize_image(rgb, target_size=image_size, keep_aspect_ratio=False)
        bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        tmp_png = sub / f"{stem}.tmp.png"
        cv2.imwrite(str(tmp_png), bgr)
        os.replace(tmp_png, out_png)
        built += 1

        if resource_monitor is not None and (built % 50 == 0):
            chk = resource_monitor.check()
            if chk.should_stop:
                raise MemoryError(chk.reason or "RAM threshold exceeded during disk cache build.")

    if built > 0:
        logger.info("Built %d cached %s PNGs in %s", built, mode_tag, sub)
    return sub


def extract_and_cache_backbone_features(
    model: Any,
    backbone_name: str,
    split_name: str,
    split_csv: Path,
    raw_dir: Path,
    image_cache_subdir: Path,
    feature_cache_dir: Path,
    image_size: Tuple[int, int] = (160, 160),
    roi_mode: str = "none",
    batch_size: int = 2,
    resource_monitor: Optional[ResourceMonitor] = None,
) -> Path:
    """Extract frozen backbone embeddings to a disk ``.npz`` file with partial-shard resume."""
    mode_tag = "oracle_roi" if roi_mode == "oracle_roi" else "full"
    feature_cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = feature_cache_dir / f"{backbone_name}_{mode_tag}_{image_size[0]}x{image_size[1]}_{split_name}.npz"
    partial_pt = feature_cache_dir / f"{backbone_name}_{mode_tag}_{image_size[0]}x{image_size[1]}_{split_name}.partial.pt"

    if out_npz.is_file():
        return out_npz

    df = pd.read_csv(split_csv)
    n = len(df)
    labels = df["target_3class"].map(CLASS_3_TO_IDX).to_numpy(dtype=np.int64)
    image_ids = df["image_id"].astype(str).tolist()

    start_idx = 0
    feat_chunks = []
    if partial_pt.is_file():
        try:
            saved = torch.load(partial_pt, map_location="cpu", weights_only=False)
            start_idx = int(saved.get("next_idx", 0))
            if "features" in saved:
                feat_chunks.append(np.asarray(saved["features"], dtype=np.float32))
            logger.info("Resuming feature extraction for %s/%s from idx %d/%d", backbone_name, split_name, start_idx, n)
        except Exception:
            start_idx = 0
            feat_chunks = []

    model.eval()
    bs = max(1, int(batch_size))
    t0 = time.perf_counter()

    with torch.no_grad():
        for i in range(start_idx, n, bs):
            end_i = min(n, i + bs)
            tensors = []
            for j in range(i, end_i):
                rel = str(df.iloc[j]["image_rel_path"])
                stem = Path(rel).stem
                cached_png = image_cache_subdir / f"{stem}.png"
                if cached_png.is_file():
                    bgr = cv2.imread(str(cached_png), cv2.IMREAD_COLOR)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                else:
                    rgb, _, _ = load_image_rgb(raw_dir / rel)
                    rgb, _ = resize_image(rgb, target_size=image_size, keep_aspect_ratio=False)
                tensors.append(normalize_to_tensor(rgb))

            batch_t = torch.stack(tensors, dim=0)
            feats = model.extract_features(batch_t).cpu().numpy().astype(np.float32)
            feat_chunks.append(feats)
            del tensors, batch_t, feats

            if (end_i % 200 == 0) or (resource_monitor is not None and (end_i % 100 == 0)):
                if resource_monitor is not None:
                    chk = resource_monitor.check()
                    if chk.should_stop:
                        merged_partial = np.concatenate(feat_chunks, axis=0)
                        atomic_torch_save({"next_idx": end_i, "features": merged_partial}, partial_pt)
                        raise MemoryError(chk.reason or "RAM threshold exceeded during feature extraction.")
                merged_partial = np.concatenate(feat_chunks, axis=0)
                atomic_torch_save({"next_idx": end_i, "features": merged_partial}, partial_pt)
                feat_chunks = [merged_partial]
                gc.collect()

    all_feats = np.concatenate(feat_chunks, axis=0) if feat_chunks else np.zeros((0, 1), dtype=np.float32)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, features=all_feats, labels=labels, image_ids=np.asarray(image_ids))
    os.replace(tmp_npz, out_npz)
    if partial_pt.is_file():
        try:
            partial_pt.unlink()
        except OSError:
            pass

    elapsed = time.perf_counter() - t0
    logger.info(
        "Cached %s features (%s, %s): shape=%s in %.2fs -> %s",
        backbone_name,
        mode_tag,
        split_name,
        all_feats.shape,
        elapsed,
        out_npz,
    )
    return out_npz
