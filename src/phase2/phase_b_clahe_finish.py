"""Finish 160x160 CLAHE image cache (low-RAM cv2-only step), extract features if RAM allows, and train B2a_clahe_160 head."""

from __future__ import annotations

import csv
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from src.data.preprocessing import load_image_rgb, resize_image
from src.utils.resource_monitor import ResourceMonitor, configure_cpu_environment


def finish_clahe_pngs() -> None:
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=350.0)
    raw_dir = Path("data/raw")
    sub = Path("outputs/phase2/cache/160x160_sq_clahe")
    sub.mkdir(parents=True, exist_ok=True)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    built = 0
    for sp in ("train", "val"):
        with open(Path("data/splits") / f"{sp}.csv", "r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                stem = Path(row["image_rel_path"]).stem
                out_png = sub / f"{stem}.png"
                if out_png.is_file():
                    continue
                rgb, _, _ = load_image_rgb(raw_dir / row["image_rel_path"])
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                eq = clahe.apply(gray)
                rgb_eq = np.stack([eq, eq, eq], axis=-1)
                resized, _ = resize_image(rgb_eq, target_size=(160, 160), keep_aspect_ratio=False)
                bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
                tmp = sub / f"{stem}.tmp.png"
                cv2.imwrite(str(tmp), bgr)
                os.replace(tmp, out_png)
                del rgb, gray, eq, rgb_eq, resized, bgr
                built += 1
                if built % 50 == 0:
                    gc.collect()
                    chk = rm.check()
                    if chk.should_stop:
                        raise MemoryError(chk.reason or "RAM threshold exceeded during CLAHE cache.")
    print(f"CLAHE PNG cache complete (newly built={built}).")


if __name__ == "__main__":
    finish_clahe_pngs()
