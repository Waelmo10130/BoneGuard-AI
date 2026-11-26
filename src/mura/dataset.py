"""Stanford MURA-v1.1 dataset loader for auxiliary musculoskeletal X-ray pretraining.

IMPORTANT SCOPE & LABEL ISOLATION RULES:
- MURA contains binary labels ONLY: Normal (0) and Abnormal (1).
- NEVER map MURA `Abnormal` to BTXRD `Benign` or `Malignant`.
- NEVER mix MURA samples into BTXRD validation or test splits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import (
    DEFAULT_IMAGE_SIZE,
    build_eval_transform,
    build_train_transform,
    load_image_rgb,
)

MURA_REGISTRATION_URL = "https://aimi.stanford.edu/datasets/mura-msk-xrays"
MURA_COMPETITION_URL = "https://stanfordmlgroup.github.io/competitions/mura/"
MURA_CLASS_NAMES: Tuple[str, ...] = ("Normal", "Abnormal")
MURA_CLASS_TO_IDX: Dict[str, int] = {"Normal": 0, "Abnormal": 1}
MURA_BODY_PARTS: Tuple[str, ...] = (
    "XR_ELBOW",
    "XR_FINGER",
    "XR_FOREARM",
    "XR_HAND",
    "XR_HUMERUS",
    "XR_SHOULDER",
    "XR_WRIST",
)


class MURADataMissingError(FileNotFoundError):
    """Raised when Stanford MURA-v1.1 files are not present locally."""


def format_mura_access_instructions(mura_dir: Union[str, Path]) -> str:
    """Return clear download/registration instructions when MURA files are absent."""
    return (
        f"Stanford MURA-v1.1 dataset not found at '{Path(mura_dir)}'.\n"
        "Stanford MURA cannot be redistributed automatically and requires registration "
        "and agreement to the Stanford AIMI Research Use Agreement:\n"
        f"  1. Register/download at: {MURA_REGISTRATION_URL}\n"
        f"  2. Competition & format docs: {MURA_COMPETITION_URL}\n"
        "  3. Extract MURA-v1.1 into data/raw/mura/MURA-v1.1/ containing:\n"
        "     - train_image_paths.csv\n"
        "     - train_labeled_studies.csv\n"
        "     - valid_image_paths.csv\n"
        "     - valid_labeled_studies.csv\n"
        "     - train/ and valid/ study directories."
    )


def resolve_mura_root(mura_dir: Union[str, Path]) -> Path:
    """Resolve the MURA-v1.1 root directory and verify required CSV manifests exist."""
    base = Path(mura_dir)
    candidates = [base, base / "MURA-v1.1"]
    for cand in candidates:
        if (cand / "train_image_paths.csv").is_file() and (
            cand / "valid_image_paths.csv"
        ).is_file():
            return cand
    raise MURADataMissingError(format_mura_access_instructions(mura_dir))


def parse_mura_path_metadata(rel_path: str) -> Dict[str, str]:
    """Parse body_part, patient_id, study_id, and study_key from a MURA image path."""
    norm = rel_path.replace("\\", "/").strip()
    parts = [p for p in norm.split("/") if p]

    body_part = "UNKNOWN"
    patient_id = "UNKNOWN"
    study_folder = "UNKNOWN"
    for i, part in enumerate(parts):
        if part.startswith("XR_"):
            body_part = part
            if i + 1 < len(parts):
                patient_id = parts[i + 1]
            if i + 2 < len(parts):
                study_folder = parts[i + 2]
            break

    study_id = f"{body_part}/{patient_id}/{study_folder}"
    # Canonical study prefix matching MURA-v1.1/{split}/XR_*/patient*/study*/
    study_dir = "/".join(parts[:-1]) + "/"
    return {
        "body_part": body_part,
        "patient_id": f"{body_part}/{patient_id}",
        "study_id": study_id,
        "study_dir": study_dir,
    }


def _resolve_image_file(root: Path, raw_rel: str) -> Path:
    """Resolve an image path from MURA CSVs relative to root or root.parent."""
    clean = raw_rel.replace("\\", "/").strip()
    p1 = root / clean
    if p1.is_file():
        return p1
    if clean.startswith("MURA-v1.1/"):
        p2 = root / clean[len("MURA-v1.1/") :]
        if p2.is_file():
            return p2
        p3 = root.parent / clean
        if p3.is_file():
            return p3
    return p1


def load_mura_manifest(
    mura_dir: Union[str, Path],
    split: str = "train",
    verify_files: bool = False,
) -> pd.DataFrame:
    """Load official MURA-v1.1 CSV manifests into a clean DataFrame.

    Args:
        mura_dir: Path to MURA-v1.1 directory (or parent containing MURA-v1.1/).
        split: 'train' or 'valid'.
        verify_files: If True, drops rows whose image file is missing on disk.
    """
    if split not in ("train", "valid"):
        raise ValueError(f"MURA split must be 'train' or 'valid', got {split!r}")

    root = resolve_mura_root(mura_dir)
    paths_csv = root / f"{split}_image_paths.csv"
    studies_csv = root / f"{split}_labeled_studies.csv"

    if not paths_csv.is_file():
        raise MURADataMissingError(format_mura_access_instructions(root))

    paths_df = pd.read_csv(paths_csv, header=None, names=["raw_image_path"])
    study_label_map: Dict[str, int] = {}
    if studies_csv.is_file():
        studies_df = pd.read_csv(studies_csv, header=None, names=["study_path", "label"])
        for _, row in studies_df.iterrows():
            key = str(row["study_path"]).replace("\\", "/").strip().rstrip("/") + "/"
            study_label_map[key] = int(row["label"])

    records: List[Dict[str, object]] = []
    for raw_p in paths_df["raw_image_path"].astype(str):
        meta = parse_mura_path_metadata(raw_p)
        clean_rel = raw_p.replace("\\", "/").strip()
        study_dir_no_prefix = (
            meta["study_dir"][len("MURA-v1.1/") :]
            if meta["study_dir"].startswith("MURA-v1.1/")
            else meta["study_dir"]
        )
        label: Optional[int] = study_label_map.get(meta["study_dir"])
        if label is None:
            label = study_label_map.get(study_dir_no_prefix)
        if label is None:
            # Official MURA study folders end with _positive or _negative
            if "_positive" in meta["study_id"]:
                label = 1
            elif "_negative" in meta["study_id"]:
                label = 0
            else:
                raise ValueError(f"Cannot resolve binary Normal/Abnormal label for {raw_p!r}")

        if label not in (0, 1):
            raise ValueError(f"MURA label must be 0 or 1, got {label!r} for {raw_p!r}")

        abs_path = _resolve_image_file(root, clean_rel)
        if verify_files and not abs_path.is_file():
            continue

        records.append(
            {
                "image_path": str(abs_path),
                "raw_rel_path": clean_rel,
                "label": int(label),
                "label_name": MURA_CLASS_NAMES[int(label)],
                "body_part": meta["body_part"],
                "patient_id": meta["patient_id"],
                "study_id": meta["study_id"],
            }
        )

    return pd.DataFrame(records)


class MURADataset(Dataset):
    """PyTorch Dataset for Stanford MURA-v1.1 Normal(0)/Abnormal(1) or SSL pretraining."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        mode: str = "supervised",
        transform: Optional[Callable[[np.ndarray], torch.Tensor]] = None,
        ssl_transform: Optional[Callable[[np.ndarray], torch.Tensor]] = None,
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        keep_aspect_ratio: bool = False,
        return_metadata: bool = False,
    ) -> None:
        if mode not in ("supervised", "ssl"):
            raise ValueError(f"MURADataset mode must be 'supervised' or 'ssl', got {mode!r}")

        self.df = manifest_df.reset_index(drop=True)
        self.mode = mode
        self.return_metadata = return_metadata
        self.transform = transform or build_eval_transform(
            image_size=image_size, keep_aspect_ratio=keep_aspect_ratio
        )
        self.ssl_transform = ssl_transform or build_train_transform(
            image_size=image_size, keep_aspect_ratio=keep_aspect_ratio
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        rgb, (orig_w, orig_h), orig_mode = load_image_rgb(row["image_path"])
        label = int(row["label"])

        if self.mode == "ssl":
            view1 = self.ssl_transform(rgb)
            view2 = self.ssl_transform(rgb)
            if not self.return_metadata:
                return (view1, view2), label
            meta = {
                "study_id": str(row["study_id"]),
                "patient_id": str(row["patient_id"]),
                "body_part": str(row["body_part"]),
                "orig_width": orig_w,
                "orig_height": orig_h,
                "orig_mode": orig_mode,
            }
            return (view1, view2), label, meta

        tensor = self.transform(rgb)
        if not self.return_metadata:
            return tensor, label
        meta = {
            "image_path": str(row["image_path"]),
            "study_id": str(row["study_id"]),
            "patient_id": str(row["patient_id"]),
            "body_part": str(row["body_part"]),
            "label_name": str(row["label_name"]),
            "orig_width": orig_w,
            "orig_height": orig_h,
            "orig_mode": orig_mode,
        }
        return tensor, label, meta
