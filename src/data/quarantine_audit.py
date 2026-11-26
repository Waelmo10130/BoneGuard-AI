"""Quarantine enforcement and leakage-control audit for BoneGuard AI."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.data.splitting import DuplicatePair, verify_zero_leakage

QUARANTINED_IMAGE_IDS: List[str] = [
    "IMG000591.jpeg",
    "IMG003456.jpeg",
    "IMG000707.jpeg",
    "IMG003346.jpeg",
]


def run_quarantine_enforcement_audit(
    splits_dir: Path = Path("data/splits"),
    quarantine_dir: Path = Path("data/quarantine"),
    detection_dir: Path = Path("data/processed/detection"),
    output_path: Path = Path("outputs/reports/quarantine_enforcement_report.json"),
) -> Dict[str, Any]:
    """Verify quarantine exclusion and leakage guarantees across all active manifests."""
    full_df = pd.read_csv(splits_dir / "full_metadata.csv")
    q_df = pd.read_csv(splits_dir / "quarantined_samples.csv")

    quarantine_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(splits_dir / "quarantined_samples.csv", quarantine_dir / "quarantined_samples.csv")

    split_dfs: Dict[str, pd.DataFrame] = {}
    split_checks: Dict[str, Any] = {}
    q_set = set(QUARANTINED_IMAGE_IDS)
    q_stems = {Path(x).stem for x in QUARANTINED_IMAGE_IDS}

    for sp in ("train", "val", "test"):
        df_sp = pd.read_csv(splits_dir / f"{sp}.csv")
        split_dfs[sp] = df_sp
        hits = sorted(set(df_sp["image_id"].astype(str)).intersection(q_set))
        split_checks[sp] = {
            "rows": int(len(df_sp)),
            "unique_groups": int(df_sp["group_id"].nunique()),
            "class_3_counts": {k: int(v) for k, v in df_sp["target_3class"].value_counts().items()},
            "quarantined_hits": hits,
            "clean": len(hits) == 0,
        }

    # Detection directory check
    det_image_hits: List[str] = []
    det_label_hits: List[str] = []
    det_image_count = 0
    det_label_count = 0
    if detection_dir.is_dir():
        for p in (detection_dir / "images").rglob("*"):
            if p.is_file():
                det_image_count += 1
                if p.name in q_set or p.stem in q_stems:
                    det_image_hits.append(str(p))
        for p in (detection_dir / "labels").rglob("*.txt"):
            if p.is_file():
                det_label_count += 1
                if p.stem in q_stems:
                    det_label_hits.append(str(p))

    det_summary_path = Path("outputs/reports/detection_data_summary.json")
    det_summary_count = None
    if det_summary_path.is_file():
        with det_summary_path.open("r", encoding="utf-8") as fh:
            det_sum = json.load(fh)
        det_summary_count = det_sum.get("totals", {}).get("exported_images")

    # Leakage verification using stored hashes in full_metadata.csv
    # Reconstruct exact SHA-256 pairs from full_metadata.csv
    active_df = full_df[full_df["split"].isin(["train", "val", "test"])].copy()
    dup_pairs: List[DuplicatePair] = []
    for _, grp in active_df.groupby("sha256"):
        ids = grp["image_id"].astype(str).tolist()
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                dup_pairs.append(DuplicatePair(ids[i], ids[j], "exact_sha256", 0))

    leak_res = verify_zero_leakage(full_df, duplicate_pairs=dup_pairs)

    # Check dhash cross-split leakage across active splits
    dhash_by_split: Dict[str, set] = {}
    for sp, df_sp in split_dfs.items():
        dhash_by_split[sp] = set(df_sp["dhash"].astype(str))
    dhash_exact_cross = (
        len(dhash_by_split["train"] & dhash_by_split["val"])
        + len(dhash_by_split["train"] & dhash_by_split["test"])
        + len(dhash_by_split["val"] & dhash_by_split["test"])
    )

    all_clean = (
        all(v["clean"] for v in split_checks.values())
        and len(det_image_hits) == 0
        and len(det_label_hits) == 0
        and bool(leak_res.get("verified_zero_leakage"))
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if all_clean else "FAIL",
        "raw_total_images": int(len(full_df)),
        "active_total_images": int(len(active_df)),
        "quarantined_count": int(len(q_df)),
        "quarantined_image_ids": sorted(q_df["image_id"].astype(str).tolist()),
        "expected_quarantined_image_ids": sorted(QUARANTINED_IMAGE_IDS),
        "quarantine_manifest_match": sorted(q_df["image_id"].astype(str).tolist()) == sorted(QUARANTINED_IMAGE_IDS),
        "classification_splits": split_checks,
        "detection_manifest": {
            "processed_dir": str(detection_dir),
            "exported_images_on_disk": det_image_count,
            "exported_labels_on_disk": det_label_count,
            "detection_data_summary_exported_images": det_summary_count,
            "quarantined_image_hits": det_image_hits,
            "quarantined_label_hits": det_label_hits,
            "clean": len(det_image_hits) == 0 and len(det_label_hits) == 0,
            "historical_3746_vs_3742_note": (
                "An earlier evaluation_report.json and btxrd_dataset_audit.json snapshot recorded 3,746 "
                "prior to quarantine exclusion; current data/splits/ (2620+561+561=3742) and "
                "data/processed/detection/ (3742) consistently exclude all 4 quarantined images."
            ),
        },
        "leakage_control": {
            **leak_res,
            "exact_dhash_string_cross_split": int(dhash_exact_cross),
            "patient_id_disclaimer": (
                "BTXRD dataset.xlsx contains NO verified patient_id column. Separation is verified at "
                "the duplicate/perceptual-hash/contiguous-series group level (duplicate_and_series), "
                "NOT verified patient-level separation."
            ),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


if __name__ == "__main__":
    res = run_quarantine_enforcement_audit()
    print(json.dumps(res, indent=2))
