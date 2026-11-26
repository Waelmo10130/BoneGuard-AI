"""Duplicate detection, leakage-free grouping, and stratified splitting for BTXRD.

NOTE ON PATIENT IDENTIFIERS:
`data/raw/dataset.xlsx` does NOT contain an explicit `patient_id` column.
However, consecutive `image_id` rows frequently represent multi-view radiographs
(e.g., frontal + lateral + oblique) from the same patient study sharing identical
`(center, age, gender, target_3class, anatomical_region)` metadata.

To prevent train/val/test leakage, this module combines:
1. Exact SHA-256 file hash grouping.
2. Perceptual difference-hash (dHash) near-duplicate clustering (Hamming <= threshold).
3. Consecutive clinical-series grouping on `(center, age, gender, target_3class,
   anatomical_region)` (configurable via `group_strategy`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dct

try:
    import cv2
except ImportError:  # pragma: no cover - PIL fallback when OpenCV is absent
    cv2 = None

from src.data.annotations import load_metadata_table
from src.data.preprocessing import load_image_rgb

# Precomputed popcount lookup table for fast vectorized uint8 Hamming distance
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class UnionFind:
    """Disjoint-set data structure for clustering duplicates and multi-view series."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


@dataclass(frozen=True)
class DuplicatePair:
    """Represents an exact or perceptual near-duplicate image pair."""

    image_a: str
    image_b: str
    match_type: str  # "exact_sha256" or "near_dhash"
    hamming_distance: int


def compute_sha256(path: Union[str, Path]) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image_rgb: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit perceptual hash (2D DCT pHash) from an image array.

    Using 2D DCT low-frequency AC components (excluding DC) avoids false
    collisions on dark-background radiographs where horizontal-only dHash
    collapses vertical bone profiles to identical bit patterns.
    """
    if image_rgb.ndim == 3:
        if cv2 is not None:
            gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        else:
            gray = np.asarray(Image.fromarray(image_rgb).convert("L"), dtype=np.uint8)
    else:
        gray = image_rgb

    dct_input_size = hash_size * 4
    if cv2 is not None:
        resized = cv2.resize(
            gray, (dct_input_size, dct_input_size), interpolation=cv2.INTER_AREA
        )
    else:
        resized = np.asarray(
            Image.fromarray(gray).resize(
                (dct_input_size, dct_input_size), resample=Image.Resampling.BOX
            ),
            dtype=np.uint8,
        )

    coeffs = dct(dct(resized.astype(np.float32), axis=0, norm="ortho"), axis=1, norm="ortho")
    low_freq = coeffs[:hash_size, :hash_size].flatten()
    median_ac = float(np.median(low_freq[1:])) if low_freq.size > 1 else 0.0
    bits = low_freq > median_ac
    bits[0] = False
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def compute_dhash_from_path(path: Union[str, Path], hash_size: int = 8) -> int:
    """Fast 64-bit perceptual hash directly from an image file using JPEG draft decoding."""
    with Image.open(path) as im:
        try:
            im.draft("L", (128, 128))
        except Exception:
            pass
        gray = np.asarray(im.convert("L"), dtype=np.uint8)
    return compute_dhash(gray, hash_size=hash_size)


def dhash_hex(dhash_int: int) -> str:
    """Format a 64-bit integer perceptual hash as a zero-padded 16-char hex string."""
    return f"{dhash_int:016x}"


def compute_image_hashes(
    df: pd.DataFrame,
    raw_dir: Union[str, Path] = "data/raw",
) -> Tuple[List[str], List[int]]:
    """Compute SHA-256 and 64-bit perceptual hash for every row in metadata DataFrame."""
    raw_path = Path(raw_dir)
    sha_list: List[str] = []
    dhash_list: List[int] = []
    for rel_path in df["image_rel_path"]:
        img_path = raw_path / rel_path
        sha_list.append(compute_sha256(img_path))
        dhash_list.append(compute_dhash_from_path(img_path))
    return sha_list, dhash_list


def find_duplicate_pairs(
    image_ids: Sequence[str],
    sha_list: Sequence[str],
    dhash_list: Sequence[int],
    dhash_threshold: int = 4,
) -> List[DuplicatePair]:
    """Identify all exact SHA-256 and perceptual dHash near-duplicate pairs."""
    n = len(image_ids)
    pairs: List[DuplicatePair] = []

    # Exact SHA-256 matches
    sha_groups: Dict[str, List[int]] = defaultdict(list)
    for idx, sha in enumerate(sha_list):
        sha_groups[sha].append(idx)

    seen_exact = set()
    for idxs in sha_groups.values():
        if len(idxs) > 1:
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    a, b = idxs[i], idxs[j]
                    seen_exact.add((a, b))
                    pairs.append(
                        DuplicatePair(
                            image_a=image_ids[a],
                            image_b=image_ids[b],
                            match_type="exact_sha256",
                            hamming_distance=0,
                        )
                    )

    # Vectorized pairwise 64-bit Hamming distance via uint64 -> 8 uint8 bytes
    if n > 1 and dhash_threshold >= 0:
        hashes_u64 = np.asarray(dhash_list, dtype=np.uint64)
        bytes_view = hashes_u64.view(np.uint8).reshape(n, 8)
        # Process in chunks to keep peak memory tiny
        chunk_size = 512
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            xor_bytes = np.bitwise_xor(bytes_view[start:end, None, :], bytes_view[None, :, :])
            dists = _POPCOUNT_LUT[xor_bytes].sum(axis=2)  # shape: (end-start, n)
            rows_idx, cols_idx = np.where(dists <= dhash_threshold)
            for r_off, j in zip(rows_idx.tolist(), cols_idx.tolist()):
                i = start + r_off
                if j <= i or (i, j) in seen_exact:
                    continue
                pairs.append(
                    DuplicatePair(
                        image_a=image_ids[i],
                        image_b=image_ids[j],
                        match_type="near_dhash",
                        hamming_distance=int(dists[r_off, j]),
                    )
                )
    return pairs


def assign_leakage_groups(
    df: pd.DataFrame,
    duplicate_pairs: Sequence[DuplicatePair],
    group_strategy: str = "duplicate_and_series",
) -> List[str]:
    """Assign each row a leakage-prevention group_id via Union-Find.

    Args:
        df: Metadata DataFrame sorted or unsorted by image_id.
        duplicate_pairs: Pairs returned by `find_duplicate_pairs`.
        group_strategy:
            - "duplicate_and_series": groups exact/near duplicates AND consecutive
              `image_id` rows sharing `(center, age, gender, target_3class, anatomical_region)`.
            - "duplicate_only": groups only exact/near-duplicate image pairs.
    """
    if group_strategy not in ("duplicate_and_series", "duplicate_only"):
        raise ValueError(f"Unknown group_strategy: {group_strategy!r}")

    n = len(df)
    uf = UnionFind(n)
    id_to_pos = {img_id: pos for pos, img_id in enumerate(df["image_id"].tolist())}

    # 1. Union exact & near-duplicate pairs
    for pair in duplicate_pairs:
        pa = id_to_pos.get(pair.image_a)
        pb = id_to_pos.get(pair.image_b)
        if pa is not None and pb is not None:
            uf.union(pa, pb)

    # 2. Union consecutive multi-view study rows sharing clinical signature
    if group_strategy == "duplicate_and_series":
        order = np.argsort(df["image_id"].to_numpy())
        prev_pos: Optional[int] = None
        prev_sig: Optional[Tuple[object, ...]] = None
        for pos in order.tolist():
            row = df.iloc[pos]
            sig = (
                str(row["center"]),
                str(row["age"]),
                str(row["gender"]),
                str(row["target_3class"]),
                str(row["anatomical_region"]),
            )
            if prev_pos is not None and sig == prev_sig:
                uf.union(prev_pos, pos)
            prev_pos = pos
            prev_sig = sig

    # Canonical group IDs
    roots = [uf.find(i) for i in range(n)]
    root_to_gid: Dict[int, str] = {}
    group_ids: List[str] = []
    for r in roots:
        if r not in root_to_gid:
            root_to_gid[r] = f"GRP{len(root_to_gid) + 1:04d}"
        group_ids.append(root_to_gid[r])
    return group_ids


def stratified_group_split(
    df: pd.DataFrame,
    group_col: str = "group_id",
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.Series:
    """Assign train/val/test splits at the group level preserving class & subtype strata.

    Uses deterministic greedy allocation sorted by rarest primary_subtype group first,
    minimizing normalized L2 error against target split capacities across both
    3-class (`Normal`/`Benign`/`Malignant`), `primary_subtype`, and `center`.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    split_names = ("train", "val", "test")
    rng = np.random.default_rng(seed)

    # Build group records
    groups: Dict[str, pd.DataFrame] = {
        gid: grp for gid, grp in df.groupby(group_col, sort=True)
    }

    total_n = len(df)
    target_totals = np.array(ratios, dtype=np.float64) * total_n

    # Track target counts for 3-class, primary_subtype, and center
    class3_counts = df["target_3class"].value_counts().to_dict()
    subtype_counts = df["primary_subtype"].value_counts().to_dict()
    center_counts = df["center"].astype(str).value_counts().to_dict()

    # Order groups so rarest subtypes & larger groups are placed first (tie-broken by RNG)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(
        key=lambda item: (
            min(subtype_counts.get(s, total_n) for s in item[1]["primary_subtype"]),
            -len(item[1]),
        )
    )

    split_totals = np.zeros(3, dtype=np.float64)
    split_class3 = [defaultdict(int) for _ in range(3)]
    split_subtypes = [defaultdict(int) for _ in range(3)]
    split_centers = [defaultdict(int) for _ in range(3)]
    group_to_split: Dict[str, str] = {}

    for gid, grp in group_items:
        g_size = len(grp)
        g_c3 = grp["target_3class"].value_counts().to_dict()
        g_sub = grp["primary_subtype"].value_counts().to_dict()
        g_ctr = grp["center"].astype(str).value_counts().to_dict()

        best_idx = 0
        best_score = float("inf")

        for s_idx, ratio in enumerate(ratios):
            # Marginal chi-square change: ((cur + v - tgt)^2 - (cur - tgt)^2) / tgt
            tgt_tot = max(1.0, target_totals[s_idx])
            cur_tot = split_totals[s_idx]
            total_delta = g_size * (g_size + 2.0 * (cur_tot - tgt_tot)) / tgt_tot
            over_pen = 10.0 * max(0.0, (cur_tot + g_size - tgt_tot) / tgt_tot)

            c3_delta = 0.0
            for k, v in g_c3.items():
                tgt = max(1.0, class3_counts[k] * ratio)
                cur = split_class3[s_idx][k]
                c3_delta += v * (v + 2.0 * (cur - tgt)) / tgt

            sub_delta = 0.0
            for k, v in g_sub.items():
                tgt = max(1.0, subtype_counts[k] * ratio)
                cur = split_subtypes[s_idx][k]
                sub_delta += v * (v + 2.0 * (cur - tgt)) / tgt

            ctr_delta = 0.0
            for k, v in g_ctr.items():
                tgt = max(1.0, center_counts[k] * ratio)
                cur = split_centers[s_idx][k]
                ctr_delta += v * (v + 2.0 * (cur - tgt)) / tgt

            score = 2.0 * total_delta + over_pen + 3.0 * c3_delta + 2.5 * sub_delta + 0.5 * ctr_delta
            if score < best_score:
                best_score = score
                best_idx = s_idx

        group_to_split[gid] = split_names[best_idx]
        split_totals[best_idx] += g_size
        for k, v in g_c3.items():
            split_class3[best_idx][k] += v
        for k, v in g_sub.items():
            split_subtypes[best_idx][k] += v
        for k, v in g_ctr.items():
            split_centers[best_idx][k] += v

    return df[group_col].map(group_to_split)


def verify_zero_leakage(
    df: pd.DataFrame,
    duplicate_pairs: Sequence[DuplicatePair],
) -> Dict[str, object]:
    """Assert zero group, SHA-256, and near-duplicate leakage across train/val/test."""
    active_splits = {"train", "val", "test"}
    split_by_id = dict(zip(df["image_id"], df["split"]))

    # 1. Group overlap check across active splits
    groups_by_split: Dict[str, set] = defaultdict(set)
    for gid, sp in zip(df["group_id"], df["split"]):
        if sp in active_splits:
            groups_by_split[sp].add(gid)
    overlap_tv = groups_by_split["train"] & groups_by_split["val"]
    overlap_tt = groups_by_split["train"] & groups_by_split["test"]
    overlap_vt = groups_by_split["val"] & groups_by_split["test"]
    assert not (overlap_tv or overlap_tt or overlap_vt), "Group leakage detected across splits!"

    # 2. Exact SHA-256 overlap check across active splits
    sha_by_split: Dict[str, set] = defaultdict(set)
    for sha, sp in zip(df["sha256"], df["split"]):
        if sp in active_splits:
            sha_by_split[sp].add(sha)
    sha_overlap = (
        (sha_by_split["train"] & sha_by_split["val"])
        | (sha_by_split["train"] & sha_by_split["test"])
        | (sha_by_split["val"] & sha_by_split["test"])
    )
    assert not sha_overlap, f"Exact SHA-256 duplicate leakage detected: {len(sha_overlap)}"

    # 3. Near-duplicate dHash cross-split check across active splits
    cross_split_near = [
        p
        for p in duplicate_pairs
        if split_by_id.get(p.image_a) in active_splits
        and split_by_id.get(p.image_b) in active_splits
        and split_by_id[p.image_a] != split_by_id[p.image_b]
    ]
    assert not cross_split_near, (
        f"Near-duplicate dHash leakage detected across splits: {len(cross_split_near)}"
    )

    return {
        "group_overlap_count": 0,
        "sha256_cross_split_count": 0,
        "near_dhash_cross_split_count": 0,
        "verified_zero_leakage": True,
    }


def identify_conflicting_exact_duplicates(df: pd.DataFrame) -> pd.Series:
    """Flag exact SHA-256 duplicate groups whose members carry conflicting labels.

    A cluster is flagged if multiple rows share the exact same `sha256` digest
    yet disagree on `target_3class` or `primary_subtype`. Raw files are never
    modified or relabeled; flagged rows are quarantined out of train/val/test.
    """
    flagged = pd.Series(False, index=df.index, dtype=bool)
    for _, grp in df.groupby("sha256", sort=False):
        if len(grp) <= 1:
            continue
        if grp["target_3class"].nunique() > 1 or grp["primary_subtype"].nunique() > 1:
            flagged.loc[grp.index] = True
    return flagged


def run_splitting_pipeline(
    raw_dir: Union[str, Path] = "data/raw",
    splits_dir: Union[str, Path] = "data/splits",
    dhash_threshold: int = 4,
    group_strategy: str = "duplicate_and_series",
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    quarantine_conflicting_duplicates: bool = True,
) -> Dict[str, object]:
    """Execute end-to-end deduplication, quarantine, grouping, splitting, and export."""
    splits_path = Path(splits_dir)
    splits_path.mkdir(parents=True, exist_ok=True)

    df = load_metadata_table(raw_dir)
    sha_list, dhash_list = compute_image_hashes(df, raw_dir=raw_dir)
    df["sha256"] = sha_list
    df["dhash"] = [dhash_hex(h) for h in dhash_list]

    duplicate_pairs = find_duplicate_pairs(
        image_ids=df["image_id"].tolist(),
        sha_list=sha_list,
        dhash_list=dhash_list,
        dhash_threshold=dhash_threshold,
    )
    df["group_id"] = assign_leakage_groups(
        df, duplicate_pairs=duplicate_pairs, group_strategy=group_strategy
    )

    if quarantine_conflicting_duplicates:
        quarantine_mask = identify_conflicting_exact_duplicates(df)
    else:
        quarantine_mask = pd.Series(False, index=df.index, dtype=bool)

    df["quarantined"] = quarantine_mask.astype(bool)
    df["quarantine_reason"] = np.where(
        df["quarantined"], "exact_sha256_label_conflict", ""
    )

    active_df = df[~df["quarantined"]].copy()
    df["split"] = "quarantined"
    if len(active_df) > 0:
        active_splits = stratified_group_split(
            active_df, group_col="group_id", ratios=ratios, seed=seed
        )
        df.loc[active_df.index, "split"] = active_splits

    leakage_check = verify_zero_leakage(df, duplicate_pairs=duplicate_pairs)

    # Save CSV artifacts (raw files untouched)
    df.to_csv(splits_path / "full_metadata.csv", index=False)
    quarantined_df = df[df["quarantined"]].reset_index(drop=True)
    quarantined_path = splits_path / "quarantined_samples.csv"
    quarantined_df.to_csv(quarantined_path, index=False)

    for split_name in ("train", "val", "test"):
        sub_df = df[df["split"] == split_name].reset_index(drop=True)
        sub_df.to_csv(splits_path / f"{split_name}.csv", index=False)

    exact_pairs = [p for p in duplicate_pairs if p.match_type == "exact_sha256"]
    near_pairs = [p for p in duplicate_pairs if p.match_type == "near_dhash"]
    active_count = int((~df["quarantined"]).sum())

    summary: Dict[str, object] = {
        "seed": seed,
        "ratios_requested": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "dhash_threshold": dhash_threshold,
        "group_strategy": group_strategy,
        "quarantine_conflicting_duplicates": bool(quarantine_conflicting_duplicates),
        "quarantine_policy": (
            "Raw files in data/raw/ are never modified or relabeled. Exact-SHA-256 "
            "duplicate images with conflicting target_3class or primary_subtype labels "
            "are quarantined into data/splits/quarantined_samples.csv and excluded from "
            "train.csv, val.csv, and test.csv."
        ),
        "quarantined_count": int(len(quarantined_df)),
        "quarantined_image_ids": quarantined_df["image_id"].tolist(),
        "quarantined_samples_path": str(quarantined_path),
        "patient_id_limitation": (
            "BTXRD dataset.xlsx contains no explicit patient_id column. "
            "To mitigate multi-view leakage, grouping combines exact SHA-256 hashes, "
            f"perceptual dHash clusters (Hamming <= {dhash_threshold}), and consecutive "
            "image_id clinical series sharing (center, age, gender, target_3class, anatomical_region)."
        ),
        "total_images": int(len(df)),
        "active_images": active_count,
        "unique_groups": int(df.loc[~df["quarantined"], "group_id"].nunique()),
        "exact_sha256_duplicate_pairs": int(len(exact_pairs)),
        "near_dhash_duplicate_pairs": int(len(near_pairs)),
        "leakage_verification": leakage_check,
        "splits": {},
    }

    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        summary["splits"][split_name] = {
            "count": int(len(sub)),
            "fraction": round(len(sub) / max(1, active_count), 4),
            "unique_groups": int(sub["group_id"].nunique()),
            "annotated_count": int(sub["has_annotation"].sum()),
            "class_3_counts": {k: int(v) for k, v in sub["target_3class"].value_counts().items()},
            "subtype_counts": {k: int(v) for k, v in sub["primary_subtype"].value_counts().items()},
            "center_counts": {str(k): int(v) for k, v in sub["center"].value_counts().items()},
        }

    with open(splits_path / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-free BTXRD splits.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--dhash-threshold", type=int, default=4)
    parser.add_argument(
        "--group-strategy",
        default="duplicate_and_series",
        choices=["duplicate_and_series", "duplicate_only"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-quarantine-conflicts",
        action="store_true",
        help="Disable quarantine exclusion of exact-SHA-256 label-conflicting duplicates.",
    )
    args = parser.parse_args()

    summary = run_splitting_pipeline(
        raw_dir=args.raw_dir,
        splits_dir=args.splits_dir,
        dhash_threshold=args.dhash_threshold,
        group_strategy=args.group_strategy,
        seed=args.seed,
        quarantine_conflicting_duplicates=not args.no_quarantine_conflicts,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
