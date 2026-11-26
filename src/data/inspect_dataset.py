"""CLI dataset inspection & Phase 1/2 report generator for BoneGuard AI."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:  # pragma: no cover - PIL fallback when OpenCV is absent
    cv2 = None

from src.data.annotations import (
    ANATOMICAL_REGION_COLUMNS,
    ANATOMICAL_SITE_COLUMNS,
    SUBTYPE_NAMES,
    VIEW_COLUMNS,
    load_metadata_table,
    parse_labelme_json,
    shape_to_bbox,
    validate_annotation,
)
from src.data.preprocessing import load_image_rgb, validate_image
from src.data.splitting import (
    compute_dhash_from_path,
    compute_sha256,
    find_duplicate_pairs,
)


def _summarize_numeric(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {}
    return {
        "min": round(float(arr.min()), 2),
        "p05": round(float(np.percentile(arr, 5)), 2),
        "median": round(float(np.median(arr)), 2),
        "mean": round(float(arr.mean()), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(arr.max()), 2),
    }


def _plot_class_distributions(
    df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150)

    # Panel 1: 3-class distribution
    c3_order = ["Normal", "Benign", "Malignant"]
    c3_counts = [int((df["target_3class"] == c).sum()) for c in c3_order]
    colors = ["#4C78A8", "#54A24B", "#E45756"]
    bars1 = axes[0].bar(c3_order, c3_counts, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_title("3-Class Distribution (N={})".format(len(df)), fontweight="bold")
    axes[0].set_ylabel("Image Count")
    axes[0].grid(axis="y", alpha=0.25)
    for b, cnt in zip(bars1, c3_counts):
        pct = 100.0 * cnt / max(1, len(df))
        axes[0].text(
            b.get_x() + b.get_width() / 2.0,
            cnt + 25,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_ylim(0, max(c3_counts) * 1.18)

    # Panel 2: Tumor subtype breakdown
    sub_counts = [int(df[s].sum()) for s in SUBTYPE_NAMES]
    sub_colors = ["#54A24B" if i < 7 else "#E45756" for i in range(len(SUBTYPE_NAMES))]
    y_pos = np.arange(len(SUBTYPE_NAMES))
    bars2 = axes[1].barh(y_pos, sub_counts, color=sub_colors, edgecolor="black", linewidth=0.6)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(SUBTYPE_NAMES, fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_title("Tumor Subtypes (Green=Benign, Red=Malignant)", fontweight="bold")
    axes[1].set_xlabel("Image Count (multi-label flag sum)")
    axes[1].grid(axis="x", alpha=0.25)
    for b, cnt in zip(bars2, sub_counts):
        axes[1].text(cnt + 10, b.get_y() + b.get_height() / 2.0, str(cnt), va="center", fontsize=9)
    axes[1].set_xlim(0, max(sub_counts) * 1.18)

    # Panel 3: Anatomical region & view distribution
    region_counts = {r: int(df[r].sum()) for r in ANATOMICAL_REGION_COLUMNS}
    view_counts = {v: int(df[v].sum()) for v in VIEW_COLUMNS}
    labels = list(region_counts.keys()) + list(view_counts.keys())
    vals = list(region_counts.values()) + list(view_counts.values())
    bar_cols = ["#72B7B2"] * 3 + ["#F58518"] * 3
    x_pos = np.arange(len(labels))
    bars3 = axes[2].bar(x_pos, vals, color=bar_cols, edgecolor="black", linewidth=0.6)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    axes[2].set_title("Anatomical Region & View Distribution", fontweight="bold")
    axes[2].set_ylabel("Image Count")
    axes[2].grid(axis="y", alpha=0.25)
    for b, cnt in zip(bars3, vals):
        axes[2].text(
            b.get_x() + b.get_width() / 2.0,
            cnt + 30,
            str(cnt),
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[2].set_ylim(0, max(vals) * 1.15)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_dimensions_distribution(
    widths: List[int],
    heights: List[int],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    w_arr = np.asarray(widths, dtype=np.float64)
    h_arr = np.asarray(heights, dtype=np.float64)
    aspect = w_arr / np.maximum(h_arr, 1.0)

    axes[0].scatter(w_arr, h_arr, s=6, alpha=0.35, color="#4C78A8")
    axes[0].set_title("Image Width vs Height (pixels)", fontweight="bold")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Height (px)")
    axes[0].grid(alpha=0.25)

    axes[1].hist(w_arr, bins=35, alpha=0.65, label="Width", color="#4C78A8")
    axes[1].hist(h_arr, bins=35, alpha=0.55, label="Height", color="#F58518")
    axes[1].set_title("Width & Height Histograms", fontweight="bold")
    axes[1].set_xlabel("Pixels")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    axes[2].hist(aspect, bins=35, color="#54A24B", alpha=0.8, edgecolor="black", linewidth=0.4)
    axes[2].axvline(1.0, color="red", linestyle="--", linewidth=1.2, label="Square (1.0)")
    axes[2].set_title("Aspect Ratio (Width / Height)", fontweight="bold")
    axes[2].set_xlabel("Aspect Ratio")
    axes[2].set_ylabel("Frequency")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_sample_grid(
    df: pd.DataFrame,
    raw_dir: Path,
    out_path: Path,
) -> None:
    """Create a 3x3 sample grid: 3 Normal, 3 Benign, 3 Malignant with lesion overlays."""
    selected_rows = []
    for cls_name in ("Normal", "Benign", "Malignant"):
        sub = df[df["target_3class"] == cls_name]
        # Prefer diverse primary subtypes when available
        picked_indices = []
        seen_sub = set()
        for idx, row in sub.iterrows():
            st = row["primary_subtype"]
            if st not in seen_sub:
                picked_indices.append(idx)
                seen_sub.add(st)
            if len(picked_indices) == 3:
                break
        if len(picked_indices) < 3:
            for idx in sub.index:
                if idx not in picked_indices:
                    picked_indices.append(idx)
                if len(picked_indices) == 3:
                    break
        for idx in picked_indices:
            selected_rows.append(df.loc[idx])

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 13.5), dpi=150)
    for ax, row in zip(axes.flatten(), selected_rows):
        img_path = raw_dir / str(row["image_rel_path"])
        rgb, _, _ = load_image_rgb(img_path)
        canvas = rgb.copy()

        if bool(row["has_annotation"]):
            ann = parse_labelme_json(raw_dir / str(row["annotation_rel_path"]))
            if cv2 is not None:
                for shape in ann.polygons:
                    if len(shape.points) >= 3:
                        pts = np.round(np.asarray(shape.points, dtype=np.float32)).astype(np.int32)
                        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 255), thickness=4)
                for shape in ann.rectangles:
                    if len(shape.points) >= 2:
                        x1, y1, x2, y2 = shape_to_bbox(shape)
                        cv2.rectangle(
                            canvas,
                            (int(round(x1)), int(round(y1))),
                            (int(round(x2)), int(round(y2))),
                            color=(255, 80, 80),
                            thickness=4,
                        )
            else:
                pil_canvas = Image.fromarray(canvas)
                draw = ImageDraw.Draw(pil_canvas)
                for shape in ann.polygons:
                    if len(shape.points) >= 3:
                        pts = [(round(x), round(y)) for x, y in shape.points]
                        draw.line(pts + [pts[0]], fill=(0, 255, 255), width=4)
                for shape in ann.rectangles:
                    if len(shape.points) >= 2:
                        x1, y1, x2, y2 = shape_to_bbox(shape)
                        draw.rectangle(
                            [round(x1), round(y1), round(x2), round(y2)],
                            outline=(255, 80, 80),
                            width=4,
                        )
                canvas = np.asarray(pil_canvas, dtype=np.uint8)

        ax.imshow(canvas)
        ax.set_title(
            f"{row['image_id']} | {row['target_3class']}\n"
            f"{row['primary_subtype']} ({row['anatomical_site']})",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.axis("off")

    fig.suptitle(
        "BTXRD Sample Radiographs (Red=BBox, Cyan=Polygon Mask)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def inspect_dataset(
    raw_dir: Union[str, Path] = "data/raw",
    reports_dir: Union[str, Path] = "outputs/reports",
    figures_dir: Union[str, Path] = "outputs/figures",
    dhash_threshold: int = 4,
) -> Dict[str, object]:
    """Run full Phase 1/2 validation, duplicate detection, and report generation."""
    raw_path = Path(raw_dir)
    rep_path = Path(reports_dir)
    fig_path = Path(figures_dir)
    rep_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    df = load_metadata_table(raw_path)

    # Check filesystem images & annotations vs metadata
    disk_images = {p.name for p in (raw_path / "images").iterdir() if p.is_file()}
    disk_anns = {p.stem for p in (raw_path / "Annotations").iterdir() if p.is_file()}
    meta_images = set(df["image_id"].tolist())

    missing_images = sorted(meta_images - disk_images)
    orphan_images = sorted(disk_images - meta_images)

    # Validate every image + compute hashes
    invalid_images: List[Dict[str, str]] = []
    widths: List[int] = []
    heights: List[int] = []
    modes: Counter = Counter()
    channels_counter: Counter = Counter()
    exif_counter: Counter = Counter()
    sha_list: List[str] = []
    dhash_list: List[int] = []

    for _, row in df.iterrows():
        img_path = raw_path / str(row["image_rel_path"])
        meta = validate_image(img_path)
        if not meta.is_valid:
            invalid_images.append({"image_id": str(row["image_id"]), "error": meta.error or "invalid"})
            sha_list.append("")
            dhash_list.append(0)
            continue
        widths.append(meta.width)
        heights.append(meta.height)
        modes[meta.mode] += 1
        channels_counter[str(meta.channels)] += 1
        exif_counter[str(meta.exif_orientation)] += 1
        sha_list.append(compute_sha256(img_path))
        dhash_list.append(compute_dhash_from_path(img_path))

    # Duplicate & near-duplicate detection
    valid_mask = [s != "" for s in sha_list]
    valid_ids = [img_id for img_id, ok in zip(df["image_id"].tolist(), valid_mask) if ok]
    valid_shas = [s for s, ok in zip(sha_list, valid_mask) if ok]
    valid_dhashes = [d for d, ok in zip(dhash_list, valid_mask) if ok]
    dup_pairs = find_duplicate_pairs(
        valid_ids, valid_shas, valid_dhashes, dhash_threshold=dhash_threshold
    )

    dup_df = pd.DataFrame(
        [
            {
                "image_a": p.image_a,
                "image_b": p.image_b,
                "match_type": p.match_type,
                "hamming_distance": p.hamming_distance,
            }
            for p in dup_pairs
        ]
    )
    dup_df.to_csv(rep_path / "duplicate_report.csv", index=False)

    # Validate every annotation JSON
    dim_by_id = {
        row["image_id"]: (w, h)
        for row, w, h in zip(
            [r for _, r in df.iterrows() if r["image_id"] in set(valid_ids)],
            widths,
            heights,
        )
    }
    ann_warnings: List[Dict[str, object]] = []
    shape_type_counts: Counter = Counter()
    ann_label_counts: Counter = Counter()
    rect_counts_per_img: List[int] = []
    poly_counts_per_img: List[int] = []
    bbox_areas_rel: List[float] = []

    for _, row in df[df["has_annotation"]].iterrows():
        ann = parse_labelme_json(raw_path / str(row["annotation_rel_path"]))
        w_act, h_act = dim_by_id.get(row["image_id"], (None, None))
        warns = validate_annotation(ann, actual_width=w_act, actual_height=h_act)
        if warns:
            ann_warnings.append({"image_id": row["image_id"], "warnings": warns})
        rect_counts_per_img.append(len(ann.rectangles))
        poly_counts_per_img.append(len(ann.polygons))
        for s in ann.shapes:
            shape_type_counts[s.shape_type] += 1
            ann_label_counts[s.label] += 1
            if s.shape_type == "rectangle" and ann.image_width > 0 and ann.image_height > 0:
                x1, y1, x2, y2 = shape_to_bbox(s, width=ann.image_width, height=ann.image_height)
                area = max(0.0, (x2 - x1) * (y2 - y1)) / (ann.image_width * ann.image_height)
                bbox_areas_rel.append(area)

    # Generate figures
    _plot_class_distributions(df, fig_path / "class_distribution.png")
    _plot_dimensions_distribution(widths, heights, fig_path / "image_dimensions_distribution.png")
    _plot_sample_grid(df, raw_path, fig_path / "sample_grid.png")

    exact_dups = [p for p in dup_pairs if p.match_type == "exact_sha256"]
    near_dups = [p for p in dup_pairs if p.match_type == "near_dhash"]

    report: Dict[str, object] = {
        "total_metadata_rows": int(len(df)),
        "total_images_on_disk": int(len(disk_images)),
        "total_annotations_on_disk": int(len(disk_anns)),
        "missing_images": missing_images,
        "orphan_images": orphan_images,
        "invalid_images_count": int(len(invalid_images)),
        "invalid_images": invalid_images,
        "class_3_distribution": {k: int(v) for k, v in df["target_3class"].value_counts().items()},
        "subtype_flag_counts": {s: int(df[s].sum()) for s in SUBTYPE_NAMES},
        "anatomical_region_counts": {r: int(df[r].sum()) for r in ANATOMICAL_REGION_COLUMNS},
        "anatomical_site_counts": {s: int(df[s].sum()) for s in ANATOMICAL_SITE_COLUMNS},
        "view_counts": {v: int(df[v].sum()) for v in VIEW_COLUMNS},
        "center_counts": {str(k): int(v) for k, v in df["center"].value_counts().items()},
        "gender_counts": {str(k): int(v) for k, v in df["gender"].value_counts().items()},
        "age_summary": _summarize_numeric(df["age"].astype(float).tolist()),
        "image_modes": dict(modes),
        "image_channels": dict(channels_counter),
        "exif_orientations": dict(exif_counter),
        "width_summary": _summarize_numeric(widths),
        "height_summary": _summarize_numeric(heights),
        "aspect_ratio_summary": _summarize_numeric(
            [w / max(1, h) for w, h in zip(widths, heights)]
        ),
        "annotation_statistics": {
            "annotated_images": int(df["has_annotation"].sum()),
            "unannotated_images": int((~df["has_annotation"]).sum()),
            "shape_type_counts": dict(shape_type_counts),
            "annotation_label_counts": dict(ann_label_counts),
            "rectangles_per_annotated_image": _summarize_numeric(rect_counts_per_img),
            "polygons_per_annotated_image": _summarize_numeric(poly_counts_per_img),
            "relative_bbox_area_summary": _summarize_numeric(bbox_areas_rel),
            "annotation_validation_warnings_count": int(len(ann_warnings)),
            "annotation_validation_warnings_sample": ann_warnings[:10],
        },
        "duplicate_summary": {
            "dhash_threshold": dhash_threshold,
            "exact_sha256_pairs": int(len(exact_dups)),
            "near_dhash_pairs": int(len(near_dups)),
            "total_duplicate_or_near_pairs": int(len(dup_pairs)),
        },
        "patient_id_note": (
            "No patient_id column exists in dataset.xlsx; multi-view consecutive studies "
            "share (center, age, gender, target_3class, anatomical_region)."
        ),
    }

    with open(rep_path / "dataset_inspection.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Human-readable Markdown report
    md_lines = [
        "# BoneGuard AI — BTXRD Dataset Inspection Report",
        "",
        "## 1. Integrity & Counts",
        f"- **Metadata rows (`dataset.xlsx`)**: {report['total_metadata_rows']}",
        f"- **Images on disk (`data/raw/images/`)**: {report['total_images_on_disk']}",
        f"- **Annotations on disk (`data/raw/Annotations/`)**: {report['total_annotations_on_disk']}",
        f"- **Missing images**: {len(missing_images)}",
        f"- **Orphan images**: {len(orphan_images)}",
        f"- **Invalid/corrupt images**: {len(invalid_images)}",
        f"- **Image color modes**: {report['image_modes']}",
        f"- **EXIF orientations**: {report['exif_orientations']}",
        "",
        "## 2. Class & Subtype Distribution",
    ]
    for k, v in report["class_3_distribution"].items():
        md_lines.append(f"- **{k}**: {v} ({100.0 * v / len(df):.2f}%)")
    md_lines.append("")
    md_lines.append("### Subtypes (Multi-label flag sums)")
    for k, v in report["subtype_flag_counts"].items():
        md_lines.append(f"- `{k}`: {v}")

    md_lines.extend(
        [
            "",
            "## 3. Image Dimensions Summary",
            f"- **Width (px)**: {report['width_summary']}",
            f"- **Height (px)**: {report['height_summary']}",
            f"- **Aspect ratio (W/H)**: {report['aspect_ratio_summary']}",
            "",
            "## 4. Annotation Statistics",
            f"- **Annotated images**: {report['annotation_statistics']['annotated_images']} (all tumor=1)",
            f"- **Unannotated images**: {report['annotation_statistics']['unannotated_images']} (all normal)",
            f"- **Shape types**: {report['annotation_statistics']['shape_type_counts']}",
            f"- **Validation warnings**: {report['annotation_statistics']['annotation_validation_warnings_count']}",
            "",
            "## 5. Duplicate & Near-Duplicate Report",
            f"- **Exact SHA-256 pairs**: {len(exact_dups)}",
            f"- **Near-duplicate dHash pairs (Hamming <= {dhash_threshold})**: {len(near_dups)}",
            f"- **Full pair table**: `outputs/reports/duplicate_report.csv`",
            "",
            "## 6. Patient Identifier Limitation",
            f"- {report['patient_id_note']}",
            "",
            "## 7. Generated Figures",
            "- `outputs/figures/class_distribution.png`",
            "- `outputs/figures/image_dimensions_distribution.png`",
            "- `outputs/figures/sample_grid.png`",
        ]
    )
    with open(rep_path / "dataset_inspection.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect BTXRD raw dataset.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--reports-dir", default="outputs/reports")
    parser.add_argument("--figures-dir", default="outputs/figures")
    parser.add_argument("--dhash-threshold", type=int, default=4)
    args = parser.parse_args()

    report = inspect_dataset(
        raw_dir=args.raw_dir,
        reports_dir=args.reports_dir,
        figures_dir=args.figures_dir,
        dhash_threshold=args.dhash_threshold,
    )
    print(
        json.dumps(
            {
                "total_metadata_rows": report["total_metadata_rows"],
                "invalid_images_count": report["invalid_images_count"],
                "class_3_distribution": report["class_3_distribution"],
                "image_modes": report["image_modes"],
                "duplicate_summary": report["duplicate_summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
