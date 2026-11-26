"""Phase D Step 1: Comprehensive LabelMe Annotation Audit.

Audits all LabelMe JSON annotations in data/raw/Annotations/, verifies counts
against active/quarantined splits, checks image dimensions without loading huge
arrays into RAM, detects degenerate/out-of-bounds/unmatched shapes, and reports
box/polygon statistics per split and superclass.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from PIL import Image

from src.data.annotations import (
    SUBTYPE_TO_SUPERCLASS,
    extract_detection_boxes,
    parse_labelme_json,
    polygon_to_bbox,
    polygons_to_mask,
    rectangle_to_bbox,
    validate_annotation,
)
from src.utils.resource_monitor import atomic_json_save


def run_annotation_audit(
    raw_dir: Path = Path("data/raw"),
    splits_dir: Path = Path("data/splits"),
    out_path: Path = Path("outputs/phase2/reports/phase_d_annotation_audit.json"),
) -> Dict[str, Any]:
    ann_dir = raw_dir / "Annotations"
    json_files = sorted(ann_dir.glob("*.json"))

    # Load splits + quarantine (keyed by stem, since image_id includes extension like IMG000013.jpeg)
    split_map: Dict[str, str] = {}
    split_target: Dict[str, str] = {}
    for sp in ("train", "val", "test"):
        df = pd.read_csv(splits_dir / f"{sp}.csv")
        for _, r in df.iterrows():
            iid = Path(str(r["image_id"])).stem
            split_map[iid] = sp
            split_target[iid] = str(r["target_3class"])

    q_df = pd.read_csv(splits_dir / "quarantined_samples.csv")
    quarantined_ids = {Path(str(x)).stem for x in q_df["image_id"].tolist()}

    # Check active splits vs annotation existence
    active_tumor_no_json: List[str] = []
    active_normal_with_json: List[str] = []
    split_ann_counts = Counter()
    for sp in ("train", "val", "test"):
        df = pd.read_csv(splits_dir / f"{sp}.csv")
        for _, r in df.iterrows():
            iid = Path(str(r["image_id"])).stem
            has_json = (ann_dir / f"{iid}.json").is_file()
            tgt = str(r["target_3class"])
            if tgt in ("Benign", "Malignant"):
                if not has_json:
                    active_tumor_no_json.append(f"{sp}:{iid}")
                else:
                    split_ann_counts[sp] += 1
            elif has_json:
                active_normal_with_json.append(f"{sp}:{iid}")

    total_rectangles = 0
    total_polygons = 0
    total_other_shapes = 0
    total_extracted_boxes = 0
    active_extracted_boxes = 0
    quarantined_json_ids: List[str] = []
    orphan_json_ids: List[str] = []

    shape_type_counts = Counter()
    raw_label_counts = Counter()
    superclass_box_counts = Counter()
    split_box_counts = Counter()

    issue_counts = Counter()
    issue_examples: Dict[str, List[str]] = defaultdict(list)

    # Box vs polygon parity audit per image
    imgs_rect_ne_poly: List[Dict[str, Any]] = []
    imgs_poly_only_boxes = 0
    imgs_rect_only_boxes = 0
    imgs_zero_extracted_boxes: List[str] = []
    imgs_zero_polygons: List[str] = []

    area_ratios: List[float] = []
    mal_area_ratios: List[float] = []
    ben_area_ratios: List[float] = []
    dim_mismatches: List[Dict[str, Any]] = []
    out_of_bounds_shapes: List[Dict[str, Any]] = []

    for jp in json_files:
        iid = jp.stem
        is_quarantined = iid in quarantined_ids
        sp = split_map.get(iid)
        if is_quarantined:
            quarantined_json_ids.append(iid)
        elif sp is None:
            orphan_json_ids.append(iid)

        ann = parse_labelme_json(jp)
        # Header-only image dimension check
        img_path = raw_dir / "images" / (ann.image_path or f"{iid}.jpeg")
        if not img_path.is_file():
            matches = list((raw_dir / "images").glob(f"{iid}.*"))
            img_path = matches[0] if matches else img_path

        actual_w, actual_h = None, None
        if img_path.is_file():
            with Image.open(img_path) as im:
                actual_w, actual_h = im.size
        else:
            issue_counts["missing_image_file"] += 1
            if len(issue_examples["missing_image_file"]) < 10:
                issue_examples["missing_image_file"].append(iid)

        issues = validate_annotation(ann, actual_width=actual_w, actual_height=actual_h)
        for iss in issues:
            key = iss.split(":")[0]
            issue_counts[key] += 1
            if len(issue_examples[key]) < 10:
                issue_examples[key].append(f"{iid} ({iss})")
            if "dimensions mismatch" in iss:
                dim_mismatches.append(
                    {
                        "image_id": iid,
                        "json_wh": [ann.image_width, ann.image_height],
                        "actual_wh": [actual_w, actual_h],
                        "split": sp or ("quarantined" if is_quarantined else "orphan"),
                    }
                )

        w = actual_w or ann.image_width or 1
        h = actual_h or ann.image_height or 1
        img_area = float(max(1, w * h))

        n_rect = 0
        n_poly = 0
        for s in ann.shapes:
            shape_type_counts[s.shape_type] += 1
            raw_label_counts[s.label] += 1
            if s.shape_type == "rectangle":
                n_rect += 1
                total_rectangles += 1
                box = rectangle_to_bbox(s.points, width=w, height=h)
                if box is None:
                    issue_counts["degenerate_rectangle"] += 1
                else:
                    # Check OOB before clipping
                    pts = np.asarray(s.points, dtype=float)
                    if np.any(pts[:, 0] < -1e-3) or np.any(pts[:, 1] < -1e-3) or np.any(pts[:, 0] > w + 1e-3) or np.any(pts[:, 1] > h + 1e-3):
                        out_of_bounds_shapes.append({"image_id": iid, "shape_type": "rectangle", "w": w, "h": h})
            elif s.shape_type == "polygon":
                n_poly += 1
                total_polygons += 1
                box = polygon_to_bbox(s.points, width=w, height=h)
                if box is None:
                    issue_counts["degenerate_polygon"] += 1
                else:
                    pts = np.asarray(s.points, dtype=float)
                    if np.any(pts[:, 0] < -1e-3) or np.any(pts[:, 1] < -1e-3) or np.any(pts[:, 0] > w + 1e-3) or np.any(pts[:, 1] > h + 1e-3):
                        out_of_bounds_shapes.append({"image_id": iid, "shape_type": "polygon", "w": w, "h": h})
            else:
                total_other_shapes += 1

        if n_rect != n_poly:
            imgs_rect_ne_poly.append(
                {
                    "image_id": iid,
                    "split": sp or ("quarantined" if is_quarantined else "orphan"),
                    "n_rect": n_rect,
                    "n_poly": n_poly,
                }
            )
        if n_poly == 0:
            imgs_zero_polygons.append(iid)
        if n_rect == 0 and n_poly > 0:
            imgs_poly_only_boxes += 1
        if n_rect > 0 and n_poly == 0:
            imgs_rect_only_boxes += 1

        boxes_pref_rect = extract_detection_boxes(ann, prefer_rectangles=True)
        total_extracted_boxes += len(boxes_pref_rect)
        if not boxes_pref_rect:
            imgs_zero_extracted_boxes.append(iid)

        if not is_quarantined and sp is not None:
            active_extracted_boxes += len(boxes_pref_rect)
            split_box_counts[sp] += len(boxes_pref_rect)
            for b in boxes_pref_rect:
                sc = str(b["superclass"])
                superclass_box_counts[sc] += 1
                x1, y1, x2, y2 = b["bbox_xyxy"]
                ar = max(0.0, (x2 - x1) * (y2 - y1)) / img_area
                area_ratios.append(ar)
                if sc == "Malignant":
                    mal_area_ratios.append(ar)
                elif sc == "Benign":
                    ben_area_ratios.append(ar)

        # Check mask rasterization yields >= 1 pixel when polygons exist
        if n_poly > 0 and not is_quarantined and sp is not None:
            mask = polygons_to_mask(ann.shapes, height=h, width=w, binary=True, fallback_to_rectangle=False)
            if int(mask.sum()) == 0:
                issue_counts["empty_rasterized_polygon_mask"] += 1
                if len(issue_examples["empty_rasterized_polygon_mask"]) < 10:
                    issue_examples["empty_rasterized_polygon_mask"].append(iid)

    def _pct_stats(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(arr.size),
            "min": round(float(arr.min()), 6),
            "p10": round(float(np.percentile(arr, 10)), 6),
            "median": round(float(np.median(arr)), 6),
            "mean": round(float(arr.mean()), 6),
            "p90": round(float(np.percentile(arr, 90)), 6),
            "max": round(float(arr.max()), 6),
        }

    report: Dict[str, Any] = {
        "total_json_files": len(json_files),
        "quarantined_json_ids": quarantined_json_ids,
        "orphan_json_ids": orphan_json_ids,
        "active_annotated_images_by_split": dict(split_ann_counts),
        "active_tumor_images_missing_json": active_tumor_no_json,
        "active_normal_images_with_json": active_normal_with_json,
        "shape_counts_all_jsons": {
            "rectangles": total_rectangles,
            "polygons": total_polygons,
            "other_shapes": total_other_shapes,
            "shape_type_counter": dict(shape_type_counts),
            "extracted_boxes_all_jsons": total_extracted_boxes,
            "extracted_boxes_active_splits": active_extracted_boxes,
        },
        "active_boxes_by_split": dict(split_box_counts),
        "active_boxes_by_superclass": dict(superclass_box_counts),
        "raw_labels_mapped_check": {
            lbl: {"count": cnt, "superclass": SUBTYPE_TO_SUPERCLASS.get(lbl, "UNMAPPED")}
            for lbl, cnt in raw_label_counts.most_common()
        },
        "parity_and_geometry_checks": {
            "images_rect_ne_poly_count": len(imgs_rect_ne_poly),
            "images_rect_ne_poly_examples": imgs_rect_ne_poly[:25],
            "images_poly_only": imgs_poly_only_boxes,
            "images_rect_only": imgs_rect_only_boxes,
            "images_zero_extracted_boxes": imgs_zero_extracted_boxes,
            "images_zero_polygons": imgs_zero_polygons,
            "dimension_mismatch_count": len(dim_mismatches),
            "dimension_mismatch_examples": dim_mismatches[:20],
            "out_of_bounds_shapes_count": len(out_of_bounds_shapes),
            "out_of_bounds_examples": out_of_bounds_shapes[:20],
            "validate_annotation_issue_counts": dict(issue_counts),
            "validate_annotation_issue_examples": dict(issue_examples),
        },
        "active_bbox_area_ratio_stats": {
            "all_tumors": _pct_stats(area_ratios),
            "benign": _pct_stats(ben_area_ratios),
            "malignant": _pct_stats(mal_area_ratios),
        },
    }
    atomic_json_save(report, out_path)
    print(json.dumps(
        {
            "total_json_files": report["total_json_files"],
            "quarantined_json_ids": quarantined_json_ids,
            "rectangles": total_rectangles,
            "polygons": total_polygons,
            "extracted_boxes_all_jsons": total_extracted_boxes,
            "extracted_boxes_active_splits": active_extracted_boxes,
            "images_rect_ne_poly": len(imgs_rect_ne_poly),
            "dim_mismatches": len(dim_mismatches),
            "oob_shapes": len(out_of_bounds_shapes),
        },
        indent=2,
    ))
    return report


if __name__ == "__main__":
    run_annotation_audit()
