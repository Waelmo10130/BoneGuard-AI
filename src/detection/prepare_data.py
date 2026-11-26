"""Prepare leak-free YOLO detection dataset from BTXRD splits and LabelMe annotations."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.annotations import (
    SUBTYPE_NAMES,
    SUBTYPE_TO_IDX,
    SUBTYPE_TO_SUPERCLASS,
    ImageAnnotation,
    bbox_to_yolo,
    parse_labelme_json,
    polygon_to_bbox,
    rectangle_to_bbox,
    validate_annotation,
)
from src.data.preprocessing import load_image_rgb, validate_image
from src.utils.logging import get_logger

logger = get_logger("boneguard.detection.prepare")

CLASS_MODES: Tuple[str, ...] = ("superclass_2", "tumor_1", "subtype_9")


def get_class_mapping(class_mode: str = "superclass_2") -> Tuple[Dict[str, int], Dict[int, str]]:
    """Return ``(label_to_id, id_to_name)`` mapping for the chosen detection class mode."""
    if class_mode == "superclass_2":
        label_to_id = {
            sub: (0 if SUBTYPE_TO_SUPERCLASS[sub] == "Benign" else 1)
            for sub in SUBTYPE_NAMES
        }
        id_to_name = {0: "Benign", 1: "Malignant"}
        return label_to_id, id_to_name

    if class_mode == "tumor_1":
        label_to_id = {sub: 0 for sub in SUBTYPE_NAMES}
        id_to_name = {0: "Tumor"}
        return label_to_id, id_to_name

    if class_mode == "subtype_9":
        label_to_id = dict(SUBTYPE_TO_IDX)
        id_to_name = {idx: name for idx, name in enumerate(SUBTYPE_NAMES)}
        return label_to_id, id_to_name

    raise ValueError(f"Unsupported class_mode {class_mode!r}; expected one of {CLASS_MODES}")


def _link_or_copy(src: Path, dst: Path, copy_mode: str = "hardlink_or_copy") -> str:
    """Safely export an image to processed directory without modifying data/raw/."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if copy_mode == "hardlink_or_copy":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def _parse_valid_boxes(
    ann: ImageAnnotation,
    actual_width: int,
    actual_height: int,
    label_to_id: Dict[str, int],
    prefer_rectangles: bool = True,
    fallback_to_polygon_bbox: bool = True,
) -> Tuple[List[Dict[str, Any]], str, int]:
    """Parse and validate bounding boxes from LabelMe annotation against actual dimensions.

    Prefers `rectangle` shapes; falls back to `polygon_to_bbox` only when `rectangle`
    shapes are missing (and returns source tag `"polygon_fallback"` so it is documented).
    Invalid or zero-area boxes are skipped and counted.
    """
    rects = [s for s in ann.shapes if s.shape_type == "rectangle" and len(s.points) >= 2]
    polys = [s for s in ann.shapes if s.shape_type == "polygon" and len(s.points) >= 3]

    if prefer_rectangles and rects:
        chosen = rects
        source_mode = "rectangle"
    elif fallback_to_polygon_bbox and polys:
        chosen = polys
        source_mode = "polygon_fallback"
    elif rects:
        chosen = rects
        source_mode = "rectangle"
    else:
        return [], "none", 0

    valid_boxes: List[Dict[str, Any]] = []
    skipped_invalid = 0

    for shape in chosen:
        if shape.label not in label_to_id:
            logger.warning("Skipping unknown shape label %r in %s", shape.label, ann.json_path)
            skipped_invalid += 1
            continue

        try:
            if shape.shape_type == "rectangle":
                x1, y1, x2, y2 = rectangle_to_bbox(
                    shape.points, width=actual_width, height=actual_height
                )
            else:
                x1, y1, x2, y2 = polygon_to_bbox(
                    shape.points, width=actual_width, height=actual_height
                )
        except ValueError as exc:
            logger.warning("Skipping invalid shape in %s: %s", ann.json_path, exc)
            skipped_invalid += 1
            continue

        if x2 <= x1 or y2 <= y1:
            logger.warning(
                "Skipping degenerate zero-area box (%.2f, %.2f, %.2f, %.2f) in %s",
                x1,
                y1,
                x2,
                y2,
                ann.json_path,
            )
            skipped_invalid += 1
            continue

        xc, yc, bw, bh = bbox_to_yolo((x1, y1, x2, y2), width=actual_width, height=actual_height)
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            logger.warning(
                "Skipping out-of-range YOLO box (%.4f, %.4f, %.4f, %.4f) in %s",
                xc,
                yc,
                bw,
                bh,
                ann.json_path,
            )
            skipped_invalid += 1
            continue

        valid_boxes.append(
            {
                "class_id": int(label_to_id[shape.label]),
                "raw_label": shape.label,
                "shape_type": shape.shape_type,
                "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                "yolo_xywh": [float(xc), float(yc), float(bw), float(bh)],
            }
        )

    return valid_boxes, source_mode, skipped_invalid


def _render_gt_verification_grid(
    samples: Sequence[Dict[str, Any]],
    id_to_name: Dict[int, str],
    output_path: Path,
) -> Optional[str]:
    """Generate a visual verification grid overlaying parsed GT boxes on sample images."""
    if not samples:
        logger.warning("No samples available to render detection GT verification grid.")
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.2 * nrows), squeeze=False)
    palette = {
        0: (40, 200, 90),   # Benign / Tumor: green
        1: (230, 50, 50),   # Malignant: red
    }

    for idx, ax in enumerate(axes.flat):
        if idx >= n:
            ax.axis("off")
            continue

        item = samples[idx]
        rgb, (w, h), _ = load_image_rgb(item["image_path"])
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)
        boxes = item["boxes"]
        thickness = max(2, int(round(max(w, h) / 250)))

        for box in boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in box["bbox_xyxy"]]
            cid = int(box["class_id"])
            cname = id_to_name.get(cid, str(cid))
            color = palette.get(cid, (0, 190, 255))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)
            label_txt = f"{cname} ({box['raw_label']})"
            ty = max(4, y1 - 14)
            draw.text((x1, ty), label_txt, fill=color)

        ax.imshow(np.asarray(pil_img))
        ax.set_title(
            f"{item['split']}: {item['image_id']}\n"
            f"boxes={len(boxes)} ({item['source_mode']})",
            fontsize=9,
        )
        ax.axis("off")

    fig.suptitle("BoneGuard AI - YOLO Ground-Truth Bounding Box Verification", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    logger.info("Saved GT verification grid to %s", output_path)
    return str(output_path)


def prepare_yolo_dataset(
    raw_dir: Union[str, Path] = "data/raw",
    splits_dir: Union[str, Path] = "data/splits",
    processed_dir: Union[str, Path] = "data/processed/detection",
    class_mode: str = "superclass_2",
    include_normal_negatives: bool = True,
    prefer_rectangles: bool = True,
    fallback_to_polygon_bbox: bool = True,
    copy_mode: str = "hardlink_or_copy",
    gt_verification_fig: Optional[Union[str, Path]] = "outputs/figures/detection_gt_verification.png",
    summary_path: Optional[Union[str, Path]] = "outputs/reports/detection_data_summary.json",
    seed: int = 42,
) -> Dict[str, Any]:
    """Export leak-free BTXRD splits and LabelMe annotations into YOLOv8 format."""
    raw_path = Path(raw_dir)
    splits_path = Path(splits_dir)
    out_path = Path(processed_dir)

    for split_name in ("train", "val", "test"):
        csv_file = splits_path / f"{split_name}.csv"
        if not csv_file.is_file():
            raise FileNotFoundError(
                f"Missing split file {csv_file}. Run src.data.splitting first."
            )

    label_to_id, id_to_name = get_class_mapping(class_mode)

    # Reset processed images/ and labels/ cleanly without touching data/raw/
    for sub in ("images", "labels"):
        sub_dir = out_path / sub
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
        for split_name in ("train", "val", "test"):
            (sub_dir / split_name).mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {
        "class_mode": class_mode,
        "class_names": id_to_name,
        "include_normal_negatives": include_normal_negatives,
        "prefer_rectangles": prefer_rectangles,
        "fallback_to_polygon_bbox": fallback_to_polygon_bbox,
        "splits": {},
        "totals": {
            "exported_images": 0,
            "tumor_images_with_boxes": 0,
            "empty_normal_labels": 0,
            "skipped_invalid_images": 0,
            "skipped_tumor_without_boxes": 0,
            "skipped_invalid_boxes": 0,
            "dimension_mismatch_images": 0,
            "polygon_fallback_images": 0,
            "polygon_fallback_boxes": 0,
            "total_boxes": 0,
            "boxes_per_class": {name: 0 for name in id_to_name.values()},
        },
        "copy_methods": Counter(),
        "warnings_sample": [],
    }

    vis_candidates_by_class: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    vis_normal_candidates: List[Dict[str, Any]] = []

    for split_name in ("train", "val", "test"):
        df = pd.read_csv(splits_path / f"{split_name}.csv")
        split_stats = {
            "input_rows": int(len(df)),
            "exported_images": 0,
            "tumor_images_with_boxes": 0,
            "empty_normal_labels": 0,
            "skipped_invalid_images": 0,
            "skipped_tumor_without_boxes": 0,
            "skipped_invalid_boxes": 0,
            "polygon_fallback_images": 0,
            "total_boxes": 0,
            "boxes_per_class": {name: 0 for name in id_to_name.values()},
        }

        for _, row in df.iterrows():
            image_id = str(row["image_id"]).strip()
            src_img = raw_path / "images" / image_id
            meta = validate_image(src_img)
            if not meta.is_valid:
                logger.warning("Skipping invalid image %s: %s", src_img, meta.error)
                split_stats["skipped_invalid_images"] += 1
                stats["totals"]["skipped_invalid_images"] += 1
                continue

            is_tumor = int(row.get("tumor", 0) or 0) == 1
            ann_path = raw_path / "Annotations" / f"{Path(image_id).stem}.json"

            dst_img = out_path / "images" / split_name / image_id
            dst_lbl = out_path / "labels" / split_name / f"{Path(image_id).stem}.txt"

            if not is_tumor:
                if not include_normal_negatives:
                    continue
                method = _link_or_copy(src_img, dst_img, copy_mode=copy_mode)
                stats["copy_methods"][method] += 1
                dst_lbl.write_text("", encoding="utf-8")
                split_stats["exported_images"] += 1
                split_stats["empty_normal_labels"] += 1
                stats["totals"]["exported_images"] += 1
                stats["totals"]["empty_normal_labels"] += 1
                if len(vis_normal_candidates) < 12:
                    vis_normal_candidates.append(
                        {
                            "split": split_name,
                            "image_id": image_id,
                            "image_path": str(dst_img),
                            "boxes": [],
                            "source_mode": "normal_empty",
                        }
                    )
                continue

            if not ann_path.is_file():
                msg = f"Tumor row {image_id} missing LabelMe JSON at {ann_path}"
                logger.warning(msg)
                if len(stats["warnings_sample"]) < 25:
                    stats["warnings_sample"].append(msg)
                split_stats["skipped_tumor_without_boxes"] += 1
                stats["totals"]["skipped_tumor_without_boxes"] += 1
                continue

            ann = parse_labelme_json(ann_path)
            ann_warnings = validate_annotation(
                ann, actual_width=meta.width, actual_height=meta.height
            )
            if ann.image_width != meta.width or ann.image_height != meta.height:
                stats["totals"]["dimension_mismatch_images"] += 1
            for w_msg in ann_warnings:
                if len(stats["warnings_sample"]) < 25:
                    stats["warnings_sample"].append(f"{image_id}: {w_msg}")

            valid_boxes, source_mode, skipped_boxes = _parse_valid_boxes(
                ann=ann,
                actual_width=meta.width,
                actual_height=meta.height,
                label_to_id=label_to_id,
                prefer_rectangles=prefer_rectangles,
                fallback_to_polygon_bbox=fallback_to_polygon_bbox,
            )
            split_stats["skipped_invalid_boxes"] += skipped_boxes
            stats["totals"]["skipped_invalid_boxes"] += skipped_boxes

            if not valid_boxes:
                msg = f"Tumor image {image_id} yielded 0 valid boxes (skipped, never fabricated)"
                logger.warning(msg)
                if len(stats["warnings_sample"]) < 25:
                    stats["warnings_sample"].append(msg)
                split_stats["skipped_tumor_without_boxes"] += 1
                stats["totals"]["skipped_tumor_without_boxes"] += 1
                continue

            if source_mode == "polygon_fallback":
                split_stats["polygon_fallback_images"] += 1
                stats["totals"]["polygon_fallback_images"] += 1
                stats["totals"]["polygon_fallback_boxes"] += len(valid_boxes)

            method = _link_or_copy(src_img, dst_img, copy_mode=copy_mode)
            stats["copy_methods"][method] += 1

            label_lines = [
                f"{b['class_id']} {b['yolo_xywh'][0]:.6f} {b['yolo_xywh'][1]:.6f} "
                f"{b['yolo_xywh'][2]:.6f} {b['yolo_xywh'][3]:.6f}"
                for b in valid_boxes
            ]
            dst_lbl.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

            split_stats["exported_images"] += 1
            split_stats["tumor_images_with_boxes"] += 1
            split_stats["total_boxes"] += len(valid_boxes)
            stats["totals"]["exported_images"] += 1
            stats["totals"]["tumor_images_with_boxes"] += 1
            stats["totals"]["total_boxes"] += len(valid_boxes)

            for b in valid_boxes:
                cname = id_to_name[b["class_id"]]
                split_stats["boxes_per_class"][cname] += 1
                stats["totals"]["boxes_per_class"][cname] += 1

            primary_cid = int(valid_boxes[0]["class_id"])
            if len(vis_candidates_by_class[primary_cid]) < 24:
                vis_candidates_by_class[primary_cid].append(
                    {
                        "split": split_name,
                        "image_id": image_id,
                        "image_path": str(dst_img),
                        "boxes": valid_boxes,
                        "source_mode": source_mode,
                    }
                )

        stats["splits"][split_name] = split_stats
        logger.info(
            "Split %-5s | exported=%d | tumor_imgs=%d | empty_normal=%d | boxes=%d | per_class=%s",
            split_name,
            split_stats["exported_images"],
            split_stats["tumor_images_with_boxes"],
            split_stats["empty_normal_labels"],
            split_stats["total_boxes"],
            split_stats["boxes_per_class"],
        )

    # Write Ultralytics data.yaml
    data_yaml_path = out_path / "data.yaml"
    data_yaml_payload = {
        "path": str(out_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(id_to_name),
        "names": id_to_name,
    }
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml_payload, f, sort_keys=False)
    stats["data_yaml"] = str(data_yaml_path)

    # Render GT bounding-box verification grid
    if gt_verification_fig is not None:
        rng = np.random.default_rng(seed)
        chosen_samples: List[Dict[str, Any]] = []
        for cid in sorted(id_to_name.keys()):
            cands = list(vis_candidates_by_class.get(cid, []))
            if cands:
                take = min(len(cands), max(2, 6 // max(1, len(id_to_name))))
                idxs = rng.choice(len(cands), size=take, replace=False)
                for idx in sorted(idxs.tolist()):
                    chosen_samples.append(cands[idx])
        if vis_normal_candidates:
            take_n = min(2, len(vis_normal_candidates))
            for idx in range(take_n):
                chosen_samples.append(vis_normal_candidates[idx])
        stats["gt_verification_fig"] = _render_gt_verification_grid(
            samples=chosen_samples[:12],
            id_to_name=id_to_name,
            output_path=Path(gt_verification_fig),
        )

    stats["copy_methods"] = dict(stats["copy_methods"])
    if summary_path is not None:
        sp = Path(summary_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        stats["summary_path"] = str(sp)
        logger.info("Saved detection data preparation summary to %s", sp)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare YOLOv8 detection dataset from BTXRD splits and LabelMe JSONs."
    )
    parser.add_argument("--config", default="configs/detection.yaml")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--splits-dir", default=None)
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--class-mode", default=None, choices=list(CLASS_MODES))
    parser.add_argument("--no-normal-negatives", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg: Dict[str, Any] = {}
    cfg_path = Path(args.config)
    if cfg_path.is_file():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    data_cfg = cfg.get("data", {})
    out_cfg = cfg.get("outputs", {})

    summary = prepare_yolo_dataset(
        raw_dir=args.raw_dir or data_cfg.get("raw_dir", "data/raw"),
        splits_dir=args.splits_dir or data_cfg.get("splits_dir", "data/splits"),
        processed_dir=args.processed_dir or data_cfg.get("processed_dir", "data/processed/detection"),
        class_mode=args.class_mode or data_cfg.get("class_mode", "superclass_2"),
        include_normal_negatives=(
            False
            if args.no_normal_negatives
            else bool(data_cfg.get("include_normal_negatives", True))
        ),
        prefer_rectangles=bool(data_cfg.get("prefer_rectangles", True)),
        fallback_to_polygon_bbox=bool(data_cfg.get("fallback_to_polygon_bbox", True)),
        copy_mode=str(data_cfg.get("copy_mode", "hardlink_or_copy")),
        gt_verification_fig=out_cfg.get(
            "gt_verification_fig", "outputs/figures/detection_gt_verification.png"
        ),
        summary_path=out_cfg.get(
            "prepare_summary_path", "outputs/reports/detection_data_summary.json"
        ),
        seed=args.seed if args.seed is not None else int(cfg.get("seed", 42)),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
