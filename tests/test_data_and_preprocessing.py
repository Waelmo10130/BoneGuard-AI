"""Unit and integration tests for data loading, preprocessing, annotations, and splitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data.annotations import (
    CLASS_3_TO_IDX,
    SUBTYPE_TO_IDX,
    bbox_to_yolo,
    extract_detection_boxes,
    load_metadata_table,
    parse_labelme_json,
    polygon_to_bbox,
    polygons_to_mask,
    rectangle_to_bbox,
    validate_annotation,
)
from src.data.dataset import (
    BTXRDClassificationDataset,
    compute_class_weights,
    create_dataloaders,
    create_weighted_sampler,
)
from src.data.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResizeTransformMeta,
    build_eval_transform,
    build_train_transform,
    denormalize_tensor,
    is_supported_image_path,
    load_image_rgb,
    map_bbox_to_original,
    map_heatmap_to_original,
    normalize_to_tensor,
    preprocess_image,
    resize_image,
    validate_image,
)
from src.data.splitting import (
    assign_leakage_groups,
    compute_dhash,
    compute_sha256,
    dhash_hex,
    find_duplicate_pairs,
    run_splitting_pipeline,
    stratified_group_split,
    verify_zero_leakage,
)
from tests.conftest import make_labelme_json, make_synthetic_radiograph, pil_to_bytes


# ---------------------------------------------------------------------------
# Image Validation & Channel Handling
# ---------------------------------------------------------------------------


def test_validate_image_valid_and_corrupt_and_unsupported(tmp_path: Path) -> None:
    valid_path = tmp_path / "valid.png"
    make_synthetic_radiograph(100, 80, mode="RGB").save(valid_path)

    gray_path = tmp_path / "gray.jpg"
    make_synthetic_radiograph(90, 70, mode="L").save(gray_path, format="JPEG")

    corrupt_path = tmp_path / "corrupt.jpeg"
    corrupt_path.write_bytes(b"\xff\xd8\xff\xe0not_actually_a_valid_jpeg_body")

    unsupported_path = tmp_path / "notes.txt"
    unsupported_path.write_text("not an image", encoding="utf-8")

    missing_path = tmp_path / "does_not_exist.png"

    meta_valid = validate_image(valid_path)
    assert meta_valid.is_valid is True
    assert meta_valid.width == 100
    assert meta_valid.height == 80
    assert meta_valid.channels == 3
    assert meta_valid.error is None

    meta_gray = validate_image(gray_path)
    assert meta_gray.is_valid is True
    assert meta_gray.width == 90
    assert meta_gray.height == 70
    assert meta_gray.mode == "L"
    assert meta_gray.channels == 1

    meta_corrupt = validate_image(corrupt_path)
    assert meta_corrupt.is_valid is False
    assert meta_corrupt.error is not None

    meta_unsup = validate_image(unsupported_path)
    assert meta_unsup.is_valid is False
    assert "Unsupported extension" in (meta_unsup.error or "")

    meta_missing = validate_image(missing_path)
    assert meta_missing.is_valid is False
    assert "does not exist" in (meta_missing.error or "").lower()

    assert is_supported_image_path("scan.JPEG") is True
    assert is_supported_image_path("scan.dcm") is False


def test_load_image_rgb_handles_grayscale_rgb_rgba_16bit_and_bytes(tmp_path: Path) -> None:
    # 1. Grayscale PIL & 2D ndarray
    gray_pil = make_synthetic_radiograph(64, 48, mode="L")
    arr_g, dims_g, mode_g = load_image_rgb(gray_pil)
    assert dims_g == (64, 48)
    assert mode_g == "L"
    assert arr_g.shape == (48, 64, 3)
    assert arr_g.dtype == np.uint8
    assert np.array_equal(arr_g[:, :, 0], arr_g[:, :, 1])
    assert np.array_equal(arr_g[:, :, 1], arr_g[:, :, 2])

    nd_2d = np.full((32, 40), 120, dtype=np.uint8)
    arr_2d, dims_2d, mode_2d = load_image_rgb(nd_2d)
    assert dims_2d == (40, 32)
    assert mode_2d == "L"
    assert arr_2d.shape == (32, 40, 3)

    # 2. RGBA PIL
    rgba_pil = make_synthetic_radiograph(64, 48, mode="RGBA")
    arr_rgba, dims_rgba, mode_rgba = load_image_rgb(rgba_pil)
    assert dims_rgba == (64, 48)
    assert mode_rgba == "RGBA"
    assert arr_rgba.shape == (48, 64, 3)

    # 3. 16-bit grayscale TIFF
    img16 = make_synthetic_radiograph(50, 40, mode="I;16")
    tiff_path = tmp_path / "img16.tiff"
    img16.save(tiff_path)
    arr_16, dims_16, _ = load_image_rgb(tiff_path)
    assert dims_16 == (50, 40)
    assert arr_16.shape == (40, 50, 3)
    assert arr_16.dtype == np.uint8

    # 4. Raw bytes
    png_bytes = pil_to_bytes(make_synthetic_radiograph(72, 54, mode="RGB"), fmt="PNG")
    arr_b, dims_b, mode_b = load_image_rgb(png_bytes)
    assert dims_b == (72, 54)
    assert mode_b == "RGB"
    assert arr_b.shape == (54, 72, 3)


# ---------------------------------------------------------------------------
# Resize, Metadata Preservation & Deterministic Preprocessing
# ---------------------------------------------------------------------------


def test_resize_and_coordinate_mapping_preserve_metadata() -> None:
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)  # H=100, W=200
    rgb[20:60, 40:120] = 200

    # Stretch mode
    stretched, meta_stretch = resize_image(rgb, target_size=(64, 64), keep_aspect_ratio=False)
    assert stretched.shape == (64, 64, 3)
    assert meta_stretch.original_width == 200
    assert meta_stretch.original_height == 100
    assert meta_stretch.pad_left == 0 and meta_stretch.pad_top == 0
    assert meta_stretch.keep_aspect_ratio is False

    # Letterbox mode (aspect-preserving)
    boxed, meta_box = resize_image(rgb, target_size=(100, 100), keep_aspect_ratio=True)
    assert boxed.shape == (100, 100, 3)
    assert meta_box.keep_aspect_ratio is True
    assert meta_box.resized_width == 100
    assert meta_box.resized_height == 50
    assert meta_box.pad_left == 0
    assert meta_box.pad_top == 25

    # Round-trip bbox mapping from resized/padded space back to original pixels
    x1_res = 40 * meta_box.scale_x + meta_box.pad_left
    y1_res = 20 * meta_box.scale_y + meta_box.pad_top
    x2_res = 120 * meta_box.scale_x + meta_box.pad_left
    y2_res = 60 * meta_box.scale_y + meta_box.pad_top
    ox1, oy1, ox2, oy2 = map_bbox_to_original([x1_res, y1_res, x2_res, y2_res], meta_box)
    assert ox1 == pytest.approx(40.0, abs=1.0)
    assert oy1 == pytest.approx(20.0, abs=1.0)
    assert ox2 == pytest.approx(120.0, abs=1.0)
    assert oy2 == pytest.approx(60.0, abs=1.0)

    # Heatmap mapping back to original HxW
    heatmap = np.ones((100, 100), dtype=np.float32) * 0.5
    orig_hm = map_heatmap_to_original(heatmap, meta_box)
    assert orig_hm.shape == (100, 200)


def test_eval_preprocessing_is_deterministic_and_denormalizes(sample_rgb_bytes: bytes) -> None:
    t1, m1 = preprocess_image(sample_rgb_bytes, image_size=(64, 64), keep_aspect_ratio=True)
    t2, m2 = preprocess_image(sample_rgb_bytes, image_size=(64, 64), keep_aspect_ratio=True)
    assert t1.shape == (3, 64, 64)
    assert t1.dtype == torch.float32
    assert torch.allclose(t1, t2)
    assert m1 == m2

    rgb, _, _ = load_image_rgb(sample_rgb_bytes)
    eval_tf = build_eval_transform(image_size=(64, 64), keep_aspect_ratio=True)
    t3 = eval_tf(rgb)
    assert torch.allclose(t1, t3)

    train_tf = build_train_transform(image_size=(64, 64), keep_aspect_ratio=False)
    t_train = train_tf(rgb)
    assert t_train.shape == (3, 64, 64)
    assert t_train.dtype == torch.float32

    denorm = denormalize_tensor(normalize_to_tensor(rgb, mean=IMAGENET_MEAN, std=IMAGENET_STD))
    assert denorm.shape == rgb.shape
    assert denorm.dtype == np.uint8
    assert np.allclose(denorm.astype(np.int16), rgb.astype(np.int16), atol=1)


# ---------------------------------------------------------------------------
# LabelMe JSON Parsing & Mask/BBox Conversions
# ---------------------------------------------------------------------------


def test_labelme_parsing_and_geometry_conversions(tmp_path: Path) -> None:
    payload = make_labelme_json(
        image_filename="IMG0001.png",
        width=200,
        height=100,
        shapes=[
            {
                "label": "osteochondroma",
                "points": [[20.0, 10.0], [80.0, 50.0]],
                "shape_type": "rectangle",
            },
            {
                "label": "osteochondroma",
                "points": [[22.0, 12.0], [78.0, 12.0], [78.0, 48.0], [22.0, 48.0]],
                "shape_type": "polygon",
            },
        ],
    )
    json_path = tmp_path / "IMG0001.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    ann = parse_labelme_json(json_path)
    assert ann.image_width == 200
    assert ann.image_height == 100
    assert len(ann.rectangles) == 1
    assert len(ann.polygons) == 1
    assert ann.labels == ["osteochondroma"]
    assert validate_annotation(ann, actual_width=200, actual_height=100) == []

    # Rectangle vs polygon bbox
    r_bbox = rectangle_to_bbox(ann.rectangles[0].points, width=200, height=100)
    assert r_bbox == (20.0, 10.0, 80.0, 50.0)
    p_bbox = polygon_to_bbox(ann.polygons[0].points, width=200, height=100)
    assert p_bbox == (22.0, 12.0, 78.0, 48.0)

    # YOLO normalized conversion
    xc, yc, bw, bh = bbox_to_yolo(r_bbox, width=200, height=100)
    assert xc == pytest.approx(0.25)
    assert yc == pytest.approx(0.30)
    assert bw == pytest.approx(0.30)
    assert bh == pytest.approx(0.40)

    # extract_detection_boxes prefers rectangles to avoid double-counting lesions
    boxes = extract_detection_boxes(ann, prefer_rectangles=True)
    assert len(boxes) == 1
    assert boxes[0]["shape_type"] == "rectangle"
    assert boxes[0]["class_id"] == SUBTYPE_TO_IDX["osteochondroma"]

    # Polygon-to-mask rasterization
    mask = polygons_to_mask(ann.shapes, height=100, width=200, binary=True)
    assert mask.shape == (100, 200)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask).tolist()).issubset({0, 1})
    assert int(mask.sum()) > 0
    assert mask[30, 50] == 1
    assert mask[5, 5] == 0

    # Rectangle fallback mask when only rectangles exist
    rect_only_mask = polygons_to_mask(
        ann.rectangles, height=100, width=200, binary=True, fallback_to_rectangle=True
    )
    assert int(rect_only_mask.sum()) > 0


# ---------------------------------------------------------------------------
# Metadata Loading, Dataset, Duplicate Detection & Zero-Leakage Splitting
# ---------------------------------------------------------------------------


def test_metadata_dataset_and_zero_leakage_splits(synthetic_btxrd_workspace: dict) -> None:
    raw_dir = synthetic_btxrd_workspace["raw_dir"]
    splits_dir = synthetic_btxrd_workspace["splits_dir"]

    # Lockfile (~$dataset.xlsx) must be ignored and all 12 rows loaded cleanly
    df_meta = load_metadata_table(raw_dir)
    assert len(df_meta) == 12
    assert set(df_meta["target_3class"].unique()) == {"Normal", "Benign", "Malignant"}
    assert df_meta["image_exists"].all()

    # Verify duplicate detection finds exact SHA-256 pair IMG0001 & IMG0002
    full_df = pd.read_csv(splits_dir / "full_metadata.csv")
    sha1 = compute_sha256(raw_dir / "images" / "IMG0001.png")
    sha2 = compute_sha256(raw_dir / "images" / "IMG0002.png")
    assert sha1 == sha2

    rgb1, _, _ = load_image_rgb(raw_dir / "images" / "IMG0001.png")
    dh1 = compute_dhash(rgb1)
    assert len(dhash_hex(dh1)) == 16

    pairs = find_duplicate_pairs(
        image_ids=df_meta["image_id"].tolist(),
        sha_list=[compute_sha256(raw_dir / p) for p in df_meta["image_rel_path"]],
        dhash_list=[compute_dhash(load_image_rgb(raw_dir / p)[0]) for p in df_meta["image_rel_path"]],
        dhash_threshold=4,
    )
    exact_pairs = {(p.image_a, p.image_b) for p in pairs if p.match_type == "exact_sha256"}
    assert ("IMG0001.png", "IMG0002.png") in exact_pairs

    # Verify zero leakage across splits
    leak_info = verify_zero_leakage(full_df, duplicate_pairs=pairs)
    assert leak_info["verified_zero_leakage"] is True
    assert leak_info["group_overlap_count"] == 0
    assert leak_info["sha256_cross_split_count"] == 0
    assert leak_info["near_dhash_cross_split_count"] == 0

    # Exact duplicate pair (IMG0001, IMG0002) and multi-view pair (IMG0003, IMG0004)
    # must each stay in the same split
    split_by_id = dict(zip(full_df["image_id"], full_df["split"]))
    assert split_by_id["IMG0001.png"] == split_by_id["IMG0002.png"]
    assert split_by_id["IMG0003.png"] == split_by_id["IMG0004.png"]

    # Group assignment + stratified_group_split standalone check
    groups = assign_leakage_groups(df_meta, duplicate_pairs=pairs, group_strategy="duplicate_and_series")
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    df_meta["group_id"] = groups
    assigned = stratified_group_split(df_meta, group_col="group_id", ratios=(0.6, 0.2, 0.2), seed=42)
    assert set(assigned.unique()).issubset({"train", "val", "test"})

    # Dataset & DataLoader checks
    ds = BTXRDClassificationDataset(
        splits_dir / "train.csv",
        raw_dir=raw_dir,
        task="3class",
        transform=build_eval_transform((64, 64)),
        return_metadata=True,
    )
    assert len(ds) > 0
    tensor, label, meta = ds[0]
    assert tensor.shape == (3, 64, 64)
    assert label in CLASS_3_TO_IDX.values()
    assert "image_id" in meta and "orig_width" in meta and "orig_mode" in meta

    weights = compute_class_weights([0, 0, 0, 1, 2], num_classes=3)
    assert weights.shape == (3,)
    assert float(weights.mean()) == pytest.approx(1.0, rel=1e-4)
    sampler = create_weighted_sampler([0, 0, 1, 2])
    assert len(sampler) == 4

    loaders = create_dataloaders(
        splits_dir=splits_dir,
        raw_dir=raw_dir,
        task="3class",
        image_size=(64, 64),
        batch_size=2,
        num_workers=0,
    )
    assert set(loaders.keys()) == {"train", "val", "test"}
    batch_x, batch_y = next(iter(loaders["train"]))
    assert batch_x.ndim == 4 and batch_x.shape[1:] == (3, 64, 64)
    assert batch_y.ndim == 1
