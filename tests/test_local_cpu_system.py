"""Tests for local CPU profile, resource monitor, 11-dim metadata, Oracle ROI, calibration, and quarantine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.pipeline import BoneGuardPipeline
from src.classification.fusion import MetadataEncoder, MetadataFusionClassifier
from src.classification.local_cpu_runner import train_frozen_head_experiment
from src.classification.model import build_classifier, load_classifier_from_checkpoint
from src.classification.predict import ClassificationPredictor
from src.classification.roi import (
    ORACLE_ROI_LABEL,
    center_crop_fraction,
    crop_box_with_margin,
    crop_oracle_roi,
    merge_boxes_union,
)
from src.classification.train import train_classifier
from src.data.annotations import CLASS_3_NAMES, CLASS_3_TO_IDX
from src.data.quarantine_audit import QUARANTINED_IMAGE_IDS, run_quarantine_enforcement_audit
from src.evaluation.metrics import compute_classification_metrics
from src.reliability.calibration import fit_temperature_scaling
from src.utils.resource_monitor import (
    MemorySnapshot,
    ResourceMonitor,
    atomic_torch_save,
    configure_cpu_environment,
)
from tests.conftest import StubDetectionPredictor, make_labelme_json, make_synthetic_radiograph


def test_cpu_environment_and_mobilenet_v3_small_init() -> None:
    env = configure_cpu_environment(num_threads=2, num_interop_threads=1)
    assert env["device"] == "cpu"
    assert env["torch_num_threads"] == 2
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["MKL_NUM_THREADS"] == "2"
    assert env["OPENBLAS_NUM_THREADS"] == "1"

    model = build_classifier(
        backbone_name="mobilenet_v3_small",
        num_classes=3,
        pretrained=False,
        head_hidden_dim=64,
    )
    assert model.feature_dim == 576
    x = torch.randn(2, 3, 160, 160)
    logits = model(x)
    assert logits.shape == (2, 3)
    feats = model.extract_features(x)
    assert feats.shape == (2, 576)

    trainable = model.set_partial_finetune(2)
    assert trainable > 0
    assert any(not p.requires_grad for p in model.backbone.features[0].parameters())
    assert all(p.requires_grad for p in model.backbone.features[-1].parameters())


def test_resource_monitor_thresholds_and_atomic_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rm = ResourceMonitor(warn_ram_percent=80.0, stop_ram_percent=85.0, min_available_ram_mb=300.0)
    monkeypatch.setattr(
        "src.utils.resource_monitor.get_memory_snapshot",
        lambda: MemorySnapshot(ram_total_gb=8.0, ram_available_gb=1.0, ram_used_percent=87.5, process_rss_mb=400.0),
    )
    chk = rm.check(collect_on_pressure=False)
    assert chk.should_stop is True
    assert chk.should_warn is True
    assert "87.5%" in (chk.reason or "")

    ckpt_p = tmp_path / "atomic.pth"
    atomic_torch_save({"step": 5, "w": torch.tensor([1.0, 2.0])}, ckpt_p)
    assert ckpt_p.is_file()
    loaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert loaded["step"] == 5


def test_metadata_11d_train_only_fit_and_no_hospital_or_site_leak(synthetic_btxrd_workspace: Dict[str, Any]) -> None:
    train_df = pd.read_csv(synthetic_btxrd_workspace["splits_dir"] / "train.csv")
    enc = MetadataEncoder.fit_from_dataframe(train_df, mode="clinical_11d")
    assert enc.output_dim == 11
    assert not any(name.startswith("center_") for name in enc.feature_names)
    assert not any(name.startswith("site_") for name in enc.feature_names)

    v = enc.encode_row(
        {
            "age": train_df["age"].iloc[0],
            "gender": "F",
            "center": 3,
            "anatomical_site": "tibia",
            "anatomical_region": "lower limb",
            "view_type": "frontal",
        }
    )
    assert v.shape == (11,)
    assert v[1] == 0.0  # age not missing
    assert v[2] == 1.0  # gender F

    # Changing hospital center or site must NOT alter the 11-dim vector
    v2 = enc.encode_row(
        {
            "age": train_df["age"].iloc[0],
            "gender": "F",
            "center": 1,
            "anatomical_site": "unspecified",
            "anatomical_region": "lower limb",
            "view_type": "frontal",
        }
    )
    assert np.allclose(v, v2)

    fusion = MetadataFusionClassifier(
        backbone_name="mobilenet_v3_small",
        num_classes=3,
        metadata_dim=11,
        pretrained=False,
        metadata_mode="clinical_11d",
    )
    out = fusion(torch.randn(2, 3, 160, 160), metadata=torch.from_numpy(np.stack([v, v2])))
    assert out.shape == (2, 3)


def test_roi_cropping_merging_jitter_and_normal_center_crop(tmp_path: Path) -> None:
    rgb = np.zeros((200, 300, 3), dtype=np.uint8)
    union = merge_boxes_union([[50, 40, 100, 90], [90, 80, 150, 140]])
    assert union == (50.0, 40.0, 150.0, 140.0)

    cropped, meta = crop_box_with_margin(rgb, union, margin=0.25)
    # 100x100 box + 25px margin on each side -> 150x150
    assert cropped.shape == (150, 150, 3)
    assert meta.crop_x1 == 25 and meta.crop_y1 == 15
    assert meta.crop_x2 == 175 and meta.crop_y2 == 165

    # Boundary clamping
    edge_crop, edge_meta = crop_box_with_margin(rgb, [0, 0, 299, 199], margin=0.25)
    assert edge_meta.crop_x1 == 0 and edge_meta.crop_y1 == 0
    assert edge_meta.crop_x2 == 300 and edge_meta.crop_y2 == 200
    assert edge_crop.shape == (200, 300, 3)

    # Normal center crop
    norm_crop, norm_meta = center_crop_fraction(rgb, fraction=0.80)
    assert norm_crop.shape == (160, 240, 3)
    assert norm_meta.is_center_crop_fallback is True
    assert norm_meta.input_mode == ORACLE_ROI_LABEL

    # LabelMe JSON Oracle ROI with training jitter vs deterministic eval
    ann_p = tmp_path / "ann.json"
    ann_p.write_text(
        json.dumps(
            make_labelme_json(
                "x.png",
                300,
                200,
                [
                    {"label": "osteochondroma", "points": [[60.0, 50.0], [140.0, 110.0]], "shape_type": "rectangle"},
                    {"label": "osteochondroma", "points": [[120.0, 90.0], [180.0, 140.0]], "shape_type": "rectangle"},
                ],
            )
        ),
        encoding="utf-8",
    )
    eval_c, eval_m = crop_oracle_roi(rgb, ann_p, base_margin=0.25, jitter=0.10, is_train=False)
    assert eval_m.boxes_merged == 2
    assert eval_m.margin_fraction == 0.25
    assert eval_c.shape[0] > 0 and eval_c.shape[1] > 0


def test_metrics_and_temperature_calibration() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    logits = np.array(
        [
            [4.0, 0.2, 0.1],
            [3.5, 0.4, 0.1],
            [0.2, 3.8, 0.3],
            [0.1, 3.2, 0.4],
            [2.5, 0.3, 0.2],  # Malignant -> Normal error!
            [0.1, 0.3, 3.9],
        ],
        dtype=np.float32,
    )
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    m = compute_classification_metrics(y_true, y_prob=probs, class_names=list(CLASS_3_NAMES))
    assert m["balanced_accuracy"] == pytest.approx((1.0 + 1.0 + 0.5) / 3.0)
    assert m["malignant_to_normal_errors"] == 1
    assert m["brier_score"] is not None and m["brier_score"] >= 0.0
    assert m["log_loss"] is not None and m["log_loss"] >= 0.0
    assert m["expected_calibration_error"] is not None and m["expected_calibration_error"] >= 0.0

    cal = fit_temperature_scaling(logits, y_true, class_names=list(CLASS_3_NAMES))
    assert cal.temperature > 0.0
    assert cal.post_nll <= cal.pre_nll + 1e-5


def test_frozen_head_train_resume_auto_and_api_roi(
    synthetic_btxrd_workspace: Dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_gray_bytes: bytes,
) -> None:
    assert CLASS_3_TO_IDX == {"Normal": 0, "Benign": 1, "Malignant": 2}
    out_dir = tmp_path / "exp_smoke"
    rng = np.random.default_rng(7)
    tr_f = rng.normal(0, 1, size=(12, 576)).astype(np.float32)
    tr_y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    va_f = rng.normal(0, 1, size=(6, 576)).astype(np.float32)
    va_y = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)

    res = train_frozen_head_experiment(
        exp_id="E_test",
        description="smoke",
        backbone_name="mobilenet_v3_small",
        train_feats=tr_f,
        train_labels=tr_y,
        val_feats=va_f,
        val_labels=va_y,
        output_dir=out_dir,
        image_size=(160, 160),
        batch_size=4,
        epochs=2,
        pretrained=False,
        resume_auto=False,
    )
    assert res["status"] == "completed"
    assert Path(res["checkpoint_path"]).is_file()

    # Load end-to-end predictor + test user_roi input_mode via API
    pred = ClassificationPredictor(
        checkpoint_path=out_dir / "best_classifier.pth",
        config_path=out_dir / "classifier_config.json",
        class_mapping_path=out_dir / "class_mapping.json",
        device="cpu",
        tta=False,
    )
    assert pred.is_available
    out_full = pred.predict(sample_gray_bytes)
    assert out_full["input_mode"] == "full_image"
    out_roi = pred.predict(sample_gray_bytes, roi_box=[10, 10, 100, 80])
    assert out_roi["input_mode"] == "user_roi"
    assert out_roi["roi_box_used"] == [10.0, 10.0, 100.0, 80.0]

    pipeline = BoneGuardPipeline(
        models_dir=out_dir,
        output_dir=tmp_path / "outputs",
        device="cpu",
        classifier=pred,
        detector=StubDetectionPredictor(available=False),
    )
    monkeypatch.setenv("BONEGUARD_OUTPUTS_DIR", str(tmp_path / "outputs"))
    client = TestClient(create_app(pipeline=pipeline, output_dir=tmp_path / "outputs", device="cpu"))
    r_roi = client.post(
        "/predict/classification",
        files={"file": ("x.png", sample_gray_bytes, "image/png")},
        data={"roi_box": "10,10,100,80"},
    )
    assert r_roi.status_code == 200
    assert r_roi.json()["input_mode"] == "user_roi"

    r_bad_roi = client.post(
        "/predict/classification",
        files={"file": ("x.png", sample_gray_bytes, "image/png")},
        data={"roi_box": "10,10,bad"},
    )
    assert r_bad_roi.status_code == 422

    # Test --resume auto in train_classifier
    cls_auto_dir = tmp_path / "cls_auto_resume"
    raw_dir = synthetic_btxrd_workspace["raw_dir"]
    splits_dir = synthetic_btxrd_workspace["splits_dir"]
    base_cfg = {
        "experiment": {"seed": 42, "deterministic": True, "model_version": "smoke"},
        "data": {"raw_dir": str(raw_dir), "splits_dir": str(splits_dir), "task": "3class", "image_size": [64, 64]},
        "model": {"backbone": "mobilenet_v3_small", "pretrained": False, "dropout": 0.2, "head_hidden_dim": 32},
        "training": {"epochs": 1, "batch_size": 2, "num_workers": 0, "learning_rate": 1e-3, "use_amp": False},
        "imbalance": {"class_weight_mode": "sqrt", "loss_type": "weighted_ce"},
        "scheduler": {"name": "cosine"},
        "early_stopping": {"patience": 3, "min_delta": 0.0},
        "outputs": {},
    }
    r1 = train_classifier(base_cfg, cli_overrides={"output_dir": str(cls_auto_dir), "epochs": 1, "resume_from": "auto"})
    assert r1["epochs_completed"] == 1
    r2 = train_classifier(base_cfg, cli_overrides={"output_dir": str(cls_auto_dir), "epochs": 2, "resume_from": "auto"})
    assert r2["epochs_completed"] == 2


@pytest.mark.skipif(not Path("data/splits/train.csv").is_file(), reason="Real BTXRD splits unavailable")
def test_quarantine_enforcement_on_active_manifests(tmp_path: Path) -> None:
    rep = run_quarantine_enforcement_audit(output_path=tmp_path / "q_rep.json")
    assert rep["status"] == "PASS"
    assert rep["active_total_images"] == 3742
    assert rep["quarantined_count"] == 4
    assert sorted(rep["quarantined_image_ids"]) == sorted(QUARANTINED_IMAGE_IDS)
    assert rep["leakage_control"]["verified_zero_leakage"] is True


def test_ram_pressure_graceful_stop_resume_and_api_roi_gradcam_metadata(
    synthetic_btxrd_workspace: Dict[str, Any],
    synthetic_models_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_gray_bytes: bytes,
) -> None:
    from PIL import Image

    # 1. API full-analysis with roi_box & metadata_json: Grad-CAM must match ROI crop dimensions
    pred = ClassificationPredictor(
        checkpoint_path=synthetic_models_dir / "best_classifier.pth",
        config_path=synthetic_models_dir / "classifier_config.json",
        class_mapping_path=synthetic_models_dir / "class_mapping.json",
        device="cpu",
        tta=False,
    )
    pipeline = BoneGuardPipeline(
        models_dir=synthetic_models_dir,
        output_dir=tmp_path / "outputs",
        device="cpu",
        classifier=pred,
        detector=StubDetectionPredictor(available=False),
    )
    monkeypatch.setenv("BONEGUARD_OUTPUTS_DIR", str(tmp_path / "outputs"))
    client = TestClient(create_app(pipeline=pipeline, output_dir=tmp_path / "outputs", device="cpu"))

    # sample_gray_bytes is 128x96; roi_box [20, 16, 80, 64] (60x48) + 25% margin -> 90x72
    r_full = client.post(
        "/predict/full-analysis",
        files={"file": ("x.png", sample_gray_bytes, "image/png")},
        data={
            "roi_box": "20,16,80,64",
            "metadata_json": json.dumps({"age": 22, "gender": "F", "anatomical_region": "lower limb", "view_type": "frontal"}),
        },
    )
    assert r_full.status_code == 200
    body = r_full.json()
    assert body["classification"]["input_mode"] == "user_roi"
    assert body["gradcam"]["status"] == "ok"
    with Image.open(body["gradcam"]["original_path"]) as gimg:
        assert gimg.size == (90, 72)

    r_bad_meta = client.post(
        "/predict/classification",
        files={"file": ("x.png", sample_gray_bytes, "image/png")},
        data={"metadata_json": "{not valid json"},
    )
    assert r_bad_meta.status_code == 422

    # 2. ResourceMonitor >=85% RAM stop saves atomic checkpoint and --resume auto recovers
    raw_dir = synthetic_btxrd_workspace["raw_dir"]
    splits_dir = synthetic_btxrd_workspace["splits_dir"]
    rm_dir = tmp_path / "rm_stop_resume"
    cfg = {
        "experiment": {"seed": 42, "deterministic": True, "model_version": "smoke"},
        "data": {"raw_dir": str(raw_dir), "splits_dir": str(splits_dir), "task": "3class", "image_size": [64, 64]},
        "model": {"backbone": "mobilenet_v3_small", "pretrained": False, "dropout": 0.2, "head_hidden_dim": 32},
        "training": {"epochs": 2, "batch_size": 2, "num_workers": 0, "learning_rate": 1e-3, "use_amp": False},
        "imbalance": {"class_weight_mode": "sqrt", "loss_type": "weighted_ce"},
        "scheduler": {"name": "cosine"},
        "early_stopping": {"patience": 3, "min_delta": 0.0},
        "resource_monitor": {"warn_ram_percent": 80.0, "stop_ram_percent": 85.0, "min_available_ram_mb": 350.0},
        "outputs": {},
    }

    calls = {"n": 0}

    def _high_ram_after_ep1() -> MemorySnapshot:
        calls["n"] += 1
        # Allow epoch 1 check, then trigger >=85% RAM stop after epoch 1
        if calls["n"] >= 2:
            return MemorySnapshot(ram_total_gb=8.0, ram_available_gb=0.9, ram_used_percent=88.5, process_rss_mb=550.0)
        return MemorySnapshot(ram_total_gb=8.0, ram_available_gb=3.0, ram_used_percent=62.5, process_rss_mb=350.0)

    monkeypatch.setattr("src.utils.resource_monitor.get_memory_snapshot", _high_ram_after_ep1)
    r_stop = train_classifier(cfg, cli_overrides={"output_dir": str(rm_dir), "epochs": 2, "resume_from": "auto"})
    assert r_stop["epochs_completed"] == 1
    assert r_stop["stopped_reason"] is not None
    assert (rm_dir / "last_classifier.pth").is_file()

    monkeypatch.setattr(
        "src.utils.resource_monitor.get_memory_snapshot",
        lambda: MemorySnapshot(ram_total_gb=8.0, ram_available_gb=3.0, ram_used_percent=62.5, process_rss_mb=350.0),
    )
    r_resumed = train_classifier(cfg, cli_overrides={"output_dir": str(rm_dir), "epochs": 2, "resume_from": "auto"})
    assert r_resumed["epochs_completed"] == 2
    assert r_resumed["stopped_reason"] is None
