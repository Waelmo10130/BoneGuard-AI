"""Phase 6 comprehensive reliability, Wave 1 feature, negative, and concurrency tests."""

from __future__ import annotations

import json
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from src.api.main import create_app
from src.api.pipeline import BoneGuardPipeline
from src.classification.ensemble import ensemble_predict
from src.classification.evaluate import calibrate_thresholds
from src.classification.fusion import MetadataEncoder, MetadataFusionClassifier
from src.classification.model import BoneTumorClassifier, build_classifier
from src.classification.predict import (
    ClassificationPredictor,
    compute_ood_signals,
    compute_uncertainty_metrics,
)
from src.classification.train import (
    CachedResizedClassificationDataset,
    compute_smoothed_class_weights,
    crop_roi_from_annotation,
    train_classifier,
)
from src.data.annotations import CLASS_3_NAMES
from src.data.preprocessing import build_eval_transform, preprocess_image
from src.detection.train import load_detection_config, train_detector
from src.evaluation.report import (
    EvaluationReportSchema,
    build_evaluation_report,
    save_evaluation_report,
    save_pdf_report,
)
from src.explainability.gradcam import GRADCAM_DISCLAIMER, GradCAM, generate_gradcam_artifacts
from src.segmentation.predict import SegmentationPredictor
from src.segmentation.train import train_segmentation
from tests.conftest import StubDetectionPredictor, make_synthetic_radiograph, pil_to_bytes


# ---------------------------------------------------------------------------
# 1. Held-Out Real BTXRD Test Samples (skipif raw/splits absent)
# ---------------------------------------------------------------------------

_BTXRD_TEST_CSV = Path("data/splits/test.csv")
_BTXRD_RAW_IMAGES = Path("data/raw/images")
_HAS_REAL_BTXRD = _BTXRD_TEST_CSV.is_file() and _BTXRD_RAW_IMAGES.is_dir()


@pytest.mark.skipif(not _HAS_REAL_BTXRD, reason="Real BTXRD data/splits/test.csv or data/raw/images unavailable")
def test_real_btxrd_held_out_samples_inference_gradcam_and_segmentation(
    synthetic_models_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify 1 real Normal, 1 Benign, and 1 Malignant test image through preprocessing,
    ClassificationPredictor, GradCAM, and SegmentationPredictor (read-only on data/raw)."""
    df_test = pd.read_csv(_BTXRD_TEST_CSV)
    selected_rows = []
    for cls_name in ("Normal", "Benign", "Malignant"):
        sub = df_test[df_test["target_3class"] == cls_name]
        assert len(sub) > 0, f"No {cls_name} samples in test.csv"
        selected_rows.append((cls_name, sub.iloc[0]))

    cls_pred = ClassificationPredictor(
        checkpoint_path=synthetic_models_dir / "best_classifier.pth",
        config_path=synthetic_models_dir / "classifier_config.json",
        class_mapping_path=synthetic_models_dir / "class_mapping.json",
        device="cpu",
    )
    seg_pred = SegmentationPredictor(
        checkpoint_path=synthetic_models_dir / "best_segmenter.pth",
        config_path=synthetic_models_dir / "segmentation_config.json",
        device="cpu",
    )

    for expected_cls, row in selected_rows:
        img_path = Path("data/raw") / str(row["image_rel_path"])
        assert img_path.is_file(), f"Missing real test radiograph: {img_path}"

        # Preprocessing & Classification
        tensor, orig_rgb, transform_meta = cls_pred.preprocess(img_path)
        assert tensor.shape == (3, 64, 64)
        cls_out = cls_pred.predict(img_path)
        assert cls_out["status"] == "ok"
        assert cls_out["predicted_class"] in CLASS_3_NAMES
        assert cls_out["uncertainty"] is not None
        assert cls_out["ood"] is not None
        assert cls_out["ood"]["is_ood_suspected"] is False

        # Grad-CAM on real radiograph
        cam = GradCAM(model=cls_pred.model, architecture="efficientnet_b0")
        cam_small, _, _ = cam.generate(tensor)
        assert cam_small.shape == (64, 64)
        cam_art = generate_gradcam_artifacts(
            model=cls_pred.model,
            input_tensor=tensor,
            original_image=orig_rgb,
            transform_meta=transform_meta,
            class_names=list(CLASS_3_NAMES),
            architecture="efficientnet_b0",
            output_dir=tmp_path / "real_gradcam",
            prefix=f"real_{expected_cls.lower()}",
            save_outputs=True,
        )
        assert cam_art.original_image.shape[:2] == orig_rgb.shape[:2]
        assert Path(cam_art.overlay_path).is_file()
        assert GRADCAM_DISCLAIMER in cam_art.disclaimer

        # Segmentation on real radiograph
        seg_out = seg_pred.predict(
            img_path,
            save_dir=tmp_path / "real_seg",
            output_stem=f"seg_{expected_cls.lower()}",
            save_outputs=True,
        )
        assert seg_out["status"] == "ok"
        assert Path(seg_out["mask_path"]).is_file()
        assert Path(seg_out["overlay_path"]).is_file()


# ---------------------------------------------------------------------------
# 2. Phase 3/4/5 Feature Tests (New Backbones, CB Weights, Fusion, ROI, Calib, Ensemble)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backbone_name", ["efficientnet_v2_s", "densenet121"])
def test_new_backbones_forward_and_gradcam(backbone_name: str, tmp_path: Path) -> None:
    model = build_classifier(backbone_name=backbone_name, num_classes=3, pretrained=False)
    model.eval()

    x = torch.randn(2, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 3)

    pil_img = make_synthetic_radiograph(96, 80, mode="L", seed=33)
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    tensor, meta = preprocess_image(rgb, image_size=(64, 64))
    res = generate_gradcam_artifacts(
        model=model,
        input_tensor=tensor,
        original_image=rgb,
        transform_meta=meta,
        class_names=list(CLASS_3_NAMES),
        architecture=backbone_name,
        output_dir=tmp_path / backbone_name,
        prefix="cam",
        save_outputs=True,
    )
    assert res.cam_map.shape == (80, 96)
    assert Path(res.overlay_path).is_file()


def test_smoothed_class_weights_effective_num_and_modes() -> None:
    labels = [0] * 100 + [1] * 50 + [2] * 10
    w_eff = compute_smoothed_class_weights(labels, num_classes=3, mode="effective_num", beta=0.999)
    assert w_eff is not None
    assert w_eff.shape == (3,)
    assert float(w_eff.mean()) == pytest.approx(1.0, rel=1e-4)
    assert w_eff[2] > w_eff[1] > w_eff[0]

    w_sqrt = compute_smoothed_class_weights(labels, num_classes=3, mode="sqrt")
    assert w_sqrt is not None and w_sqrt[2] > w_sqrt[0]

    w_inv = compute_smoothed_class_weights(labels, num_classes=3, mode="inverse")
    assert w_inv is not None and w_inv[2] > w_sqrt[2]  # inverse is steeper than sqrt

    assert compute_smoothed_class_weights(labels, num_classes=3, mode="none") is None
    with pytest.raises(ValueError):
        compute_smoothed_class_weights(labels, num_classes=3, mode="invalid_mode")


def test_metadata_encoder_and_fusion_classifier() -> None:
    enc = MetadataEncoder()
    assert enc.output_dim == 33

    v_full = enc.encode_row(
        {
            "age": 18,
            "gender": "M",
            "center": 1,
            "view_type": "frontal;lateral",
            "anatomical_region": "lower limb",
            "anatomical_site": "tibia",
        }
    )
    v_missing = enc.encode_row(None)
    assert v_full.shape == (33,)
    assert v_missing.shape == (33,)
    assert v_missing[1] == 1.0  # age_missing flag

    fusion = MetadataFusionClassifier(
        backbone_name="efficientnet_b0",
        num_classes=3,
        metadata_dim=enc.output_dim,
        pretrained=False,
    )
    fusion.eval()
    x = torch.randn(2, 3, 64, 64)
    meta_batch = enc.encode_batch(
        [
            {"age": 16, "gender": "F", "center": 2, "view_type": "frontal"},
            None,
        ]
    )
    out_with_meta = fusion(x, metadata=meta_batch)
    out_no_meta = fusion(x, metadata=None)
    assert out_with_meta.shape == (2, 3)
    assert out_no_meta.shape == (2, 3)
    assert isinstance(fusion.get_gradcam_target_layer(), torch.nn.Module)


def test_box_crop_roi_mode_and_dataset(synthetic_btxrd_workspace: Dict[str, Any]) -> None:
    raw_dir: Path = synthetic_btxrd_workspace["raw_dir"]
    splits_dir: Path = synthetic_btxrd_workspace["splits_dir"]

    # Annotated tumor image gets cropped tightly around [28,22,80,70] + 15% padding
    rgb_full = np.zeros((96, 128, 3), dtype=np.uint8)
    cropped = crop_roi_from_annotation(
        rgb_full, raw_dir / "Annotations" / "IMG0003.json", padding=0.15
    )
    assert cropped.shape[0] < 96 and cropped.shape[1] < 128

    # Missing annotation falls back cleanly to full image
    fallback = crop_roi_from_annotation(
        rgb_full, raw_dir / "Annotations" / "IMG0001.json", padding=0.15
    )
    assert fallback.shape == rgb_full.shape

    ds = CachedResizedClassificationDataset(
        split_source=splits_dir / "train.csv",
        raw_dir=raw_dir,
        task="3class",
        transform=build_eval_transform((64, 64)),
        return_metadata=True,
        roi_mode="box_crop",
        roi_padding=0.15,
    )
    tensor, label, meta = ds[0]
    assert tensor.shape == (3, 64, 64)
    assert label in (0, 1, 2)
    assert "image_id" in meta


def test_calibrate_thresholds_and_ensemble_predict(
    synthetic_models_dir: Path,
    tmp_path: Path,
    sample_gray_bytes: bytes,
) -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    # Malignant samples have probability 0.35 (missed by argmax, caught by threshold<=0.35)
    y_prob = np.array(
        [
            [0.80, 0.15, 0.05],
            [0.75, 0.20, 0.05],
            [0.10, 0.80, 0.10],
            [0.15, 0.75, 0.10],
            [0.25, 0.40, 0.35],
            [0.20, 0.45, 0.35],
        ],
        dtype=np.float64,
    )
    calib = calibrate_thresholds(y_true, y_prob, class_names=list(CLASS_3_NAMES), min_malignant_recall=0.80)
    assert calib["malignant_threshold"] is not None
    assert calib["malignant_threshold"] <= 0.35
    assert calib["calibrated_metrics"]["malignant_sensitivity"] == 1.0

    # Ensemble unavailable cases
    assert ensemble_predict(sample_gray_bytes, [])["status"] == "unavailable"
    assert ensemble_predict(sample_gray_bytes, [tmp_path / "missing.pth"])["status"] == "unavailable"

    # Second checkpoint for multi-member ensemble
    m2_dir = tmp_path / "m2"
    m2_dir.mkdir(parents=True, exist_ok=True)
    m2 = build_classifier("resnet50", num_classes=3, pretrained=False)
    m2_cfg = {
        "backbone": "resnet50",
        "backend": "torchvision",
        "num_classes": 3,
        "image_size": [64, 64],
        "class_names": list(CLASS_3_NAMES),
        "model_version": "resnet50-test-v1",
    }
    torch.save({"model_state_dict": m2.state_dict(), "config": m2_cfg}, m2_dir / "best_classifier.pth")
    (m2_dir / "classifier_config.json").write_text(json.dumps(m2_cfg), encoding="utf-8")
    (m2_dir / "class_mapping.json").write_text(json.dumps({"class_names": list(CLASS_3_NAMES)}), encoding="utf-8")

    ens_res = ensemble_predict(
        source=sample_gray_bytes,
        model_specs=[
            {
                "checkpoint_path": synthetic_models_dir / "best_classifier.pth",
                "config_path": synthetic_models_dir / "classifier_config.json",
                "class_mapping_path": synthetic_models_dir / "class_mapping.json",
                "weight": 0.6,
            },
            {
                "checkpoint_path": m2_dir / "best_classifier.pth",
                "config_path": m2_dir / "classifier_config.json",
                "class_mapping_path": m2_dir / "class_mapping.json",
                "weight": 0.4,
            },
        ],
        device="cpu",
        tta=True,
    )
    assert ens_res["status"] == "ok"
    assert len(ens_res["ensemble_members"]) == 2
    assert pytest.approx(sum(ens_res["probabilities"].values()), abs=1e-3) == 1.0
    assert ens_res["uncertainty"] is not None
    assert ens_res["ood"] is not None


# ---------------------------------------------------------------------------
# 3. Resume Recovery & Mocked OOM Batch Halving
# ---------------------------------------------------------------------------


def test_classification_and_segmentation_resume_and_oom_halving(
    synthetic_btxrd_workspace: Dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir: Path = synthetic_btxrd_workspace["raw_dir"]
    splits_dir: Path = synthetic_btxrd_workspace["splits_dir"]

    # --- A. Classification --resume across Stage 1 -> Stage 2 ---
    cls_out = tmp_path / "cls_resume"
    cls_cfg = {
        "experiment": {"seed": 42, "deterministic": True, "model_version": "smoke"},
        "data": {
            "raw_dir": str(raw_dir),
            "splits_dir": str(splits_dir),
            "task": "3class",
            "image_size": [64, 64],
            "keep_aspect_ratio": False,
        },
        "model": {
            "backbone": "efficientnet_b0",
            "backend": "torchvision",
            "pretrained": False,
            "dropout": 0.2,
            "freeze_backbone_epochs": 1,
        },
        "training": {
            "epochs": 1,
            "batch_size": 4,
            "num_workers": 0,
            "learning_rate": 3e-4,
            "head_warmup_lr": 1e-3,
            "backbone_lr_scale": 0.25,
            "use_amp": False,
            "oom_recovery": True,
        },
        "imbalance": {"class_weight_mode": "effective_num", "loss_type": "weighted_ce"},
        "scheduler": {"name": "cosine"},
        "early_stopping": {"patience": 5, "min_delta": 0.0},
        "outputs": {},
    }
    res1 = train_classifier(cls_cfg, cli_overrides={"output_dir": str(cls_out), "epochs": 1})
    last_ckpt = Path(res1["last_model_path"])
    assert last_ckpt.is_file()
    assert res1["parameter_update_check"]["weights_updated"] is True

    res2 = train_classifier(
        cls_cfg,
        cli_overrides={"output_dir": str(cls_out), "epochs": 2, "resume_from": str(last_ckpt)},
    )
    assert res2["epochs_completed"] == 2

    # --- B. Segmentation --resume + mocked OOM batch halving ---
    seg_out = tmp_path / "seg_resume_oom"
    seg_cfg_path = tmp_path / "seg_cfg.yaml"
    seg_cfg = {
        "model": {"encoder_name": "pure_pytorch_unet", "encoder_weights": None, "in_channels": 3, "classes": 1, "class_mode": "binary"},
        "data": {"raw_dir": str(raw_dir), "splits_dir": str(splits_dir), "image_size": [64, 64], "keep_aspect_ratio": False, "include_normals": True},
        "training": {"seed": 42, "epochs": 1, "batch_size": 4, "num_workers": 0, "learning_rate": 5e-4, "amp": False, "oom_recovery": True},
        "paths": {},
    }
    seg_cfg_path.write_text(yaml.safe_dump(seg_cfg), encoding="utf-8")

    seg_res1 = train_segmentation(
        config_path=str(seg_cfg_path),
        epochs_override=1,
        batch_size_override=4,
        output_dir=str(seg_out),
        no_pretrained=True,
        skip_test=True,
    )
    seg_last = Path(seg_res1["artifacts"]["last_checkpoint_path"])
    assert seg_last.is_file()

    seg_res2 = train_segmentation(
        config_path=str(seg_cfg_path),
        epochs_override=2,
        batch_size_override=4,
        output_dir=str(seg_out),
        resume_path=str(seg_last),
        no_pretrained=True,
        skip_test=True,
    )
    assert seg_res2["training_summary"]["epochs_ran"] == 2
    assert seg_res2["training_summary"]["resumed_from"] == str(seg_last)

    # Mocked OOM halving in segmentation
    import src.segmentation.train as seg_train_mod

    orig_run_epoch = seg_train_mod._run_seg_train_epoch
    calls = {"n": 0}

    def _oom_once(*args: Any, **kwargs: Any):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
        return orig_run_epoch(*args, **kwargs)

    monkeypatch.setattr(seg_train_mod, "_run_seg_train_epoch", _oom_once)
    seg_oom = train_segmentation(
        config_path=str(seg_cfg_path),
        epochs_override=1,
        batch_size_override=4,
        output_dir=str(tmp_path / "seg_oom"),
        no_pretrained=True,
        skip_test=True,
    )
    assert seg_oom["training_summary"]["oom_events"] == 1
    assert seg_oom["training_summary"]["batch_size"] == 2


def test_detection_mocked_oom_halving_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Minimal synthetic YOLO dataset directory + data.yaml
    det_dir = tmp_path / "yolo_data"
    for split in ("train", "val", "test"):
        (det_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (det_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        img_p = det_dir / "images" / split / "sample.png"
        make_synthetic_radiograph(64, 64, mode="L", seed=7).save(img_p)
        (det_dir / "labels" / split / "sample.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    data_yaml = det_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(det_dir),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": 2,
                "names": {0: "Benign", 1: "Malignant"},
            }
        ),
        encoding="utf-8",
    )

    run_dir = tmp_path / "yolo_runs" / "smoke"
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    seen_batches: List[int] = []
    seen_resume_flags: List[bool] = []

    class _FakeBoxAttr:
        map50 = 0.75
        map = 0.55
        map75 = 0.60
        mp = 0.80
        mr = 0.70
        ap50 = np.array([0.72, 0.78])
        maps = np.array([0.52, 0.58])

    class _FakeYOLO:
        def __init__(self, source: str) -> None:
            self.source = source
            self.trainer = types.SimpleNamespace(
                save_dir=run_dir,
                best=weights_dir / "best.pt",
                last=weights_dir / "last.pt",
            )

        def train(self, **kwargs: Any):
            seen_batches.append(int(kwargs["batch"]))
            seen_resume_flags.append(bool(kwargs.get("resume", False)))
            if int(kwargs["batch"]) == 8 and len(seen_batches) == 1:
                raise RuntimeError("CUDA out of memory")
            (weights_dir / "best.pt").write_bytes(b"fake_best_pt")
            (weights_dir / "last.pt").write_bytes(b"fake_last_pt")
            return types.SimpleNamespace(save_dir=run_dir)

        def val(self, **kwargs: Any):
            return types.SimpleNamespace(box=_FakeBoxAttr(), names={0: "Benign", 1: "Malignant"}, speed={"inference": 2.0})

        def predict(self, **kwargs: Any):
            return [types.SimpleNamespace(boxes=None)]

    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    det_cfg = load_detection_config("configs/detection.yaml")
    det_cfg["data"]["data_yaml"] = str(data_yaml)
    det_cfg["training"]["project_dir"] = str(tmp_path / "yolo_runs")
    det_cfg["training"]["run_name"] = "smoke"
    det_cfg["training"]["max_oom_retries"] = 3
    det_cfg["outputs"] = {
        "best_weights_path": str(tmp_path / "out_det" / "best_detector.pt"),
        "saved_config_path": str(tmp_path / "out_det" / "detection_config.yaml"),
        "metrics_report_path": str(tmp_path / "out_det" / "detection_metrics.json"),
        "inference_fig": str(tmp_path / "out_det" / "detection_predictions.png"),
    }

    rep_oom = train_detector(
        config=det_cfg,
        epochs_override=1,
        batch_override=8,
        imgsz_override=64,
        device_override="cpu",
        workers_override=0,
    )
    assert seen_batches == [8, 4]
    assert rep_oom["batch_initial"] == 8
    assert rep_oom["batch"] == 4
    assert rep_oom["oom_retries"] == 1

    # Resume test
    rep_res = train_detector(
        config=det_cfg,
        epochs_override=2,
        batch_override=4,
        imgsz_override=64,
        device_override="cpu",
        workers_override=0,
        resume_override=str(weights_dir / "last.pt"),
    )
    assert seen_resume_flags[-1] is True
    assert rep_res["resumed_from"] == str(weights_dir / "last.pt")

    with pytest.raises(FileNotFoundError):
        train_detector(
            config=det_cfg,
            device_override="cpu",
            resume_override=str(tmp_path / "missing_last.pt"),
        )


# ---------------------------------------------------------------------------
# 4. Phase 5C/D/E: Uncertainty, OOD, PDF Reports, Schema Validation, Negative & Concurrency
# ---------------------------------------------------------------------------


def test_uncertainty_and_ood_detection() -> None:
    unc_uniform = compute_uncertainty_metrics([1 / 3, 1 / 3, 1 / 3])
    assert unc_uniform["normalized_entropy"] == pytest.approx(1.0, abs=1e-4)
    assert unc_uniform["top2_margin"] == pytest.approx(0.0, abs=1e-6)
    assert unc_uniform["needs_review"] is True

    unc_conf = compute_uncertainty_metrics([0.95, 0.04, 0.01])
    assert unc_conf["normalized_entropy"] < 0.3
    assert unc_conf["needs_review"] is False

    # Grayscale radiograph -> not OOD
    gray_xray = np.asarray(make_synthetic_radiograph(96, 96, mode="L", seed=9).convert("RGB"), dtype=np.uint8)
    ood_xray = compute_ood_signals(gray_xray)
    assert ood_xray["is_ood_suspected"] is False

    # Bright saturated color photo -> flagged OOD
    color_img = np.zeros((96, 96, 3), dtype=np.uint8)
    color_img[:, :, 0] = 240
    color_img[:, :, 1] = 20
    color_img[:, :, 2] = 10
    ood_color = compute_ood_signals(color_img)
    assert ood_color["is_ood_suspected"] is True
    assert ood_color["ood_score"] > 0.5
    assert ood_color["reasons"]


def test_pdf_report_and_schema_validation(tmp_path: Path) -> None:
    report = build_evaluation_report(classification_metrics=None, detection_metrics=None, segmentation_metrics=None)
    paths = save_evaluation_report(report, output_dir=tmp_path / "rep", basename="eval_pdf", save_pdf=True)
    pdf_path = Path(paths["pdf_path"])
    assert pdf_path.is_file()
    assert pdf_path.read_bytes().startswith(b"%PDF-")

    # Full-analysis PDF export
    full_pdf = Path(
        save_pdf_report(
            {
                "request_id": "req_123",
                "status": "ok",
                "modality": "xray",
                "classification": {
                    "status": "ok",
                    "predicted_class": "Benign",
                    "probabilities": {"Normal": 0.1, "Benign": 0.8, "Malignant": 0.1},
                    "uncertainty": {"predictive_entropy": 0.64, "normalized_entropy": 0.58, "top2_margin": 0.7, "needs_review": False},
                    "ood": {"ood_score": 0.05, "is_ood_suspected": False},
                },
                "detection": {"status": "ok", "num_detections": 0, "detections": []},
                "segmentation": {"status": "ok", "tumor_area_pixels": 0, "tumor_area_ratio": 0.0},
                "gradcam": {"status": "unavailable"},
                "warnings": ["Research decision-support output only."],
            },
            output_path=tmp_path / "full_analysis.pdf",
            report_type="full_analysis",
        )
    )
    assert full_pdf.is_file() and full_pdf.read_bytes().startswith(b"%PDF-")

    # EvaluationReportSchema rejects invalid status
    bad_report = dict(report)
    bad_report["actual_measured_metrics"] = {
        **report["actual_measured_metrics"],
        "classification": {"status": "fake_status"},
    }
    with pytest.raises(ValidationError):
        EvaluationReportSchema.model_validate(bad_report)
    with pytest.raises(ValidationError):
        save_evaluation_report(bad_report, output_dir=tmp_path / "rep_bad", basename="bad")


def test_negative_validation_and_query_params(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_models_dir: Path,
    stub_detector: StubDetectionPredictor,
    sample_gray_bytes: bytes,
) -> None:
    # Invalid backbone config raises ValueError
    with pytest.raises(ValueError):
        build_classifier("unknown_backbone_xyz", num_classes=3, pretrained=False)

    cls_pred = ClassificationPredictor(
        checkpoint_path=synthetic_models_dir / "best_classifier.pth",
        config_path=synthetic_models_dir / "classifier_config.json",
        class_mapping_path=synthetic_models_dir / "class_mapping.json",
        device="cpu",
    )
    seg_pred = SegmentationPredictor(
        checkpoint_path=synthetic_models_dir / "best_segmenter.pth",
        config_path=synthetic_models_dir / "segmentation_config.json",
        device="cpu",
    )
    pipeline = BoneGuardPipeline(
        models_dir=synthetic_models_dir,
        output_dir=tmp_path / "outputs",
        device="cpu",
        classifier=cls_pred,
        detector=stub_detector,
        segmenter=seg_pred,
    )
    monkeypatch.setenv("BONEGUARD_OUTPUTS_DIR", str(tmp_path / "outputs"))
    client = TestClient(create_app(pipeline=pipeline, output_dir=tmp_path / "outputs", device="cpu"))

    # Non-numeric / out-of-range query parameters -> 422 invalid_query_parameter
    r1 = client.post(
        "/predict/detection?conf_threshold=not_a_number",
        files={"file": ("x.png", sample_gray_bytes, "image/png")},
    )
    assert r1.status_code == 422 and r1.json()["error_code"] == "invalid_query_parameter"

    r2 = client.post(
        "/predict/segmentation?seg_threshold=1.7",
        files={"file": ("x.png", sample_gray_bytes, "image/png")},
    )
    assert r2.status_code == 422 and r2.json()["error_code"] == "invalid_query_parameter"

    r3 = client.post(
        "/predict/full-analysis?gradcam_alpha=-0.2",
        files={"file": ("x.png", sample_gray_bytes, "image/png")},
    )
    assert r3.status_code == 422 and r3.json()["error_code"] == "invalid_query_parameter"

    r4 = client.post(
        "/predict/full-analysis?export_pdf=maybe",
        files={"file": ("x.png", sample_gray_bytes, "image/png")},
    )
    assert r4.status_code == 422 and r4.json()["error_code"] == "invalid_query_parameter"

    # Tiny 1x1 image must NOT crash and should be flagged OOD (zero variance)
    tiny_bytes = pil_to_bytes(Image.new("RGB", (1, 1), color=(128, 128, 128)), fmt="PNG")
    r_tiny = client.post(
        "/predict/full-analysis",
        files={"file": ("tiny.png", tiny_bytes, "image/png")},
    )
    assert r_tiny.status_code == 200
    assert r_tiny.json()["classification"]["ood"]["is_ood_suspected"] is True


def test_concurrent_full_analysis_with_export_pdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_models_dir: Path,
    stub_detector: StubDetectionPredictor,
    sample_gray_bytes: bytes,
) -> None:
    cls_pred = ClassificationPredictor(
        checkpoint_path=synthetic_models_dir / "best_classifier.pth",
        config_path=synthetic_models_dir / "classifier_config.json",
        class_mapping_path=synthetic_models_dir / "class_mapping.json",
        device="cpu",
    )
    seg_pred = SegmentationPredictor(
        checkpoint_path=synthetic_models_dir / "best_segmenter.pth",
        config_path=synthetic_models_dir / "segmentation_config.json",
        device="cpu",
    )
    pipeline = BoneGuardPipeline(
        models_dir=synthetic_models_dir,
        output_dir=tmp_path / "outputs",
        device="cpu",
        classifier=cls_pred,
        detector=stub_detector,
        segmenter=seg_pred,
    )
    monkeypatch.setenv("BONEGUARD_OUTPUTS_DIR", str(tmp_path / "outputs"))
    client = TestClient(create_app(pipeline=pipeline, output_dir=tmp_path / "outputs", device="cpu"))

    def _call(idx: int) -> Dict[str, Any]:
        resp = client.post(
            "/predict/full-analysis?export_pdf=true",
            files={"file": (f"xray_{idx}.png", sample_gray_bytes, "image/png")},
        )
        assert resp.status_code == 200, resp.text
        return resp.json()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_call, range(4)))

    req_ids = {r["request_id"] for r in results}
    assert len(req_ids) == 4
    for body in results:
        assert body["status"] == "ok"
        assert body["gradcam"]["status"] == "ok"
        pdf_p = Path(body["pdf_report_path"])
        assert pdf_p.is_file() and pdf_p.read_bytes().startswith(b"%PDF-")
