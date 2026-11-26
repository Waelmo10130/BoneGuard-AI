"""FastAPI integration tests for BoneGuard AI inference endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.pipeline import BoneGuardPipeline
from src.classification.predict import ClassificationPredictor
from src.segmentation.predict import SegmentationPredictor
from tests.conftest import StubDetectionPredictor


def _make_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline: BoneGuardPipeline,
) -> TestClient:
    monkeypatch.setenv("BONEGUARD_OUTPUTS_DIR", str(tmp_path / "outputs"))
    app = create_app(pipeline=pipeline, output_dir=tmp_path / "outputs", device="cpu")
    return TestClient(app)


# ---------------------------------------------------------------------------
# Unavailable Models Behavior
# ---------------------------------------------------------------------------


def test_api_unavailable_models_status_and_503_responses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_rgb_bytes: bytes,
) -> None:
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir(parents=True, exist_ok=True)

    pipeline = BoneGuardPipeline(
        models_dir=empty_models,
        output_dir=tmp_path / "outputs",
        device="cpu",
    )
    client = _make_client(tmp_path, monkeypatch, pipeline)

    # GET /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "degraded"
    assert health["supported_modalities"] == ["xray"]
    assert health["models_loaded"] == {
        "classification": False,
        "detection": False,
        "segmentation": False,
    }

    # GET /models/info
    r_info = client.get("/models/info")
    assert r_info.status_code == 200
    info = r_info.json()
    for comp in ("classification", "detection", "segmentation"):
        assert info["models"][comp]["loaded"] is False
        assert info["models"][comp]["status"] == "unavailable"
    assert info["models"]["mri_extension"]["status"] == "not_implemented"
    assert info["models"]["ct_extension"]["status"] == "not_implemented"
    assert info["modalities"]["xray"]["validated"] is True
    assert info["modalities"]["mri"]["validated"] is False
    assert info["modalities"]["ct"]["validated"] is False

    # All 4 predict endpoints must return 503 with explicit status="unavailable"
    for endpoint in (
        "/predict/classification",
        "/predict/detection",
        "/predict/segmentation",
        "/predict/full-analysis",
    ):
        resp = client.post(
            endpoint,
            files={"file": ("scan.png", sample_rgb_bytes, "image/png")},
        )
        assert resp.status_code == 503, f"Expected 503 on {endpoint}, got {resp.status_code}"
        body = resp.json()
        assert body["status"] == "unavailable"
        assert body["modality"] == "xray"
        if endpoint == "/predict/classification":
            assert body["predicted_class"] is None
            assert body["probabilities"] == {}
        elif endpoint == "/predict/detection":
            assert body["detections"] == []
        elif endpoint == "/predict/segmentation":
            assert body["mask_path"] is None


# ---------------------------------------------------------------------------
# Invalid File Uploads & Unsupported Modality Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("modality", ["mri", "ct", "MRI", "CT", "ultrasound"])
def test_api_rejects_unsupported_modalities_without_simulation(
    modality: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_models_dir: Path,
    stub_detector: StubDetectionPredictor,
    sample_rgb_bytes: bytes,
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
    client = _make_client(tmp_path, monkeypatch, pipeline)

    for endpoint in (
        "/predict/classification",
        "/predict/detection",
        "/predict/segmentation",
        "/predict/full-analysis",
    ):
        resp = client.post(
            endpoint,
            files={"file": ("scan.png", sample_rgb_bytes, "image/png")},
            data={"modality": modality},
        )
        assert resp.status_code == 422
        body = resp.json()
        assert body["status"] == "unsupported_modality"
        assert body["error_code"] == "unsupported_modality"
        assert "not" in body["detail"].lower() or "unsupported" in body["detail"].lower()

        # Also reject when passed via query parameter
        resp_q = client.post(
            f"{endpoint}?modality={modality}",
            files={"file": ("scan.png", sample_rgb_bytes, "image/png")},
        )
        assert resp_q.status_code == 422
        assert resp_q.json()["error_code"] == "unsupported_modality"


def test_api_rejects_invalid_file_uploads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_models_dir: Path,
    stub_detector: StubDetectionPredictor,
    sample_rgb_bytes: bytes,
) -> None:
    cls_pred = ClassificationPredictor(
        checkpoint_path=synthetic_models_dir / "best_classifier.pth",
        config_path=synthetic_models_dir / "classifier_config.json",
        class_mapping_path=synthetic_models_dir / "class_mapping.json",
        device="cpu",
    )
    pipeline = BoneGuardPipeline(
        models_dir=synthetic_models_dir,
        output_dir=tmp_path / "outputs",
        device="cpu",
        classifier=cls_pred,
        detector=stub_detector,
        segmenter=SegmentationPredictor(checkpoint_path=tmp_path / "missing_seg.pth", device="cpu"),
    )
    client = _make_client(tmp_path, monkeypatch, pipeline)

    # 1. Unsupported extension -> 400
    r_ext = client.post(
        "/predict/classification",
        files={"file": ("scan.dcm", sample_rgb_bytes, "application/octet-stream")},
    )
    assert r_ext.status_code == 400
    assert r_ext.json()["error_code"] == "unsupported_file_type"

    # 2. Unsupported MIME type -> 400
    r_mime = client.post(
        "/predict/classification",
        files={"file": ("scan.png", b"hello", "text/plain")},
    )
    assert r_mime.status_code == 400
    assert r_mime.json()["error_code"] == "unsupported_mime_type"

    # 3. Empty file -> 400
    r_empty = client.post(
        "/predict/classification",
        files={"file": ("scan.png", b"", "image/png")},
    )
    assert r_empty.status_code == 400
    assert r_empty.json()["error_code"] == "empty_file"

    # 4. Corrupt image bytes -> 422
    r_corrupt = client.post(
        "/predict/full-analysis",
        files={"file": ("corrupt.png", b"\x89PNG\r\n\x1a\nCORRUPT_BODY", "image/png")},
    )
    assert r_corrupt.status_code == 422
    assert r_corrupt.json()["error_code"] == "invalid_image"


# ---------------------------------------------------------------------------
# Loaded Models & Full-Analysis Integration
# ---------------------------------------------------------------------------


def test_api_loaded_endpoints_and_full_analysis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_models_dir: Path,
    stub_detector: StubDetectionPredictor,
    sample_rgb_bytes: bytes,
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
    client = _make_client(tmp_path, monkeypatch, pipeline)

    # /health -> ok, all 3 loaded
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert all(r_health.json()["models_loaded"].values())

    # /models/info -> loaded
    r_info = client.get("/models/info")
    assert r_info.status_code == 200
    for comp in ("classification", "detection", "segmentation"):
        assert r_info.json()["models"][comp]["status"] == "loaded"

    # POST /predict/classification (grayscale PNG upload)
    r_cls = client.post(
        "/predict/classification",
        files={"file": ("gray_xray.png", sample_gray_bytes, "image/png")},
        data={"modality": "xray"},
    )
    assert r_cls.status_code == 200
    cls_body = r_cls.json()
    assert cls_body["status"] == "ok"
    assert cls_body["predicted_class"] in ("Normal", "Benign", "Malignant")
    assert pytest.approx(sum(cls_body["probabilities"].values()), abs=1e-3) == 1.0

    # POST /predict/detection
    r_det = client.post(
        "/predict/detection",
        files={"file": ("xray.png", sample_rgb_bytes, "image/png")},
    )
    assert r_det.status_code == 200
    det_body = r_det.json()
    assert det_body["status"] == "ok"
    assert det_body["num_detections"] == 1
    assert det_body["detections"][0]["label"] == "Benign"
    assert Path(det_body["annotated_image_path"]).is_file()

    # POST /predict/segmentation
    r_seg = client.post(
        "/predict/segmentation",
        files={"file": ("xray.png", sample_rgb_bytes, "image/png")},
    )
    assert r_seg.status_code == 200
    seg_body = r_seg.json()
    assert seg_body["status"] == "ok"
    assert Path(seg_body["mask_path"]).is_file()
    assert Path(seg_body["overlay_path"]).is_file()

    # POST /predict/full-analysis
    r_full = client.post(
        "/predict/full-analysis",
        files={"file": ("xray.png", sample_rgb_bytes, "image/png")},
        data={"modality": "xray", "gradcam_alpha": "0.35"},
    )
    assert r_full.status_code == 200
    full_body = r_full.json()
    assert full_body["status"] == "ok"
    assert full_body["validation"]["is_valid"] is True
    assert full_body["classification"]["status"] == "ok"
    assert full_body["detection"]["status"] == "ok"
    assert full_body["segmentation"]["status"] == "ok"
    assert full_body["gradcam"]["status"] == "ok"
    assert Path(full_body["gradcam"]["original_path"]).is_file()
    assert Path(full_body["gradcam"]["heatmap_path"]).is_file()
    assert Path(full_body["gradcam"]["overlay_path"]).is_file()
    assert "not proof" in full_body["gradcam"]["disclaimer"].lower()


def test_api_partial_analysis_when_only_classifier_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_models_dir: Path,
    sample_rgb_bytes: bytes,
) -> None:
    cls_pred = ClassificationPredictor(
        checkpoint_path=synthetic_models_dir / "best_classifier.pth",
        config_path=synthetic_models_dir / "classifier_config.json",
        class_mapping_path=synthetic_models_dir / "class_mapping.json",
        device="cpu",
    )
    pipeline = BoneGuardPipeline(
        models_dir=tmp_path / "only_cls_models",
        output_dir=tmp_path / "outputs",
        device="cpu",
        classifier=cls_pred,
        detector=StubDetectionPredictor(available=False),
        segmenter=SegmentationPredictor(checkpoint_path=tmp_path / "missing_seg.pth", device="cpu"),
    )
    client = _make_client(tmp_path, monkeypatch, pipeline)

    resp = client.post(
        "/predict/full-analysis",
        files={"file": ("xray.png", sample_rgb_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "partial"
    assert body["classification"]["status"] == "ok"
    assert body["gradcam"]["status"] == "ok"
    assert body["detection"]["status"] == "unavailable"
    assert body["segmentation"]["status"] == "unavailable"
