"""End-to-end synthetic smoke test pipeline for BoneGuard AI.

Verifies the complete flow without requiring full dataset training:
1. Synthetic BTXRD ingestion & zero-leakage splitting
2. YOLO detection data preparation (with GT verification figure)
3. Classification dataset -> forward pass -> FocalLoss -> backward/step -> checkpoint save/load
4. Segmentation dataset -> PurePyTorchUNet forward -> CombinedSegmentationLoss -> checkpoint save/load
5. Grad-CAM artifact generation & overlay saving
6. Evaluation metrics + JSON/Markdown report generation
7. FastAPI TestClient `POST /predict/full-analysis` end-to-end inference
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from torch.utils.data import DataLoader

from src.api.main import create_app
from src.api.pipeline import BoneGuardPipeline
from src.classification.model import build_classifier
from src.classification.predict import ClassificationPredictor
from src.classification.train import FocalLoss
from src.data.annotations import CLASS_3_NAMES
from src.data.dataset import BTXRDClassificationDataset
from src.data.preprocessing import build_eval_transform, preprocess_image
from src.detection.prepare_data import prepare_yolo_dataset
from src.evaluation.metrics import compute_classification_metrics, compute_segmentation_dataset_metrics
from src.evaluation.report import build_evaluation_report, save_evaluation_report
from src.explainability.gradcam import generate_gradcam_artifacts
from src.segmentation.dataset import BTXRDSegmentationDataset
from src.segmentation.model import build_segmentation_model
from src.segmentation.predict import SegmentationPredictor
from src.segmentation.train import CombinedSegmentationLoss
from src.utils.reproducibility import set_seed
from tests.conftest import StubDetectionPredictor


def run_smoke_pipeline(
    work_dir: Path,
    workspace: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute a complete end-to-end synthetic pipeline inside ``work_dir``."""
    set_seed(42)
    raw_dir: Path = workspace["raw_dir"]
    splits_dir: Path = workspace["splits_dir"]
    models_dir = work_dir / "models"
    outputs_dir = work_dir / "outputs"
    det_proc_dir = work_dir / "data" / "processed" / "detection"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify splits exist and have zero leakage
    assert workspace["split_summary"]["leakage_verification"]["verified_zero_leakage"] is True

    # 2. Detection YOLO dataset preparation
    det_prep = prepare_yolo_dataset(
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        processed_dir=det_proc_dir,
        class_mode="superclass_2",
        include_normal_negatives=True,
        copy_mode="copy",
        gt_verification_fig=outputs_dir / "figures" / "det_gt_smoke.png",
        summary_path=outputs_dir / "reports" / "det_prep_smoke.json",
        seed=42,
    )
    assert Path(det_prep["data_yaml"]).is_file()
    assert det_prep["totals"]["exported_images"] == 12
    assert det_prep["totals"]["polygon_fallback_images"] >= 1

    # 3. Classification training step + checkpoint save/reload
    cls_ds = BTXRDClassificationDataset(
        splits_dir / "train.csv",
        raw_dir=raw_dir,
        task="3class",
        transform=build_eval_transform((64, 64)),
    )
    cls_loader = DataLoader(cls_ds, batch_size=min(4, len(cls_ds)), shuffle=False)
    cls_model = build_classifier(backbone_name="efficientnet_b0", num_classes=3, pretrained=False)
    cls_model.train()
    cls_opt = torch.optim.AdamW(cls_model.parameters(), lr=1e-3)
    cls_loss_fn = FocalLoss(gamma=2.0)

    bx, by = next(iter(cls_loader))
    cls_opt.zero_grad()
    cls_logits = cls_model(bx)
    cls_loss = cls_loss_fn(cls_logits, by)
    cls_loss.backward()
    cls_opt.step()
    assert torch.isfinite(cls_loss)

    cls_cfg = {
        "backbone": "efficientnet_b0",
        "backend": "torchvision",
        "num_classes": 3,
        "dropout": 0.3,
        "image_size": [64, 64],
        "keep_aspect_ratio": False,
        "class_names": list(CLASS_3_NAMES),
        "model_version": "efficientnet_b0-smoke-v1",
    }
    torch.save(
        {
            "model_state_dict": cls_model.state_dict(),
            "config": cls_cfg,
            "class_names": list(CLASS_3_NAMES),
        },
        models_dir / "best_classifier.pth",
    )
    (models_dir / "classifier_config.json").write_text(json.dumps(cls_cfg), encoding="utf-8")
    (models_dir / "class_mapping.json").write_text(
        json.dumps({"class_names": list(CLASS_3_NAMES)}), encoding="utf-8"
    )

    cls_predictor = ClassificationPredictor(
        checkpoint_path=models_dir / "best_classifier.pth",
        config_path=models_dir / "classifier_config.json",
        class_mapping_path=models_dir / "class_mapping.json",
        device="cpu",
    )
    assert cls_predictor.is_available is True

    # 4. Segmentation training step + checkpoint save/reload
    seg_ds = BTXRDSegmentationDataset(
        splits_dir / "train.csv",
        raw_dir=raw_dir,
        image_size=(64, 64),
        include_normals=True,
    )
    seg_loader = DataLoader(seg_ds, batch_size=min(4, len(seg_ds)), shuffle=False)
    seg_model, seg_meta = build_segmentation_model(
        encoder_name="pure_pytorch_unet",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        force_fallback=True,
        base_channels=8,
    )
    seg_model.train()
    seg_opt = torch.optim.AdamW(seg_model.parameters(), lr=1e-3)
    seg_loss_fn = CombinedSegmentationLoss(dice_weight=0.5, bce_weight=0.5, classes=1)

    sx, sm = next(iter(seg_loader))
    seg_opt.zero_grad()
    seg_logits = seg_model(sx)
    seg_loss = seg_loss_fn(seg_logits, sm)
    seg_loss.backward()
    seg_opt.step()
    assert torch.isfinite(seg_loss)

    seg_cfg = {
        "model_version": "unet-smoke-v1",
        "architecture": seg_meta["architecture"],
        "backend": seg_meta["backend"],
        "encoder_name": seg_meta["encoder_name"],
        "in_channels": 3,
        "classes": 1,
        "image_size": [64, 64],
        "keep_aspect_ratio": False,
        "threshold": 0.5,
    }
    torch.save(
        {
            "model_state_dict": seg_model.state_dict(),
            "model_meta": seg_meta,
            "image_size": [64, 64],
            "classes": 1,
            "in_channels": 3,
            "threshold": 0.5,
            "model_version": "unet-smoke-v1",
        },
        models_dir / "best_segmenter.pth",
    )
    (models_dir / "segmentation_config.json").write_text(json.dumps(seg_cfg), encoding="utf-8")

    seg_predictor = SegmentationPredictor(
        checkpoint_path=models_dir / "best_segmenter.pth",
        config_path=models_dir / "segmentation_config.json",
        device="cpu",
    )
    assert seg_predictor.is_available is True

    # 5. Grad-CAM on a synthetic radiograph
    sample_img_path = raw_dir / "images" / "IMG0008.png"
    tensor, orig_rgb, transform_meta = cls_predictor.preprocess(sample_img_path)
    cam_res = generate_gradcam_artifacts(
        model=cls_predictor.model,
        input_tensor=tensor,
        original_image=orig_rgb,
        transform_meta=transform_meta,
        class_names=list(CLASS_3_NAMES),
        architecture="efficientnet_b0",
        output_dir=outputs_dir / "figures",
        prefix="smoke_gradcam",
        save_outputs=True,
    )
    assert Path(cam_res.overlay_path).is_file()

    # 6. Metrics & Evaluation Report
    with torch.no_grad():
        cls_model.eval()
        probs_np = torch.softmax(cls_model(bx), dim=1).cpu().numpy()
        preds_np = np.argmax(probs_np, axis=1)
        seg_model.eval()
        seg_pred_masks = (torch.sigmoid(seg_model(sx)[:, 0]).cpu().numpy() >= 0.5).astype(np.uint8)
        seg_gt_masks = (sm[:, 0].cpu().numpy() > 0.5).astype(np.uint8)

    cls_metrics = compute_classification_metrics(
        y_true=by.cpu().numpy(),
        y_pred=preds_np,
        y_prob=probs_np,
        class_names=list(CLASS_3_NAMES),
    )
    seg_metrics = compute_segmentation_dataset_metrics(seg_pred_masks, seg_gt_masks)
    report = build_evaluation_report(
        classification_metrics=cls_metrics,
        detection_metrics=None,
        segmentation_metrics=seg_metrics,
    )
    rep_paths = save_evaluation_report(report, output_dir=outputs_dir / "reports", basename="smoke_report")
    assert Path(rep_paths["json_path"]).is_file()
    assert Path(rep_paths["markdown_path"]).is_file()

    # 7. FastAPI full-analysis smoke check
    pipeline = BoneGuardPipeline(
        models_dir=models_dir,
        output_dir=outputs_dir,
        device="cpu",
        classifier=cls_predictor,
        detector=StubDetectionPredictor(available=True),
        segmenter=seg_predictor,
    )
    app = create_app(pipeline=pipeline, output_dir=outputs_dir, device="cpu")
    client = TestClient(app)

    img_bytes = sample_img_path.read_bytes()
    resp = client.post(
        "/predict/full-analysis",
        files={"file": ("IMG0008.png", img_bytes, "image/png")},
        data={"modality": "xray"},
    )
    assert resp.status_code == 200
    api_body = resp.json()
    assert api_body["status"] == "ok"
    assert api_body["classification"]["status"] == "ok"
    assert api_body["detection"]["status"] == "ok"
    assert api_body["segmentation"]["status"] == "ok"
    assert api_body["gradcam"]["status"] == "ok"

    return {
        "cls_loss": float(cls_loss.item()),
        "seg_loss": float(seg_loss.item()),
        "report_paths": rep_paths,
        "api_request_id": api_body["request_id"],
    }


def test_end_to_end_smoke_pipeline(
    tmp_path: Path,
    synthetic_btxrd_workspace: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full synthetic pipeline from raw data to FastAPI full-analysis."""
    work_dir = tmp_path / "smoke_work"
    monkeypatch.setenv("BONEGUARD_OUTPUTS_DIR", str(work_dir / "outputs"))
    summary = run_smoke_pipeline(work_dir=work_dir, workspace=synthetic_btxrd_workspace)
    assert np.isfinite(summary["cls_loss"])
    assert np.isfinite(summary["seg_loss"])
    assert Path(summary["report_paths"]["json_path"]).is_file()
