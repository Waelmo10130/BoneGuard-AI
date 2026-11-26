"""Tests for model instantiation, predictors, Grad-CAM explainability, metrics, and reports."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.classification.model import (
    SUPPORTED_BACKBONES,
    BoneTumorClassifier,
    build_classifier,
    load_classifier_from_checkpoint,
)
from src.classification.predict import ClassificationPredictor
from src.classification.train import FocalLoss
from src.data.preprocessing import preprocess_image
from src.detection.predict import DetectionPredictor
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_hd95,
    compute_segmentation_dataset_metrics,
    compute_segmentation_metrics,
)
from src.evaluation.plots import (
    plot_accuracy_f1_curves,
    plot_confusion_matrix,
    plot_gradcam_grid,
    plot_loss_curves,
    plot_pr_curves,
    plot_roc_curves,
    plot_segmentation_grid,
)
from src.evaluation.report import (
    build_evaluation_report,
    generate_report_from_artifacts,
    render_markdown_report,
    save_evaluation_report,
)
from src.explainability.gradcam import (
    GRADCAM_DISCLAIMER,
    GradCAM,
    generate_gradcam_artifacts,
    resolve_gradcam_target_layer,
)
from src.segmentation.model import PurePyTorchUNet, build_segmentation_model
from src.segmentation.predict import (
    SegmentationPredictor,
    create_mask_overlay,
    extract_mask_contours,
)
from tests.conftest import make_synthetic_radiograph


# ---------------------------------------------------------------------------
# Classification & Segmentation Model Instantiation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backbone_name", SUPPORTED_BACKBONES)
def test_classifier_backbones_instantiate_and_forward(backbone_name: str, tmp_path: Path) -> None:
    model = build_classifier(
        backbone_name=backbone_name,
        num_classes=3,
        pretrained=False,
        dropout=0.2,
        backend="torchvision",
    )
    assert isinstance(model, BoneTumorClassifier)
    assert model.pretrained_loaded is False

    x = torch.randn(2, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 3)

    target_layer = model.get_gradcam_target_layer()
    assert isinstance(target_layer, torch.nn.Module)

    # Freezing backbone keeps classification head trainable
    model.set_backbone_trainable(False)
    head_trainable = any(
        p.requires_grad for head in model.get_head_modules() for p in head.parameters()
    )
    assert head_trainable is True

    # FocalLoss smoke check
    loss_fn = FocalLoss(gamma=2.0)
    loss = loss_fn(logits, torch.tensor([0, 2], dtype=torch.long))
    assert torch.isfinite(loss) and float(loss.item()) >= 0.0

    # Checkpoint save & reload
    ckpt_path = tmp_path / f"{backbone_name}.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "backbone": backbone_name,
                "num_classes": 3,
                "dropout": 0.2,
                "backend": "torchvision",
            },
        },
        ckpt_path,
    )
    reloaded, _ = load_classifier_from_checkpoint(ckpt_path, device="cpu")
    reloaded.eval()
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x), atol=1e-5)


def test_unet_segmentation_model_instantiation_and_forward() -> None:
    # Pure PyTorch U-Net fallback
    pure_model, pure_meta = build_segmentation_model(
        encoder_name="pure_pytorch_unet",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        force_fallback=True,
        base_channels=8,
    )
    assert isinstance(pure_model, PurePyTorchUNet)
    assert pure_meta["backend"] == "pure_pytorch_unet"

    x = torch.randn(2, 3, 64, 64)
    out = pure_model(x)
    assert out.shape == (2, 1, 64, 64)

    # Default builder (uses smp.Unet if available with encoder_weights=None, or falls back)
    auto_model, auto_meta = build_segmentation_model(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        force_fallback=False,
    )
    assert auto_meta["architecture"] == "unet"
    out_auto = auto_model(x)
    assert out_auto.shape == (2, 1, 64, 64)


# ---------------------------------------------------------------------------
# Predictor Unavailable Behavior & Output Formatting
# ---------------------------------------------------------------------------


def test_predictors_return_unavailable_without_fake_predictions(
    tmp_path: Path, sample_rgb_bytes: bytes
) -> None:
    cls_pred = ClassificationPredictor(
        checkpoint_path=tmp_path / "missing_cls.pth",
        config_path=tmp_path / "missing_cls.json",
        class_mapping_path=tmp_path / "missing_map.json",
        device="cpu",
    )
    assert cls_pred.is_available is False
    assert cls_pred.unavailable_reason is not None
    cls_res = cls_pred.predict(sample_rgb_bytes)
    assert cls_res["status"] == "unavailable"
    assert cls_res["predicted_class"] is None
    assert cls_res["probabilities"] == {}
    assert cls_res["warnings"]

    det_pred = DetectionPredictor(
        weights_path=tmp_path / "missing_det.pt",
        config_path=tmp_path / "missing_det.yaml",
        device="cpu",
    )
    assert det_pred.is_available is False
    assert det_pred.unavailable_reason is not None
    det_res = det_pred.predict(sample_rgb_bytes)
    assert det_res["status"] == "unavailable"
    assert det_res["detections"] == []
    assert det_res["num_detections"] == 0
    assert det_res["top_label"] is None

    seg_pred = SegmentationPredictor(
        checkpoint_path=tmp_path / "missing_seg.pth",
        config_path=tmp_path / "missing_seg.json",
        device="cpu",
    )
    assert seg_pred.is_available is False
    assert seg_pred.unavailable_reason is not None
    seg_res = seg_pred.predict(sample_rgb_bytes)
    assert seg_res["status"] == "unavailable"
    assert seg_res["mask_path"] is None
    assert seg_res["tumor_area_pixels"] == 0
    assert seg_res["contours"] == []


def test_loaded_predictors_and_output_formatting(
    synthetic_models_dir: Path, sample_rgb_bytes: bytes, tmp_path: Path
) -> None:
    # 1. ClassificationPredictor
    cls_pred = ClassificationPredictor(
        checkpoint_path=synthetic_models_dir / "best_classifier.pth",
        config_path=synthetic_models_dir / "classifier_config.json",
        class_mapping_path=synthetic_models_dir / "class_mapping.json",
        device="cpu",
    )
    assert cls_pred.is_available is True
    assert cls_pred.target_layer is not None
    cls_res = cls_pred.predict(sample_rgb_bytes)
    assert cls_res["status"] == "ok"
    assert cls_res["modality"] == "xray"
    assert cls_res["predicted_class"] in ("Normal", "Benign", "Malignant")
    assert pytest.approx(sum(cls_res["probabilities"].values()), abs=1e-3) == 1.0
    assert cls_res["image_dimensions"]["original_width"] == 128
    assert cls_res["image_dimensions"]["original_height"] == 96

    # 2. SegmentationPredictor + contour/overlay helpers
    seg_pred = SegmentationPredictor(
        checkpoint_path=synthetic_models_dir / "best_segmenter.pth",
        config_path=synthetic_models_dir / "segmentation_config.json",
        device="cpu",
    )
    assert seg_pred.is_available is True
    seg_out_dir = tmp_path / "seg_outputs"
    seg_res = seg_pred.predict(
        sample_rgb_bytes,
        threshold=0.0,  # Force foreground pixels so contour/overlay formatting is exercised
        save_dir=seg_out_dir,
        output_stem="sample",
        save_outputs=True,
    )
    assert seg_res["status"] == "ok"
    assert Path(seg_res["mask_path"]).is_file()
    assert Path(seg_res["overlay_path"]).is_file()
    assert seg_res["tumor_area_pixels"] == 128 * 96
    assert seg_res["tumor_area_ratio"] == pytest.approx(1.0)
    assert seg_res["num_contours"] >= 1

    bin_mask = np.zeros((64, 64), dtype=np.uint8)
    bin_mask[16:48, 20:44] = 1
    contours = extract_mask_contours(bin_mask)
    assert len(contours) == 1
    assert contours[0]["bbox_xyxy"][0] == 20
    overlay = create_mask_overlay(np.zeros((64, 64, 3), dtype=np.uint8), bin_mask)
    assert overlay.shape == (64, 64, 3)

    # 3. DetectionPredictor formatting (with mocked YOLO backend)
    det_pred = DetectionPredictor(weights_path=tmp_path / "absent.pt", device="cpu")
    fake_boxes = SimpleNamespace(
        xyxy=torch.tensor([[10.0, 15.0, 60.0, 70.0], [5.0, 5.0, 140.0, 100.0]]),
        conf=torch.tensor([0.42, 0.91]),
        cls=torch.tensor([0, 1]),
    )
    fake_result = SimpleNamespace(boxes=fake_boxes, names={0: "Benign", 1: "Malignant"})
    det_pred._model = SimpleNamespace(predict=lambda **kwargs: [fake_result])
    det_pred.model_version = "yolov8n-mock"

    vis_path = tmp_path / "det_vis.png"
    det_res = det_pred.predict(sample_rgb_bytes, save_vis_path=vis_path)
    assert det_res["status"] == "ok"
    assert det_res["num_detections"] == 2
    # Sorted descending by confidence; coordinates clipped to 128x96
    assert det_res["top_label"] == "Malignant"
    assert det_res["top_confidence"] == pytest.approx(0.91, abs=1e-4)
    assert det_res["detections"][0]["bbox_xyxy"] == [5.0, 5.0, 128.0, 96.0]
    assert det_res["detections"][1]["label"] == "Benign"
    assert vis_path.is_file()


# ---------------------------------------------------------------------------
# Grad-CAM Explainability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backbone_name", SUPPORTED_BACKBONES)
def test_gradcam_generation_and_overlay_saving(
    backbone_name: str, tmp_path: Path
) -> None:
    model = build_classifier(backbone_name=backbone_name, num_classes=3, pretrained=False)
    model.eval()

    pil_img = make_synthetic_radiograph(width=120, height=90, mode="RGB", seed=77)
    orig_rgb = np.asarray(pil_img, dtype=np.uint8)
    tensor, meta = preprocess_image(orig_rgb, image_size=(64, 64), keep_aspect_ratio=True)

    layer, layer_name = resolve_gradcam_target_layer(model, architecture=backbone_name)
    assert isinstance(layer, torch.nn.Module)
    assert layer_name

    cam_engine = GradCAM(model=model, architecture=backbone_name)
    cam_small, cls_idx, conf = cam_engine.generate(tensor)
    assert cam_small.shape == (64, 64)
    assert 0 <= cls_idx < 3
    assert 0.0 <= conf <= 1.0
    assert float(cam_small.min()) >= 0.0 and float(cam_small.max()) <= 1.0

    out_dir = tmp_path / f"gradcam_{backbone_name}"
    result = generate_gradcam_artifacts(
        model=model,
        input_tensor=tensor,
        original_image=orig_rgb,
        transform_meta=meta,
        class_names=["Normal", "Benign", "Malignant"],
        architecture=backbone_name,
        alpha=0.4,
        output_dir=out_dir,
        prefix="test",
        save_outputs=True,
    )
    assert result.cam_map.shape == (90, 120)
    assert result.heatmap_image.shape == (90, 120, 3)
    assert result.overlay_image.shape == (90, 120, 3)
    assert Path(result.original_path).is_file()
    assert Path(result.heatmap_path).is_file()
    assert Path(result.overlay_path).is_file()
    assert result.metadata["is_diagnostic_proof"] is False
    assert GRADCAM_DISCLAIMER in result.disclaimer

    as_dict = result.to_dict(include_arrays=False)
    assert "cam_map" not in as_dict
    assert as_dict["overlay_path"] == result.overlay_path


# ---------------------------------------------------------------------------
# Evaluation Metrics, Plots & Report Generation
# ---------------------------------------------------------------------------


def test_classification_and_segmentation_metrics_and_reports(tmp_path: Path) -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]  # 1 malignant false negative (last sample)
    y_prob = [
        [0.90, 0.08, 0.02],
        [0.40, 0.55, 0.05],
        [0.10, 0.80, 0.10],
        [0.05, 0.85, 0.10],
        [0.05, 0.10, 0.85],
        [0.60, 0.20, 0.20],
    ]
    cls_metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=["Normal", "Benign", "Malignant"],
        malignant_class="Malignant",
    )
    assert cls_metrics["num_samples"] == 6
    assert cls_metrics["accuracy"] == pytest.approx(4 / 6)
    assert cls_metrics["malignant_sensitivity"] == pytest.approx(0.5)
    assert cls_metrics["malignant_false_negatives"] == 1
    assert cls_metrics["malignant_false_negative_rate"] == pytest.approx(0.5)
    assert cls_metrics["auroc_macro_ovr"] is not None
    assert cls_metrics["pr_auc_macro"] is not None
    assert "Malignant" in cls_metrics["per_class"]

    # Segmentation & HD95 edge cases
    empty = np.zeros((32, 32), dtype=np.uint8)
    box_gt = np.zeros((32, 32), dtype=np.uint8)
    box_gt[8:20, 8:20] = 1
    box_pred_shifted = np.zeros((32, 32), dtype=np.uint8)
    box_pred_shifted[10:22, 8:20] = 1

    assert compute_hd95(empty, empty) == 0.0
    assert compute_hd95(empty, box_gt) is None
    assert compute_hd95(box_gt, box_gt) == 0.0
    hd_shifted = compute_hd95(box_pred_shifted, box_gt)
    assert hd_shifted is not None and hd_shifted > 0.0

    m_single = compute_segmentation_metrics(box_pred_shifted, box_gt)
    assert 0.0 < m_single["dice"] < 1.0
    assert 0.0 < m_single["iou"] < 1.0

    seg_dataset_metrics = compute_segmentation_dataset_metrics(
        pred_masks=[empty, box_pred_shifted],
        gt_masks=[empty, box_gt],
    )
    assert seg_dataset_metrics["num_samples"] == 2
    assert seg_dataset_metrics["both_empty_count"] == 1
    assert seg_dataset_metrics["positive_gt_count"] == 1
    assert seg_dataset_metrics["positive_gt_metrics"]["dice_mean"] == pytest.approx(m_single["dice"])

    # Plotting functions generate valid PNGs
    fig_dir = tmp_path / "figures"
    history = {
        "epoch": [1, 2],
        "train_loss": [0.9, 0.6],
        "val_loss": [0.85, 0.55],
        "val_accuracy": [0.6, 0.75],
        "val_macro_f1": [0.58, 0.72],
    }
    p1 = plot_loss_curves(history, fig_dir / "loss.png")
    p2 = plot_accuracy_f1_curves(history, fig_dir / "acc_f1.png")
    p3 = plot_confusion_matrix(cls_metrics["confusion_matrix"], ["Normal", "Benign", "Malignant"], fig_dir / "cm.png")
    p4 = plot_roc_curves(y_true, y_prob, ["Normal", "Benign", "Malignant"], fig_dir / "roc.png")
    p5 = plot_pr_curves(y_true, y_prob, ["Normal", "Benign", "Malignant"], fig_dir / "pr.png")
    p6 = plot_segmentation_grid(
        [{"image": np.zeros((32, 32, 3), dtype=np.uint8), "gt_mask": box_gt, "pred_mask": box_pred_shifted}],
        fig_dir / "seg_grid.png",
    )
    p7 = plot_gradcam_grid(
        [
            {
                "original": np.zeros((32, 32, 3), dtype=np.uint8),
                "heatmap": np.zeros((32, 32, 3), dtype=np.uint8),
                "overlay": np.zeros((32, 32, 3), dtype=np.uint8),
                "title": "Sample",
            }
        ],
        fig_dir / "gradcam_grid.png",
    )
    for fig_path in (p1, p2, p3, p4, p5, p6, p7):
        assert Path(fig_path).is_file() and Path(fig_path).stat().st_size > 0

    # Report generation
    report = build_evaluation_report(
        classification_metrics=cls_metrics,
        detection_metrics=None,
        segmentation_metrics=seg_dataset_metrics,
    )
    assert report["actual_measured_metrics"]["classification"]["status"] == "measured"
    assert report["actual_measured_metrics"]["detection"]["status"] == "not_measured"
    assert report["actual_measured_metrics"]["segmentation"]["status"] == "measured"
    gaps_text = json.dumps(report["missing_or_unvalidated_capabilities"]).lower()
    assert "mri" in gaps_text and "ct" in gaps_text

    md = render_markdown_report(report)
    assert "## A. Actual Measured Metrics" in md
    assert "## B. Illustrative Examples & Visual Artifacts" in md
    assert "## C. Missing or Unvalidated Capabilities" in md

    rep_dir = tmp_path / "reports"
    saved = save_evaluation_report(report, output_dir=rep_dir, basename="eval_test")
    assert Path(saved["json_path"]).is_file()
    assert Path(saved["markdown_path"]).is_file()

    (rep_dir / "classification_metrics.json").write_text(json.dumps(cls_metrics), encoding="utf-8")
    summary_paths = generate_report_from_artifacts(
        reports_dir=rep_dir,
        figures_dir=fig_dir,
        output_dir=rep_dir,
        basename="evaluation_summary",
    )
    assert Path(summary_paths["json_path"]).is_file()
    assert Path(summary_paths["markdown_path"]).is_file()
