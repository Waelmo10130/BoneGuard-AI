"""Unit and contract tests for Phase 2 modules, policies, architectures, and deliverables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.classification.fusion import MetadataEncoder
from src.phase2.phase_b_classification import apply_radiograph_preprocessing
from src.phase2.phase_bf_fast_160 import SubsetMetadataEncoder
from src.phase2.phase_c_calibration_thresholds import _apply_ovr_policy, _apply_review_policy, apply_temperature_scaling
from src.phase2.phase_d_localization import _box_iou_np, _decode_spatial_best_box
from src.phase2.phase_e_train_groupnorm import GroupNormUNet, _soft_dice_loss
from src.phase2.phase_f_lite import PureFusionHead


def test_radiograph_preprocessing_modes_and_invalid() -> None:
    rng = np.random.default_rng(7)
    rgb = rng.integers(10, 240, size=(32, 32, 3), dtype=np.uint8)
    for mode in ("standard", "clahe", "robust_p1_p99", "clahe_robust"):
        out = apply_radiograph_preprocessing(rgb, prep_mode=mode)
        assert out.shape == (32, 32, 3)
        assert out.dtype == np.uint8
    try:
        apply_radiograph_preprocessing(rgb, prep_mode="invalid_mode")
        assert False, "Expected ValueError for unsupported prep_mode"
    except ValueError:
        pass


def test_subset_metadata_encoder_and_pure_fusion_head() -> None:
    df = pd.DataFrame(
        [
            {"age": 20.0, "gender": "M", "anatomical_region": "lower limb", "view_type": "frontal"},
            {"age": 40.0, "gender": "F", "anatomical_region": "pelvis", "view_type": "lateral"},
        ]
    )
    base = MetadataEncoder.fit_from_dataframe(df, mode="clinical_11d")
    sub = SubsetMetadataEncoder(base, [0, 1, 2, 3, 4], "F3_img_demographics")
    assert sub.dim == 5
    assert sub.output_dim == 5
    assert sub.mode == "clinical_11d"
    none_vec = sub.encode_row(None)
    assert none_vec.shape == (5,)
    assert np.allclose(none_vec, np.array([0.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32))

    head_meta = PureFusionHead(feat_dim=16, meta_dim=5, hidden_dim=8, num_classes=3)
    head_img = PureFusionHead(feat_dim=16, meta_dim=0, hidden_dim=8, num_classes=3)
    f = torch.randn(3, 16)
    m = sub.encode_batch([None, df.iloc[0].to_dict(), df.iloc[1].to_dict()])
    assert head_meta(f, m).shape == (3, 3)
    assert head_img(f).shape == (3, 3)


def test_phase_c_decision_policies_and_temp_scaling() -> None:
    probs = np.array(
        [
            [0.48, 0.34, 0.18],  # argmax=0 Normal, P(Normal)<0.50 & P(Mal)>=0.15 -> guard escalates to Benign (1)
            [0.40, 0.24, 0.36],  # P(Mal)>=0.35 -> Malignant (2)
            [0.80, 0.15, 0.05],  # clear Normal -> stays Normal (0)
        ],
        dtype=np.float64,
    )
    ovr_35 = _apply_ovr_policy(probs, t_mal=0.35)
    assert ovr_35.tolist() == [0, 2, 0]

    rev = _apply_review_policy(probs, t_mal=0.35, t_norm_min=0.50)
    assert rev.tolist() == [1, 2, 0]

    logits = np.array([[1.0, 0.0, -1.0], [0.0, 2.0, 0.0]], dtype=np.float64)
    scaled = apply_temperature_scaling(logits, temperature=0.5)
    assert np.allclose(scaled.sum(axis=1), 1.0)
    raw = apply_temperature_scaling(logits, temperature=1.0)
    assert scaled[0, 0] > raw[0, 0]


def test_groupnorm_unet_batch_size_one_and_micro_dice() -> None:
    model = GroupNormUNet(in_channels=3, classes=1, base_channels=8)
    bn_count = sum(1 for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    assert bn_count == 0
    model.train()
    x1 = torch.randn(1, 3, 64, 64)
    y1 = model(x1)
    assert y1.shape == (1, 1, 64, 64)

    tgt = torch.zeros((2, 1, 64, 64))
    tgt[0, 0, 10:20, 10:20] = 1.0
    logits = torch.randn(2, 1, 64, 64, requires_grad=True)
    loss = _soft_dice_loss(logits, tgt, smooth=1.0)
    assert torch.isfinite(loss)
    assert 0.0 <= float(loss.item()) <= 1.0
    loss.backward()
    assert logits.grad is not None


def test_spatial_localizer_box_decode_and_iou() -> None:
    sp = torch.zeros((2, 5, 5, 5), dtype=torch.float32)
    sp[0, 0, 2, 3] = 5.0  # activate cell (gx=3, gy=2)
    sp[1, 0, 0, 0] = 4.0
    boxes, obj_p = _decode_spatial_best_box(sp)
    assert boxes.shape == (2, 4)
    assert obj_p.shape == (2,)
    assert torch.all((boxes >= 0.0) & (boxes <= 1.0))
    assert torch.all(boxes[:, 2] >= boxes[:, 0])
    assert torch.all(boxes[:, 3] >= boxes[:, 1])

    a = np.array([0.1, 0.1, 0.5, 0.5], dtype=np.float32)
    b = np.array([0.6, 0.6, 0.9, 0.9], dtype=np.float32)
    assert abs(_box_iou_np(a, a) - 1.0) < 1e-6
    assert _box_iou_np(a, b) == 0.0


def test_phase2_deliverables_and_phase1_preservation() -> None:
    required_files = [
        "docs/PHASE2_ERROR_ANALYSIS.md",
        "docs/PHASE2_OPTIMIZATION_RESULTS.md",
        "docs/PHASE2_ROI_LOCALIZATION.md",
        "outputs/reports/phase2_validation_error_analysis.json",
        "outputs/reports/phase2_error_cases.csv",
        "outputs/reports/phase2_model_comparison.csv",
        "outputs/reports/phase2_calibration_comparison.json",
        "outputs/reports/phase2_roi_comparison.json",
        "outputs/reports/phase2_segmentation_audit.json",
        "outputs/reports/phase2_final_audit.json",
        "outputs/phase2/reports/phase2_test_evaluation.json",
        "models/best_classifier.pth",
        "models/best_segmenter.pth",
    ]
    for p in required_files:
        assert Path(p).is_file(), f"Missing required artifact: {p}"

    assert Path("outputs/phase1_backup").is_dir()
    q_df = pd.read_csv("data/splits/quarantined_samples.csv")
    assert len(q_df) == 4

    final_audit = json.loads(Path("outputs/reports/phase2_final_audit.json").read_text(encoding="utf-8"))
    assert all(final_audit["deliverables_check"].values())
    assert final_audit["splits_and_quarantine"]["test_rows"] == 561

    roi_rep = json.loads(Path("outputs/reports/phase2_roi_comparison.json").read_text(encoding="utf-8"))
    sep = roi_rep["classification_comparison_strictly_separated"]
    assert "oracle_roi_upper_bound_E3b_DO_NOT_MIX" in sep
    assert sep["oracle_roi_upper_bound_E3b_DO_NOT_MIX"]["uses_labelme_at_inference"] is True
    assert sep["real_full_image_phase2_F3_img_demographics_val"]["uses_labelme_at_inference"] is False
    assert sep["predicted_roi_D1_val"]["uses_labelme_at_inference"] is False
    assert sep["dual_stream_full_plus_predicted_roi_D2_val"]["uses_labelme_at_inference"] is False
    assert roi_rep["detector_feasibility_and_training_status"]["mobilenetv3_small_spatial_localizer_160"]["status"] == "completed"
    assert Path("outputs/phase2/detection/mobilenetv3_spatial_160/best_localizer.pth").is_file()

    cal_rep = json.loads(Path("outputs/reports/phase2_calibration_comparison.json").read_text(encoding="utf-8"))
    rec_ops = cal_rep["recommended_operating_points_val"]
    assert rec_ops["balanced_primary_ovr"]["probability_source"] == "raw"
    assert rec_ops["experimental_review_mode_ovr"]["probability_source"] == "raw"
    assert rec_ops["experimental_review_with_normal_guard"]["probability_source"] == "raw"

    test_rep = json.loads(Path("outputs/phase2/reports/phase2_test_evaluation.json").read_text(encoding="utf-8"))
    d_test = test_rep["phase2_D_automatic_localization_strictly_separated"]
    assert d_test["uses_labelme_at_inference"] is False
    assert d_test["D1_predicted_roi_only"] is not None
    assert d_test["D2_dual_full_plus_predicted_roi"] is not None

    seg_rep = json.loads(Path("outputs/reports/phase2_segmentation_audit.json").read_text(encoding="utf-8"))
    assert seg_rep["phase2_controlled_experiment"]["status"] == "completed"
    assert seg_rep["phase2_controlled_experiment"]["epochs_completed"] == 5

    # Ensure no stale aborted best_classifier.pth conflicts with head_checkpoint.pt in F2..F4
    for fid in ("F2_img_age", "F3_img_demographics", "F4_img_view"):
        fdir = Path("outputs/phase2/checkpoints") / fid
        assert (fdir / "head_checkpoint.pt").is_file()
        assert not (fdir / "best_classifier.pth").exists()
