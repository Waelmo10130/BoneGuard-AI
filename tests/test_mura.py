"""Unit and integration tests for Stanford MURA-v1.1 auxiliary pretraining and transfer."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch
from PIL import Image

from src.classification.fusion import MetadataEncoder, MetadataFusionClassifier
from src.classification.model import build_classifier
from src.data.annotations import CLASS_3_NAMES
from src.mura import (
    MURA_CLASS_NAMES,
    MURA_CLASS_TO_IDX,
    SUPPORTED_MURA_BACKBONES,
    MURADataMissingError,
    MURADataset,
    MURAPretrainModel,
    MURAPretrainTrainer,
    aggregate_study_predictions,
    evaluate_mura_model,
    export_mura_backbone,
    load_mura_manifest,
    nt_xent_loss,
    parse_mura_path_metadata,
    resolve_mura_root,
)
from tests.conftest import make_synthetic_radiograph


def _build_synthetic_mura_root(tmp_path: Path) -> Path:
    """Create a synthetic MURA-v1.1 directory tree inside ``tmp_path``."""
    mura_root = tmp_path / "mura" / "MURA-v1.1"

    specs: List[Tuple[str, str, str, str, int]] = [
        # split, body_part, patient, study_folder, label (0=Normal, 1=Abnormal)
        ("train", "XR_HAND", "patient00001", "study1_negative", 0),
        ("train", "XR_HAND", "patient00001", "study1_negative", 0),
        ("train", "XR_WRIST", "patient00002", "study1_positive", 1),
        ("train", "XR_WRIST", "patient00002", "study1_positive", 1),
        ("train", "XR_ELBOW", "patient00003", "study1_negative", 0),
        ("train", "XR_ELBOW", "patient00004", "study1_positive", 1),
        ("valid", "XR_HAND", "patient00010", "study1_negative", 0),
        ("valid", "XR_HAND", "patient00010", "study1_negative", 0),
        ("valid", "XR_WRIST", "patient00011", "study1_positive", 1),
        ("valid", "XR_WRIST", "patient00011", "study1_positive", 1),
    ]

    paths_by_split: Dict[str, List[str]] = {"train": [], "valid": []}
    studies_by_split: Dict[str, Dict[str, int]] = {"train": {}, "valid": {}}

    for idx, (split, body_part, patient, study_folder, label) in enumerate(specs):
        study_rel = f"MURA-v1.1/{split}/{body_part}/{patient}/{study_folder}/"
        img_rel = f"{study_rel}image{(idx % 2) + 1}.png"
        img_abs = mura_root.parent / img_rel
        img_abs.parent.mkdir(parents=True, exist_ok=True)
        lesion = (20, 20, 48, 48) if label == 1 else None
        make_synthetic_radiograph(80, 80, mode="L", seed=500 + idx, lesion_box=lesion).save(img_abs)

        paths_by_split[split].append(img_rel)
        studies_by_split[split][study_rel] = label

    for split in ("train", "valid"):
        (mura_root / f"{split}_image_paths.csv").write_text(
            "\n".join(paths_by_split[split]) + "\n", encoding="utf-8"
        )
        study_lines = [f"{s},{lbl}" for s, lbl in studies_by_split[split].items()]
        (mura_root / f"{split}_labeled_studies.csv").write_text(
            "\n".join(study_lines) + "\n", encoding="utf-8"
        )

    return mura_root


def test_mura_binary_only_labels_and_non_btxrd_separation(tmp_path: Path) -> None:
    assert MURA_CLASS_NAMES == ("Normal", "Abnormal")
    assert MURA_CLASS_TO_IDX == {"Normal": 0, "Abnormal": 1}
    assert "Benign" not in MURA_CLASS_NAMES
    assert "Malignant" not in MURA_CLASS_NAMES
    assert "Abnormal" not in CLASS_3_NAMES

    mura_root = _build_synthetic_mura_root(tmp_path)
    resolved = resolve_mura_root(mura_root.parent)
    assert resolved == mura_root

    train_df = load_mura_manifest(mura_root, split="train", verify_files=True)
    valid_df = load_mura_manifest(mura_root, split="valid", verify_files=True)
    assert len(train_df) == 6
    assert len(valid_df) == 4
    assert set(train_df["label"].unique()).issubset({0, 1})
    assert set(train_df["label_name"].unique()).issubset({"Normal", "Abnormal"})

    meta = parse_mura_path_metadata("MURA-v1.1/valid/XR_WRIST/patient00011/study1_positive/image1.png")
    assert meta["body_part"] == "XR_WRIST"
    assert meta["patient_id"] == "XR_WRIST/patient00011"
    assert meta["study_id"] == "XR_WRIST/patient00011/study1_positive"

    # Supervised & SSL datasets
    ds_sup = MURADataset(train_df, mode="supervised", image_size=(64, 64), return_metadata=True)
    x_sup, y_sup, m_sup = ds_sup[0]
    assert x_sup.shape == (3, 64, 64)
    assert y_sup in (0, 1)
    assert m_sup["label_name"] in ("Normal", "Abnormal")

    ds_ssl = MURADataset(train_df, mode="ssl", image_size=(64, 64))
    (v1, v2), y_ssl = ds_ssl[0]
    assert v1.shape == (3, 64, 64) and v2.shape == (3, 64, 64)
    assert y_ssl in (0, 1)


def test_mura_missing_data_raises_and_cli_exits_with_code_2(tmp_path: Path) -> None:
    missing_dir = tmp_path / "nonexistent_mura"
    with pytest.raises(MURADataMissingError) as exc_info:
        load_mura_manifest(missing_dir, split="train")
    assert "aimi.stanford.edu" in str(exc_info.value)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.mura.pretrain",
            "--config",
            "configs/mura_pretrain.yaml",
            "--mura-dir",
            str(missing_dir),
            "--no-pretrained",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "Stanford MURA-v1.1" in proc.stderr


def test_mura_supervised_ssl_resume_eval_and_btxrd_backbone_transfer(tmp_path: Path) -> None:
    mura_root = _build_synthetic_mura_root(tmp_path)
    out_dir = tmp_path / "mura_out"

    cfg = {
        "data": {
            "mura_dir": str(mura_root),
            "image_size": [64, 64],
            "keep_aspect_ratio": False,
            "num_workers": 0,
        },
        "model": {
            "backbone": "efficientnet_b0",
            "pretrained": False,
            "dropout": 0.1,
            "projection_dim": 64,
        },
        "training": {
            "seed": 42,
            "mode": "supervised",
            "epochs": 1,
            "batch_size": 2,
            "lr": 1e-3,
            "amp": False,
        },
        "outputs": {
            "checkpoint_path": str(out_dir / "mura_pretrained.pth"),
            "last_checkpoint_path": str(out_dir / "last_mura_pretrained.pth"),
            "exported_backbone_path": str(out_dir / "mura_backbone.pth"),
            "history_path": str(out_dir / "mura_history.csv"),
            "metrics_path": str(out_dir / "mura_metrics.json"),
        },
    }

    # 1. Supervised 1 epoch
    trainer = MURAPretrainTrainer(cfg)
    sup_summary = trainer.run(mode="supervised", mura_dir=str(mura_root), epochs=1, batch_size=2)
    assert sup_summary["epochs_completed"] == 1
    assert Path(sup_summary["last_checkpoint_path"]).is_file()
    assert Path(sup_summary["exported_backbone_path"]).is_file()
    assert sup_summary["validation_metrics"]["num_studies"] == 2
    assert sup_summary["validation_metrics"]["study_level"]["confusion_matrix"]

    # 2. Resume to epoch 2
    resumed_summary = trainer.run(
        mode="supervised",
        mura_dir=str(mura_root),
        epochs=2,
        batch_size=2,
        resume_path=sup_summary["last_checkpoint_path"],
    )
    assert resumed_summary["epochs_completed"] == 2

    # 3. SSL mode + nt_xent_loss
    ssl_summary = trainer.run(
        mode="ssl",
        mura_dir=str(mura_root),
        epochs=1,
        batch_size=2,
        export_backbone_path=str(out_dir / "mura_ssl_backbone.pth"),
    )
    assert ssl_summary["mode"] == "ssl"
    assert Path(ssl_summary["exported_backbone_path"]).is_file()

    z1 = torch.randn(4, 32, requires_grad=True)
    z2 = torch.randn(4, 32, requires_grad=True)
    ssl_loss = nt_xent_loss(z1, z2, temperature=0.2)
    assert torch.isfinite(ssl_loss) and float(ssl_loss.item()) > 0.0

    # 4. Study-level aggregation check
    agg = aggregate_study_predictions(
        image_probs=[0.1, 0.2, 0.8, 0.9],
        study_ids=["S1", "S1", "S2", "S2"],
        study_labels=[0, 0, 1, 1],
        threshold=0.5,
    )
    assert agg["num_studies"] == 2
    assert agg["study_level"]["accuracy"] == 1.0
    assert agg["study_level"]["auroc"] == 1.0

    # 5. Exported backbone transfer into BTXRD BoneTumorClassifier & MetadataFusionClassifier
    btxrd_cls = build_classifier("efficientnet_b0", num_classes=3, pretrained=False)
    transfer_report = btxrd_cls.load_mura_backbone(sup_summary["exported_backbone_path"], strict=False)
    assert btxrd_cls.mura_backbone_loaded is True
    assert transfer_report["loaded_keys_count"] > 0
    assert transfer_report["unexpected_keys"] == []

    fusion_cls = MetadataFusionClassifier("efficientnet_b0", num_classes=3, pretrained=False)
    fusion_report = fusion_cls.load_mura_backbone(ssl_summary["exported_backbone_path"], strict=False)
    assert fusion_report["loaded_keys_count"] > 0

    # Direct export_mura_backbone + evaluate_mura_model smoke check
    mura_model = MURAPretrainModel(backbone_name="densenet121", pretrained=False)
    dense_export = export_mura_backbone(mura_model, out_dir / "dense_mura.pth", mode="supervised")
    btxrd_dense = build_classifier("densenet121", num_classes=3, pretrained=False)
    dense_rep = btxrd_dense.load_mura_backbone(dense_export, strict=False)
    assert dense_rep["loaded_keys_count"] > 100
    assert dense_rep["unexpected_keys"] == []

    with pytest.raises(FileNotFoundError):
        btxrd_cls.load_mura_backbone(tmp_path / "missing_mura_backbone.pth")


def test_nt_xent_loss_math_and_backbone_gradient_update() -> None:
    """Verify SimCLR NT-Xent loss ordering, temperature scaling, and finite backbone gradients."""
    torch.manual_seed(42)

    # 1. Positive similarity reduces loss relative to misaligned/orthogonal negatives
    z1 = torch.eye(4, 8, dtype=torch.float32)
    z2_aligned = z1.clone()
    # Permute rows so positive pair (i, i) is orthogonal (cos=0) while negative pair (i, j) has cos=1
    z2_misaligned = torch.roll(z1, shifts=1, dims=0)

    loss_aligned = nt_xent_loss(z1, z2_aligned, temperature=0.2)
    loss_misaligned = nt_xent_loss(z1, z2_misaligned, temperature=0.2)
    assert torch.isfinite(loss_aligned) and torch.isfinite(loss_misaligned)
    assert float(loss_aligned.item()) < float(loss_misaligned.item())

    # 2. Temperature scaling: sharper temperature lowers loss for correctly aligned pairs
    loss_sharp = nt_xent_loss(z1, z2_aligned, temperature=0.1)
    loss_smooth = nt_xent_loss(z1, z2_aligned, temperature=1.0)
    assert float(loss_sharp.item()) < float(loss_smooth.item())

    # 3. End-to-end SSL forward/backward produces finite non-zero gradients & updates backbone weights
    model = MURAPretrainModel(backbone_name="efficientnet_b0", pretrained=False, projection_dim=64)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)

    x1 = torch.randn(3, 3, 64, 64)
    x2 = x1 + 0.05 * torch.randn_like(x1)

    tracked = [
        (name, p.detach().clone())
        for name, p in model.backbone.named_parameters()
        if p.requires_grad
    ]
    assert len(tracked) > 0

    opt.zero_grad()
    proj1 = model.forward_ssl(x1)
    proj2 = model.forward_ssl(x2)
    assert proj1.shape == (3, 64) and proj2.shape == (3, 64)
    loss = nt_xent_loss(proj1, proj2, temperature=0.2)
    loss.backward()

    grad_norms = [
        float(p.grad.detach().norm().item())
        for p in model.backbone.parameters()
        if p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    assert max(grad_norms) > 0.0

    opt.step()
    max_param_delta = max(
        float((p.detach() - before).abs().max().item())
        for (_, before), (_, p) in zip(tracked, model.backbone.named_parameters())
        if p.requires_grad
    )
    assert max_param_delta > 0.0


@pytest.mark.parametrize("backbone_name", SUPPORTED_MURA_BACKBONES)
def test_mura_ssl_export_and_btxrd_transfer_all_backbones(
    backbone_name: str,
    tmp_path: Path,
) -> None:
    """Verify SSL export (`boneguard_mura_backbone_v1`) and BTXRD transfer across all 5 backbones."""
    torch.manual_seed(7)
    mura_model = MURAPretrainModel(backbone_name=backbone_name, pretrained=False, projection_dim=64)
    mura_model.train()

    x = torch.randn(2, 3, 64, 64)
    z1 = mura_model.forward_ssl(x)
    z2 = mura_model.forward_ssl(torch.flip(x, dims=[-1]))
    loss = nt_xent_loss(z1, z2, temperature=0.2)
    assert torch.isfinite(loss)
    loss.backward()

    export_path = tmp_path / f"{backbone_name}_mura_ssl.pth"
    saved_path = export_mura_backbone(
        mura_model,
        export_path,
        mode="ssl",
        metrics={"train_loss": float(loss.item())},
    )
    payload = torch.load(saved_path, map_location="cpu", weights_only=False)
    assert payload["format"] == "boneguard_mura_backbone_v1"
    assert payload["backbone"] == backbone_name
    assert payload["mode"] == "ssl"
    assert payload["feature_dim"] == mura_model.feature_dim
    assert not any(
        k.startswith(("classifier.", "fc.")) for k in payload["backbone_state_dict"].keys()
    )

    # 1. Import into BoneTumorClassifier
    btxrd_cls = build_classifier(backbone_name=backbone_name, num_classes=3, pretrained=False)
    rep_cls = btxrd_cls.load_mura_backbone(saved_path, strict=False)
    assert btxrd_cls.mura_backbone_loaded is True
    assert rep_cls["loaded_keys_count"] > 0
    assert rep_cls["unexpected_keys"] == []

    btxrd_cls.eval()
    with torch.no_grad():
        feats = btxrd_cls.extract_features(x)
        logits = btxrd_cls(x)
    assert feats.shape == (2, btxrd_cls.feature_dim)
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()

    # 2. Import into MetadataFusionClassifier
    enc = MetadataEncoder()
    fusion_cls = MetadataFusionClassifier(
        backbone_name=backbone_name,
        num_classes=3,
        metadata_dim=enc.output_dim,
        pretrained=False,
    )
    rep_fusion = fusion_cls.load_mura_backbone(saved_path, strict=False)
    assert rep_fusion["loaded_keys_count"] == rep_cls["loaded_keys_count"]
    assert rep_fusion["unexpected_keys"] == []

    fusion_cls.eval()
    meta_t = enc.encode_batch([{"age": 21, "gender": "M", "center": 1}, None])
    with torch.no_grad():
        logits_meta = fusion_cls(x, metadata=meta_t)
        logits_nometa = fusion_cls(x, metadata=None)
    assert logits_meta.shape == (2, 3)
    assert logits_nometa.shape == (2, 3)
    assert torch.isfinite(logits_meta).all() and torch.isfinite(logits_nometa).all()
