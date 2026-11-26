"""Stanford MURA auxiliary pretraining (supervised Normal/Abnormal or SSL contrastive)
and clean backbone weight export for downstream BTXRD transfer learning.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from torchvision import models as tv_models

from src.data.preprocessing import build_eval_transform, build_train_transform
from src.mura.dataset import (
    MURA_COMPETITION_URL,
    MURA_REGISTRATION_URL,
    MURADataMissingError,
    MURADataset,
    load_mura_manifest,
)
from src.mura.evaluate import evaluate_mura_model
from src.utils.device import (
    amp_autocast,
    clear_device_cache,
    create_grad_scaler,
    get_device,
    is_amp_supported,
    pin_memory_enabled,
)
from src.utils.reproducibility import seed_worker, set_seed

logger = logging.getLogger("boneguard.mura.pretrain")

SUPPORTED_MURA_BACKBONES: Tuple[str, ...] = (
    "efficientnet_b0",
    "resnet50",
    "convnext_tiny",
    "efficientnet_v2_s",
    "densenet121",
)


def _build_tv_backbone(
    backbone_name: str,
    pretrained: bool = True,
) -> Tuple[nn.Module, int, str]:
    """Build a torchvision backbone, strip its classifier head to Identity, return (model, dim, head_attr)."""
    name = backbone_name.strip().lower().replace("-", "_")
    if name not in SUPPORTED_MURA_BACKBONES:
        raise ValueError(
            f"Unsupported backbone {backbone_name!r}. Supported: {SUPPORTED_MURA_BACKBONES}"
        )

    weights_map = {
        "efficientnet_b0": tv_models.EfficientNet_B0_Weights.DEFAULT,
        "resnet50": tv_models.ResNet50_Weights.DEFAULT,
        "convnext_tiny": tv_models.ConvNeXt_Tiny_Weights.DEFAULT,
        "efficientnet_v2_s": tv_models.EfficientNet_V2_S_Weights.DEFAULT,
        "densenet121": tv_models.DenseNet121_Weights.DEFAULT,
    }
    builders = {
        "efficientnet_b0": tv_models.efficientnet_b0,
        "resnet50": tv_models.resnet50,
        "convnext_tiny": tv_models.convnext_tiny,
        "efficientnet_v2_s": tv_models.efficientnet_v2_s,
        "densenet121": tv_models.densenet121,
    }

    builder = builders[name]
    if pretrained:
        try:
            model = builder(weights=weights_map[name])
        except Exception as exc:
            logger.warning(
                "Pretrained weights unavailable for %s (%s); using random init.",
                name,
                exc,
            )
            model = builder(weights=None)
    else:
        model = builder(weights=None)

    if name in ("efficientnet_b0", "efficientnet_v2_s"):
        in_features = int(model.classifier[1].in_features)
        model.classifier = nn.Identity()
        head_attr = "classifier"
    elif name == "resnet50":
        in_features = int(model.fc.in_features)
        model.fc = nn.Identity()
        head_attr = "fc"
    elif name == "convnext_tiny":
        in_features = int(model.classifier[2].in_features)
        # Preserve LayerNorm2d + Flatten, replace Linear head with Identity
        model.classifier = nn.Sequential(model.classifier[0], model.classifier[1])
        head_attr = "classifier"
    elif name == "densenet121":
        in_features = int(model.classifier.in_features)
        model.classifier = nn.Identity()
        head_attr = "classifier"
    else:  # pragma: no cover
        raise ValueError(f"Unhandled backbone: {name}")

    return model, in_features, head_attr


class MURAPretrainModel(nn.Module):
    """Auxiliary MURA encoder with binary Normal/Abnormal head and SSL projection head."""

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = True,
        dropout: float = 0.3,
        projection_dim: int = 128,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name.strip().lower().replace("-", "_")
        self.backbone, self.feature_dim, self.head_attr = _build_tv_backbone(
            self.backbone_name, pretrained=pretrained
        )
        self.head = nn.Sequential(
            nn.Dropout(p=float(max(0.0, min(0.9, dropout)))),
            nn.Linear(self.feature_dim, 1),
        )
        self.projector = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.feature_dim, int(projection_dim)),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return pooled backbone representation of shape ``(B, feature_dim)``."""
        feats = self.backbone(x)
        if feats.ndim > 2:
            feats = torch.flatten(feats, 1)
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw binary logit of shape ``(B, 1)`` for Normal(0)/Abnormal(1)."""
        return self.head(self.extract_features(x))

    def forward_ssl(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized contrastive projection of shape ``(B, projection_dim)``."""
        z = self.projector(self.extract_features(x))
        return F.normalize(z, dim=-1)


def nt_xent_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Normalized temperature-scaled cross-entropy (SimCLR InfoNCE) loss."""
    batch_size = z1.size(0)
    if batch_size < 2:
        return torch.tensor(0.0, device=z1.device, requires_grad=True)

    z = torch.cat([F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)], dim=0)  # (2B, D)
    sim = torch.matmul(z, z.T) / float(temperature)
    mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, -1e4)

    targets = torch.cat(
        [
            torch.arange(batch_size, 2 * batch_size, device=z.device),
            torch.arange(0, batch_size, device=z.device),
        ],
        dim=0,
    )
    return F.cross_entropy(sim, targets)


def export_mura_backbone(
    model: MURAPretrainModel,
    output_path: Union[str, Path],
    mode: str = "supervised",
    metrics: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export head-free backbone state_dict loadable by BTXRD BoneTumorClassifier."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Strip classifier/fc head keys so strict=False transfer loads only feature layers
    backbone_sd = {
        k: v.detach().cpu()
        for k, v in model.backbone.state_dict().items()
        if not (k.startswith("classifier.") or k.startswith("fc."))
    }

    payload = {
        "format": "boneguard_mura_backbone_v1",
        "backbone": model.backbone_name,
        "feature_dim": model.feature_dim,
        "mode": mode,
        "source_dataset": "Stanford_MURA_v1.1",
        "label_space": "Normal(0)/Abnormal(1) auxiliary only (isolated from BTXRD Benign/Malignant)",
        "registration_url": MURA_REGISTRATION_URL,
        "competition_url": MURA_COMPETITION_URL,
        "backbone_state_dict": backbone_sd,
        "metrics": metrics or {},
    }
    torch.save(payload, out)
    return out


class MURAPretrainTrainer:
    """Trainer for Stanford MURA supervised or self-supervised auxiliary pretraining."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.data_cfg = config.get("data", {})
        self.model_cfg = config.get("model", {})
        self.train_cfg = config.get("training", {})
        self.out_cfg = config.get("outputs", {})

        self.seed = int(self.train_cfg.get("seed", 42))
        set_seed(self.seed)
        self.device = get_device("auto")
        self.amp_enabled = bool(self.train_cfg.get("amp", True)) and is_amp_supported(
            self.device
        )

    def run(
        self,
        mode: Optional[str] = None,
        mura_dir: Optional[str] = None,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        max_steps: Optional[int] = None,
        export_backbone_path: Optional[str] = None,
        resume_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        mode = (mode or str(self.train_cfg.get("mode", "supervised"))).strip().lower()
        if mode not in ("supervised", "ssl"):
            raise ValueError(f"Unsupported MURA training mode: {mode!r}")

        mura_root = mura_dir or str(self.data_cfg.get("mura_dir", "data/raw/mura/MURA-v1.1"))
        epochs = int(epochs if epochs is not None else self.train_cfg.get("epochs", 10))
        batch_size = int(
            batch_size if batch_size is not None else self.train_cfg.get("batch_size", 16)
        )
        image_size: Tuple[int, int] = tuple(self.data_cfg.get("image_size", [384, 384]))  # type: ignore[assignment]
        keep_ar = bool(self.data_cfg.get("keep_aspect_ratio", False))
        num_workers = int(self.data_cfg.get("num_workers", 0))

        train_df = load_mura_manifest(mura_root, split="train", verify_files=True)
        valid_df = load_mura_manifest(mura_root, split="valid", verify_files=True)
        if len(train_df) == 0:
            raise MURADataMissingError(
                f"MURA manifest loaded 0 existing training images from {mura_root}"
            )

        train_ds = MURADataset(
            train_df,
            mode=mode,
            transform=build_train_transform(image_size, keep_aspect_ratio=keep_ar),
            ssl_transform=build_train_transform(image_size, keep_aspect_ratio=keep_ar),
            image_size=image_size,
            keep_aspect_ratio=keep_ar,
        )
        valid_ds = MURADataset(
            valid_df,
            mode="supervised",
            transform=build_eval_transform(image_size, keep_aspect_ratio=keep_ar),
            image_size=image_size,
            keep_aspect_ratio=keep_ar,
            return_metadata=True,
        )

        g = torch.Generator()
        g.manual_seed(self.seed)
        pin = pin_memory_enabled(self.device)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin,
            worker_init_fn=seed_worker,
            generator=g,
            drop_last=(mode == "ssl" and len(train_ds) >= batch_size),
        )
        valid_loader = DataLoader(
            valid_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        )

        model = MURAPretrainModel(
            backbone_name=str(self.model_cfg.get("backbone", "efficientnet_b0")),
            pretrained=bool(self.model_cfg.get("pretrained", True)),
            dropout=float(self.model_cfg.get("dropout", 0.3)),
            projection_dim=int(self.model_cfg.get("projection_dim", 128)),
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(self.train_cfg.get("lr", 3e-4)),
            weight_decay=float(self.train_cfg.get("weight_decay", 1e-4)),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs)
        )
        scaler = create_grad_scaler(self.device, enabled=self.amp_enabled)

        start_epoch = 1
        best_score = -float("inf") if mode == "supervised" else float("inf")
        history: List[Dict[str, Any]] = []

        if resume_path:
            ckpt = torch.load(resume_path, map_location=self.device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if scaler is not None and ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_score = float(ckpt.get("best_score", best_score))
            history = list(ckpt.get("history", []))

        # Class-weighted BCE for supervised Normal/Abnormal imbalance
        pos_count = max(1, int((train_df["label"] == 1).sum()))
        neg_count = max(1, int((train_df["label"] == 0).sum()))
        pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32, device=self.device)
        bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        temperature = float(self.train_cfg.get("temperature", 0.2))
        grad_accum = max(1, int(self.train_cfg.get("grad_accum_steps", 1)))

        ckpt_path = Path(self.out_cfg.get("checkpoint_path", "models/mura_pretrained.pth"))
        last_path = Path(
            self.out_cfg.get("last_checkpoint_path", "models/last_mura_pretrained.pth")
        )
        export_path = Path(
            export_backbone_path
            or self.out_cfg.get("exported_backbone_path", "models/mura_backbone.pth")
        )
        history_path = Path(
            self.out_cfg.get("history_path", "outputs/logs/mura_training_history.csv")
        )
        metrics_path = Path(
            self.out_cfg.get("metrics_path", "outputs/reports/mura_eval_report.json")
        )
        for p in (ckpt_path, last_path, export_path, history_path, metrics_path):
            p.parent.mkdir(parents=True, exist_ok=True)

        best_metrics: Dict[str, Any] = {}
        global_step = 0

        for epoch in range(start_epoch, epochs + 1):
            model.train()
            epoch_loss = 0.0
            n_batches = 0
            optimizer.zero_grad(set_to_none=True)

            for step_idx, batch in enumerate(train_loader, start=1):
                if mode == "ssl":
                    (v1, v2), _ = batch
                    v1 = v1.to(self.device, non_blocking=True)
                    v2 = v2.to(self.device, non_blocking=True)
                    with amp_autocast(self.device, enabled=self.amp_enabled):
                        z1 = model.forward_ssl(v1)
                        z2 = model.forward_ssl(v2)
                        loss = nt_xent_loss(z1, z2, temperature=temperature) / grad_accum
                else:
                    imgs, labels = batch
                    imgs = imgs.to(self.device, non_blocking=True)
                    targets = labels.float().unsqueeze(1).to(self.device, non_blocking=True)
                    with amp_autocast(self.device, enabled=self.amp_enabled):
                        logits = model(imgs)
                        loss = bce_loss_fn(logits, targets) / grad_accum

                if scaler is not None and self.amp_enabled:
                    scaler.scale(loss).backward()
                    if step_idx % grad_accum == 0:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    loss.backward()
                    if step_idx % grad_accum == 0:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                epoch_loss += float(loss.item()) * grad_accum
                n_batches += 1
                global_step += 1
                if max_steps is not None and global_step >= max_steps:
                    break

            scheduler.step()
            avg_loss = epoch_loss / max(1, n_batches)

            val_metrics: Dict[str, Any] = {}
            if mode == "supervised" and len(valid_ds) > 0:
                val_metrics = evaluate_mura_model(model, valid_loader, device=self.device)
                study_auroc = val_metrics["study_level"]["auroc"]
                monitor_val = (
                    float(study_auroc)
                    if study_auroc is not None
                    else float(val_metrics["study_level"]["accuracy"])
                )
                improved = monitor_val > best_score
            else:
                monitor_val = avg_loss
                improved = monitor_val < best_score

            row_hist = {
                "epoch": epoch,
                "mode": mode,
                "train_loss": round(avg_loss, 6),
                "monitor_value": round(monitor_val, 6),
                "study_auroc": (
                    val_metrics.get("study_level", {}).get("auroc")
                    if val_metrics
                    else None
                ),
                "study_kappa": (
                    val_metrics.get("study_level", {}).get("cohen_kappa")
                    if val_metrics
                    else None
                ),
            }
            history.append(row_hist)

            state_payload = {
                "epoch": epoch,
                "mode": mode,
                "backbone": model.backbone_name,
                "dropout": float(self.model_cfg.get("dropout", 0.3)),
                "projection_dim": int(self.model_cfg.get("projection_dim", 128)),
                "image_size": list(image_size),
                "best_score": best_score if not improved else monitor_val,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "history": history,
                "metrics": val_metrics,
            }
            torch.save(state_payload, last_path)

            if improved:
                best_score = monitor_val
                best_metrics = val_metrics or {"train_loss": round(avg_loss, 6)}
                torch.save(state_payload, ckpt_path)
                export_mura_backbone(
                    model, export_path, mode=mode, metrics=best_metrics
                )

            if max_steps is not None and global_step >= max_steps:
                break

        clear_device_cache(self.device)

        if history:
            with open(history_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)

        summary = {
            "mode": mode,
            "backbone": model.backbone_name,
            "train_images": int(len(train_df)),
            "valid_images": int(len(valid_df)),
            "epochs_completed": len(history),
            "best_score": round(float(best_score), 6),
            "checkpoint_path": str(ckpt_path),
            "last_checkpoint_path": str(last_path),
            "exported_backbone_path": str(export_path),
            "validation_metrics": best_metrics,
        }
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stanford MURA-v1.1 auxiliary pretraining for BoneGuard AI."
    )
    parser.add_argument("--config", default="configs/mura_pretrain.yaml")
    parser.add_argument("--mura-dir", default=None)
    parser.add_argument("--mode", choices=["supervised", "ssl"], default=None)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--export-backbone", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if args.backbone:
        config.setdefault("model", {})["backbone"] = args.backbone
    if args.no_pretrained:
        config.setdefault("model", {})["pretrained"] = False

    trainer = MURAPretrainTrainer(config)
    try:
        summary = trainer.run(
            mode=args.mode,
            mura_dir=args.mura_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            export_backbone_path=args.export_backbone,
            resume_path=args.resume,
        )
        print(json.dumps(summary, indent=2))
    except MURADataMissingError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
