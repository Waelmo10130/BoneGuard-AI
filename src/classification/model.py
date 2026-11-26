"""Transfer-learning bone tumor classification models, MURA transfer, and Grad-CAM helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.error import HTTPError, URLError

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

logger = logging.getLogger("boneguard.classification.model")

SUPPORTED_BACKBONES: Tuple[str, ...] = (
    "mobilenet_v3_small",
    "efficientnet_b0",
    "efficientnet_v2_s",
    "resnet50",
    "convnext_tiny",
    "densenet121",
)

PRETRAINED_WEIGHT_SOURCES: Dict[str, Dict[str, str]] = {
    "mobilenet_v3_small": {
        "torchvision_weights": "MobileNet_V3_Small_Weights.DEFAULT (IMAGENET1K_V1)",
        "timm_model": "mobilenetv3_small_100",
        "optional_domain_pretrain": "Optional musculoskeletal X-ray backbone via load_mura_backbone()",
    },
    "efficientnet_b0": {
        "torchvision_weights": "EfficientNet_B0_Weights.DEFAULT (IMAGENET1K_V1)",
        "timm_model": "efficientnet_b0",
        "optional_domain_pretrain": "Stanford MURA-v1.1 musculoskeletal X-ray backbone via load_mura_backbone()",
    },
    "efficientnet_v2_s": {
        "torchvision_weights": "EfficientNet_V2_S_Weights.DEFAULT (IMAGENET1K_V1)",
        "timm_model": "tf_efficientnetv2_s.in21k_ft_in1k / efficientnet_v2_s",
        "optional_domain_pretrain": "Stanford MURA-v1.1 musculoskeletal X-ray backbone via load_mura_backbone()",
    },
    "resnet50": {
        "torchvision_weights": "ResNet50_Weights.DEFAULT (IMAGENET1K_V2)",
        "timm_model": "resnet50",
        "optional_domain_pretrain": "Stanford MURA-v1.1 musculoskeletal X-ray backbone via load_mura_backbone()",
    },
    "convnext_tiny": {
        "torchvision_weights": "ConvNeXt_Tiny_Weights.DEFAULT (IMAGENET1K_V1)",
        "timm_model": "convnext_tiny",
        "optional_domain_pretrain": "Stanford MURA-v1.1 musculoskeletal X-ray backbone via load_mura_backbone()",
    },
    "densenet121": {
        "torchvision_weights": "DenseNet121_Weights.DEFAULT (IMAGENET1K_V1)",
        "timm_model": "densenet121",
        "optional_domain_pretrain": "Stanford MURA-v1.1 musculoskeletal X-ray backbone via load_mura_backbone()",
    },
}

GRADCAM_TARGET_LAYER_DOCS: Dict[str, Dict[str, str]] = {
    "mobilenet_v3_small": {
        "torchvision_path": "backbone.features[-1]",
        "timm_path": "backbone.conv_head",
        "description": (
            "Final MobileNetV3-Small Conv2dNormActivation projection stage (576 channels) "
            "immediately preceding adaptive average pooling; preserves 2D spatial features for Grad-CAM."
        ),
    },
    "efficientnet_b0": {
        "torchvision_path": "backbone.features[-1]",
        "timm_path": "backbone.conv_head",
        "description": (
            "Final MBConv/Conv2dNormActivation projection stage (1280 channels) "
            "immediately preceding global average pooling; preserves 2D spatial "
            "feature activations for Grad-CAM localization."
        ),
    },
    "efficientnet_v2_s": {
        "torchvision_path": "backbone.features[-1]",
        "timm_path": "backbone.conv_head",
        "description": (
            "Final Fused-MBConv/Conv2dNormActivation projection stage (1280 channels) "
            "immediately preceding adaptive average pooling."
        ),
    },
    "resnet50": {
        "torchvision_path": "backbone.layer4[-1]",
        "timm_path": "backbone.layer4[-1]",
        "description": (
            "Final Bottleneck residual block of stage 4 (2048 channels) "
            "immediately preceding adaptive average pooling and the linear head."
        ),
    },
    "convnext_tiny": {
        "torchvision_path": "backbone.features[-1][-1]",
        "timm_path": "backbone.stages[-1].blocks[-1]",
        "description": (
            "Final ConvNeXt CNBlock in the deepest feature stage (768 channels) "
            "immediately preceding global pooling and LayerNorm2d classification head."
        ),
    },
    "densenet121": {
        "torchvision_path": "backbone.features.denseblock4",
        "timm_path": "backbone.features.denseblock4",
        "description": (
            "Final DenseBlock4 spatial feature stage (1024 channels) prior to norm5 "
            "and DenseNet.forward's in-place F.relu; avoids autograd inplace conflicts."
        ),
    },
}


def _normalize_backbone_name(backbone_name: str) -> str:
    name = backbone_name.strip().lower().replace("-", "_")
    if name not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone {backbone_name!r}. Supported architectures: {SUPPORTED_BACKBONES}"
        )
    return name


def _create_torchvision_backbone(
    backbone_name: str,
    num_classes: int,
    pretrained: bool,
    dropout: float,
    head_hidden_dim: int = 0,
) -> Tuple[nn.Module, bool, int]:
    """Instantiate a torchvision backbone with configurable head & offline fallback."""
    weights_map = {
        "mobilenet_v3_small": tv_models.MobileNet_V3_Small_Weights.DEFAULT,
        "efficientnet_b0": tv_models.EfficientNet_B0_Weights.DEFAULT,
        "efficientnet_v2_s": tv_models.EfficientNet_V2_S_Weights.DEFAULT,
        "resnet50": tv_models.ResNet50_Weights.DEFAULT,
        "convnext_tiny": tv_models.ConvNeXt_Tiny_Weights.DEFAULT,
        "densenet121": tv_models.DenseNet121_Weights.DEFAULT,
    }
    builders = {
        "mobilenet_v3_small": tv_models.mobilenet_v3_small,
        "efficientnet_b0": tv_models.efficientnet_b0,
        "efficientnet_v2_s": tv_models.efficientnet_v2_s,
        "resnet50": tv_models.resnet50,
        "convnext_tiny": tv_models.convnext_tiny,
        "densenet121": tv_models.densenet121,
    }

    builder = builders[backbone_name]
    pretrained_loaded = False

    if pretrained:
        try:
            model = builder(weights=weights_map[backbone_name])
            pretrained_loaded = True
        except (URLError, HTTPError, ConnectionError, TimeoutError, OSError, RuntimeError) as exc:
            logger.warning(
                "Pretrained torchvision weights unavailable for '%s' (%s: %s). "
                "Falling back gracefully to random initialization (pretrained=False).",
                backbone_name,
                type(exc).__name__,
                exc,
            )
            model = builder(weights=None)
    else:
        model = builder(weights=None)

    drop_p = float(max(0.0, min(0.9, dropout)))

    def _build_linear_or_mlp_head(in_dim: int, inplace_drop: bool = False) -> nn.Sequential:
        if int(head_hidden_dim) > 0:
            hdim = int(head_hidden_dim)
            return nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(p=drop_p),
                nn.Linear(in_dim, hdim),
                nn.GELU(),
                nn.Dropout(p=drop_p),
                nn.Linear(hdim, num_classes),
            )
        return nn.Sequential(
            nn.Dropout(p=drop_p, inplace=inplace_drop),
            nn.Linear(in_dim, num_classes),
        )

    if backbone_name == "mobilenet_v3_small":
        in_features = int(model.classifier[0].in_features)
        model.classifier = _build_linear_or_mlp_head(in_features, inplace_drop=False)
    elif backbone_name in ("efficientnet_b0", "efficientnet_v2_s"):
        in_features = int(model.classifier[1].in_features)
        model.classifier = _build_linear_or_mlp_head(in_features, inplace_drop=(int(head_hidden_dim) <= 0))
    elif backbone_name == "resnet50":
        in_features = int(model.fc.in_features)
        model.fc = _build_linear_or_mlp_head(in_features, inplace_drop=False)
    elif backbone_name == "convnext_tiny":
        # Preserve ConvNeXt LayerNorm2d (index 0) and Flatten (index 1)
        in_features = int(model.classifier[2].in_features)
        head_tail = _build_linear_or_mlp_head(in_features, inplace_drop=False)
        model.classifier = nn.Sequential(
            model.classifier[0],
            model.classifier[1],
            *list(head_tail.children()),
        )
    elif backbone_name == "densenet121":
        in_features = int(model.classifier.in_features)
        model.classifier = _build_linear_or_mlp_head(in_features, inplace_drop=False)
    else:  # pragma: no cover - guarded by _normalize_backbone_name
        raise ValueError(f"Unhandled backbone: {backbone_name}")

    return model, pretrained_loaded, in_features


def _create_timm_backbone(
    backbone_name: str,
    num_classes: int,
    pretrained: bool,
    dropout: float,
) -> Tuple[nn.Module, bool, int]:
    """Instantiate a timm backbone with offline fallback when pretrained weights fail."""
    import timm

    drop_p = float(max(0.0, min(0.9, dropout)))
    pretrained_loaded = False

    if pretrained:
        try:
            model = timm.create_model(
                backbone_name,
                pretrained=True,
                num_classes=num_classes,
                drop_rate=drop_p,
            )
            pretrained_loaded = True
        except Exception as exc:
            logger.warning(
                "Pretrained timm weights unavailable for '%s' (%s: %s). "
                "Falling back gracefully to random initialization (pretrained=False).",
                backbone_name,
                type(exc).__name__,
                exc,
            )
            model = timm.create_model(
                backbone_name,
                pretrained=False,
                num_classes=num_classes,
                drop_rate=drop_p,
            )
    else:
        model = timm.create_model(
            backbone_name,
            pretrained=False,
            num_classes=num_classes,
            drop_rate=drop_p,
        )

    classifier = model.get_classifier() if hasattr(model, "get_classifier") else None
    in_features = int(getattr(classifier, "in_features", 0) or getattr(model, "num_features", 0))
    return model, pretrained_loaded, in_features


class BoneTumorClassifier(nn.Module):
    """Transfer-learning radiograph classifier with MURA transfer and Grad-CAM hooks.

    Supported backbones:
    - ``mobilenet_v3_small``: target layer ``backbone.features[-1]`` (torchvision)
    - ``efficientnet_b0``: target layer ``backbone.features[-1]`` (torchvision)
    - ``efficientnet_v2_s``: target layer ``backbone.features[-1]`` (torchvision)
    - ``resnet50``: target layer ``backbone.layer4[-1]`` (torchvision/timm)
    - ``convnext_tiny``: target layer ``backbone.features[-1][-1]`` (torchvision)
    - ``densenet121``: target layer ``backbone.features.denseblock4`` (torchvision/timm)
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.3,
        backend: str = "torchvision",
        head_hidden_dim: int = 0,
    ) -> None:
        super().__init__()
        self.backbone_name = _normalize_backbone_name(backbone_name)
        self.num_classes = int(num_classes)
        self.requested_pretrained = bool(pretrained)
        self.dropout = float(dropout)
        self.head_hidden_dim = int(head_hidden_dim)
        self.backend = backend.strip().lower()

        if self.backend == "timm":
            try:
                backbone, pretrained_loaded, in_features = _create_timm_backbone(
                    self.backbone_name,
                    num_classes=self.num_classes,
                    pretrained=self.requested_pretrained,
                    dropout=self.dropout,
                )
            except ImportError:
                logger.warning("timm is not installed; falling back to torchvision backend.")
                self.backend = "torchvision"
                backbone, pretrained_loaded, in_features = _create_torchvision_backbone(
                    self.backbone_name,
                    num_classes=self.num_classes,
                    pretrained=self.requested_pretrained,
                    dropout=self.dropout,
                    head_hidden_dim=self.head_hidden_dim,
                )
        elif self.backend in ("torchvision", "auto"):
            self.backend = "torchvision"
            backbone, pretrained_loaded, in_features = _create_torchvision_backbone(
                self.backbone_name,
                num_classes=self.num_classes,
                pretrained=self.requested_pretrained,
                dropout=self.dropout,
                head_hidden_dim=self.head_hidden_dim,
            )
        else:
            raise ValueError(f"Unsupported backend {backend!r}. Use 'torchvision' or 'timm'.")

        self.backbone = backbone
        self.pretrained_loaded = pretrained_loaded
        self.feature_dim = in_features
        self.target_layer_doc = GRADCAM_TARGET_LAYER_DOCS[self.backbone_name]
        self.weight_source_doc = PRETRAINED_WEIGHT_SOURCES[self.backbone_name]
        self.mura_backbone_loaded: bool = False
        self.mura_backbone_path: Optional[str] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits of shape ``(B, num_classes)``."""
        return self.backbone(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract pooled penultimate image embedding of shape ``(B, feature_dim)``."""
        if self.backend == "torchvision":
            if self.backbone_name in ("mobilenet_v3_small", "efficientnet_b0", "efficientnet_v2_s"):
                feats = self.backbone.features(x)
                pooled = self.backbone.avgpool(feats)
                return torch.flatten(pooled, 1)
            if self.backbone_name == "resnet50":
                out = self.backbone.conv1(x)
                out = self.backbone.bn1(out)
                out = self.backbone.relu(out)
                out = self.backbone.maxpool(out)
                out = self.backbone.layer1(out)
                out = self.backbone.layer2(out)
                out = self.backbone.layer3(out)
                out = self.backbone.layer4(out)
                out = self.backbone.avgpool(out)
                return torch.flatten(out, 1)
            if self.backbone_name == "convnext_tiny":
                feats = self.backbone.features(x)
                pooled = self.backbone.avgpool(feats)
                normed = self.backbone.classifier[0](pooled)
                return self.backbone.classifier[1](normed)
            if self.backbone_name == "densenet121":
                feats = self.backbone.features(x)
                out = F.relu(feats, inplace=False)
                out = F.adaptive_avg_pool2d(out, (1, 1))
                return torch.flatten(out, 1)

        if hasattr(self.backbone, "forward_features"):
            feats = self.backbone.forward_features(x)
            if hasattr(self.backbone, "forward_head"):
                return self.backbone.forward_head(feats, pre_logits=True)
            if feats.ndim == 4:
                return torch.flatten(F.adaptive_avg_pool2d(feats, (1, 1)), 1)
            return feats
        raise RuntimeError(f"extract_features unsupported for {self.backbone_name} ({self.backend})")

    def load_mura_backbone(self, path: Union[str, Path], strict: bool = False) -> Dict[str, Any]:
        """Load pretrained backbone weights exported by ``src.mura.pretrain``."""
        report = load_mura_backbone(self, path=path, strict=strict)
        self.mura_backbone_loaded = len(report["loaded_keys"]) > 0
        self.mura_backbone_path = str(path)
        return report

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the recommended spatial convolutional/block module for Grad-CAM."""
        return resolve_gradcam_target_layer(self.backbone, self.backbone_name, backend=self.backend)

    def get_head_modules(self) -> Tuple[nn.Module, ...]:
        """Return classification head module(s) for selective freezing."""
        if self.backend == "torchvision":
            if self.backbone_name in (
                "mobilenet_v3_small",
                "efficientnet_b0",
                "efficientnet_v2_s",
                "convnext_tiny",
                "densenet121",
            ):
                return (self.backbone.classifier,)
            if self.backbone_name == "resnet50":
                return (self.backbone.fc,)
        if hasattr(self.backbone, "get_classifier"):
            head = self.backbone.get_classifier()
            if isinstance(head, nn.Module):
                return (head,)
        return ()

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze backbone feature extractor while keeping head trainable."""
        for param in self.backbone.parameters():
            param.requires_grad = trainable
        for head in self.get_head_modules():
            for param in head.parameters():
                param.requires_grad = True

    def set_partial_finetune(self, unfreeze_last_n_blocks: int = 2) -> int:
        """Freeze all backbone parameters except the final ``unfreeze_last_n_blocks`` stage(s) + head."""
        self.set_backbone_trainable(False)
        n_blocks = max(0, int(unfreeze_last_n_blocks))
        if n_blocks > 0:
            if hasattr(self.backbone, "features") and isinstance(self.backbone.features, nn.Sequential):
                blocks = list(self.backbone.features.children())
                for block in blocks[-n_blocks:]:
                    for param in block.parameters():
                        param.requires_grad = True
            elif hasattr(self.backbone, "layer4"):
                for param in self.backbone.layer4.parameters():
                    param.requires_grad = True
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def load_mura_backbone(
    model: nn.Module,
    path: Union[str, Path],
    strict: bool = False,
) -> Dict[str, Any]:
    """Load MURA-pretrained backbone weights into ``model`` while safely ignoring head keys."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"MURA backbone checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        raw_sd = (
            payload.get("backbone_state_dict")
            or payload.get("model_state_dict")
            or payload.get("state_dict")
            or payload
        )
        mura_meta = {
            k: v
            for k, v in payload.items()
            if k not in ("backbone_state_dict", "model_state_dict", "state_dict")
        }
    else:
        raw_sd = payload
        mura_meta = {}

    target_module = model.backbone if isinstance(model, BoneTumorClassifier) else model
    target_sd = target_module.state_dict()

    filtered: Dict[str, torch.Tensor] = {}
    skipped_head_keys: List[str] = []
    unexpected_keys: List[str] = []

    head_prefixes = ("classifier.", "fc.", "head.", "heads.")
    for k, v in raw_sd.items():
        clean_k = k
        for prefix in ("backbone.", "encoder.", "module."):
            if clean_k.startswith(prefix):
                clean_k = clean_k[len(prefix) :]
        if clean_k.startswith(head_prefixes):
            skipped_head_keys.append(k)
            continue
        if clean_k in target_sd and target_sd[clean_k].shape == v.shape:
            filtered[clean_k] = v
        else:
            unexpected_keys.append(k)

    incompat = target_module.load_state_dict(filtered, strict=strict)
    loaded_keys = list(filtered.keys())
    if not loaded_keys:
        raise RuntimeError(
            f"No compatible backbone parameters matched when loading MURA weights from '{ckpt_path}'."
        )

    logger.info(
        "Loaded MURA backbone from '%s': loaded=%d, skipped_head=%d, missing=%d, unexpected=%d",
        ckpt_path,
        len(loaded_keys),
        len(skipped_head_keys),
        len(incompat.missing_keys),
        len(unexpected_keys),
    )
    return {
        "path": str(ckpt_path),
        "loaded_keys_count": len(loaded_keys),
        "loaded_keys": loaded_keys,
        "missing_keys": list(incompat.missing_keys),
        "unexpected_keys": unexpected_keys,
        "skipped_head_keys": skipped_head_keys,
        "mura_metadata": mura_meta,
    }


def resolve_gradcam_target_layer(
    model: nn.Module,
    backbone_name: Optional[str] = None,
    backend: Optional[str] = None,
) -> nn.Module:
    """Resolve the target Grad-CAM layer for a raw or wrapped BoneTumorClassifier."""
    if isinstance(model, BoneTumorClassifier):
        return resolve_gradcam_target_layer(
            model.backbone,
            backbone_name=backbone_name or model.backbone_name,
            backend=backend or model.backend,
        )

    name = _normalize_backbone_name(backbone_name) if backbone_name else None

    # DenseNet-121 (check before generic `features` so we pick denseblock4 instead of norm5)
    if name == "densenet121" or (hasattr(model, "features") and hasattr(model.features, "denseblock4")):
        if hasattr(model, "features") and hasattr(model.features, "denseblock4"):
            return model.features.denseblock4

    # MobileNetV3-Small / EfficientNet-B0 / EfficientNet-V2-S
    if name in ("mobilenet_v3_small", "efficientnet_b0", "efficientnet_v2_s") or (
        name is None and hasattr(model, "features") and hasattr(model, "classifier") and not hasattr(model, "stages")
    ):
        if backend == "timm" and hasattr(model, "conv_head"):
            return model.conv_head
        if hasattr(model, "features") and isinstance(model.features, nn.Sequential):
            last_block = model.features[-1]
            # ConvNeXt features[-1] is a Sequential of CNBlocks, whereas EfficientNet features[-1] is Conv2dNormActivation
            if name == "convnext_tiny" or (
                isinstance(last_block, nn.Sequential)
                and not hasattr(last_block, "out_channels")
                and len(last_block) > 0
                and last_block[-1].__class__.__name__ == "CNBlock"
            ):
                return last_block[-1]
            return last_block
        if hasattr(model, "conv_head"):
            return model.conv_head

    # ResNet50
    if name == "resnet50" or (name is None and hasattr(model, "layer4")):
        if hasattr(model, "layer4") and isinstance(model.layer4, nn.Sequential):
            return model.layer4[-1]

    # ConvNeXt-Tiny
    if name == "convnext_tiny":
        if backend == "timm" and hasattr(model, "stages"):
            return model.stages[-1].blocks[-1]
        if hasattr(model, "features") and isinstance(model.features, nn.Sequential):
            last_stage = model.features[-1]
            if isinstance(last_stage, nn.Sequential) and len(last_stage) > 0:
                return last_stage[-1]
            return last_stage
        if hasattr(model, "stages"):
            return model.stages[-1].blocks[-1]

    # Fallback: last Conv2d layer in module tree
    last_conv: Optional[nn.Module] = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is not None:
        return last_conv
    raise RuntimeError(f"Could not resolve Grad-CAM target layer for model {type(model).__name__}")


def get_gradcam_target_layer(
    model: nn.Module,
    backbone_name: Optional[str] = None,
) -> nn.Module:
    """Public helper returning the documented Grad-CAM target layer for ``model``."""
    return resolve_gradcam_target_layer(model, backbone_name=backbone_name)


def build_classifier(
    backbone_name: str = "efficientnet_b0",
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = 0.3,
    backend: str = "torchvision",
    head_hidden_dim: int = 0,
) -> BoneTumorClassifier:
    """Factory function to construct a configured ``BoneTumorClassifier``."""
    return BoneTumorClassifier(
        backbone_name=backbone_name,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
        backend=backend,
        head_hidden_dim=head_hidden_dim,
    )


def load_classifier_from_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Optional[Union[torch.device, str]] = None,
    strict: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a saved ``BoneTumorClassifier`` or ``MetadataFusionClassifier`` checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {ckpt_path}")

    map_loc = device if device is not None else "cpu"
    payload = torch.load(ckpt_path, map_location=map_loc, weights_only=False)

    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        meta = payload.get("config", {})
    elif isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
        meta = payload.get("config", {})
    else:
        state_dict = payload
        meta = {}

    backbone_name = str(meta.get("backbone", "efficientnet_b0"))
    num_classes = int(meta.get("num_classes", 3))
    dropout = float(meta.get("dropout", 0.3))
    backend = str(meta.get("backend", "torchvision"))
    head_hidden_dim = int(meta.get("head_hidden_dim", 0))
    use_fusion = bool(meta.get("use_metadata_fusion", False))

    if use_fusion:
        from src.classification.fusion import MetadataFusionClassifier

        metadata_dim = int(meta.get("metadata_dim", 0))
        enc_cfg = meta.get("metadata_encoder") or {}
        metadata_mode = str(enc_cfg.get("mode", meta.get("metadata_mode", "legacy_33d")))
        metadata_hidden_dim = int(meta.get("metadata_hidden_dim", 64))
        model: nn.Module = MetadataFusionClassifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            metadata_dim=metadata_dim,
            pretrained=False,
            dropout=dropout,
            backend=backend,
            metadata_hidden_dim=metadata_hidden_dim,
            metadata_mode=metadata_mode,
        )
    else:
        # Never require internet weight downloads when loading trained checkpoint weights
        model = build_classifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=False,
            dropout=dropout,
            backend=backend,
            head_hidden_dim=head_hidden_dim,
        )

    model.load_state_dict(state_dict, strict=strict)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, payload if isinstance(payload, dict) else {"config": meta}
