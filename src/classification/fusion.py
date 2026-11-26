"""Clinical metadata encoder and multimodal image+metadata fusion classifier for BTXRD."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.classification.model import BoneTumorClassifier
from src.data.annotations import (
    ANATOMICAL_REGION_COLUMNS,
    ANATOMICAL_SITE_COLUMNS,
    VIEW_COLUMNS,
)


class MetadataEncoder:
    """Deterministic clinical metadata encoder with train-only fitting and missing-value fallback.

    Supports two explicit modes:
    - ``clinical_11d`` (recommended, leak-free & hospital-free, 11 dims):
      ``age_norm`` (1) + ``age_missing`` (1) + ``gender`` (3: F, M, unknown) +
      ``anatomical_region`` (3: upper limb, lower limb, pelvis) +
      ``view_type`` (3: frontal, lateral, oblique).
      Excludes ``center`` (hospital identifier shortcut) and ``anatomical_site``
      (which in BTXRD is populated only for tumor radiographs and 0 for all Normal cases).
    - ``legacy_33d`` (backward-compatible 33-dim layout):
      includes ``center`` and ``anatomical_site`` + ``unspecified`` categories.
    """

    GENDERS: Tuple[str, ...] = ("F", "M", "unknown")
    CENTERS: Tuple[str, ...] = ("1", "2", "3", "unknown")
    VIEWS_11D: Tuple[str, ...] = tuple(VIEW_COLUMNS)
    REGIONS_11D: Tuple[str, ...] = tuple(ANATOMICAL_REGION_COLUMNS)
    VIEWS: Tuple[str, ...] = tuple(VIEW_COLUMNS) + ("unspecified",)
    REGIONS: Tuple[str, ...] = tuple(ANATOMICAL_REGION_COLUMNS) + ("unspecified",)
    SITES: Tuple[str, ...] = tuple(ANATOMICAL_SITE_COLUMNS) + ("unspecified",)

    def __init__(
        self,
        age_mean: float = 30.0,
        age_std: float = 20.0,
        mode: str = "legacy_33d",
    ) -> None:
        resolved_mode = str(mode).strip().lower()
        if resolved_mode not in ("legacy_33d", "clinical_11d"):
            raise ValueError(
                f"Unsupported MetadataEncoder mode {mode!r}. Use 'clinical_11d' or 'legacy_33d'."
            )
        self.mode = resolved_mode
        self.age_mean = float(age_mean)
        self.age_std = max(1e-6, float(age_std))

    @classmethod
    def fit_from_dataframe(
        cls,
        train_df: pd.DataFrame,
        mode: str = "clinical_11d",
    ) -> "MetadataEncoder":
        """Fit numeric standardization statistics strictly on the training split."""
        if "age" in train_df.columns:
            ages = pd.to_numeric(train_df["age"], errors="coerce")
            valid = ages[(ages >= 0.0) & (ages <= 120.0)].dropna()
            if len(valid) > 0:
                mean_val = float(valid.mean())
                std_val = float(valid.std(ddof=0)) if len(valid) > 1 else 20.0
                return cls(age_mean=mean_val, age_std=max(1e-3, std_val), mode=mode)
        return cls(age_mean=30.0, age_std=20.0, mode=mode)

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "MetadataEncoder":
        if not cfg:
            return cls()
        return cls(
            age_mean=float(cfg.get("age_mean", 30.0)),
            age_std=float(cfg.get("age_std", 20.0)),
            mode=str(cfg.get("mode", "legacy_33d")),
        )

    @property
    def output_dim(self) -> int:
        if self.mode == "clinical_11d":
            # age_norm(1) + age_missing(1) + gender(3) + regions(3) + views(3) = 11
            return 2 + len(self.GENDERS) + len(self.REGIONS_11D) + len(self.VIEWS_11D)
        return (
            2
            + len(self.GENDERS)
            + len(self.CENTERS)
            + len(self.VIEWS)
            + len(self.REGIONS)
            + len(self.SITES)
        )

    @property
    def feature_names(self) -> List[str]:
        if self.mode == "clinical_11d":
            return [
                "age_norm",
                "age_missing",
                *[f"gender_{g}" for g in self.GENDERS],
                *[f"region_{r}" for r in self.REGIONS_11D],
                *[f"view_{v}" for v in self.VIEWS_11D],
            ]
        return [
            "age_norm",
            "age_missing",
            *[f"gender_{g}" for g in self.GENDERS],
            *[f"center_{c}" for c in self.CENTERS],
            *[f"view_{v}" for v in self.VIEWS],
            *[f"region_{r}" for r in self.REGIONS],
            *[f"site_{s}" for s in self.SITES],
        ]

    @staticmethod
    def _split_tokens(value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, float) and math.isnan(value):
            return []
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return []
        return [tok.strip().lower() for tok in text.split(";") if tok.strip()]

    def encode_row(self, meta: Optional[Mapping[str, Any]] = None) -> np.ndarray:
        """Encode a single sample's clinical metadata dict/Series into float32 vector."""
        if self.mode == "clinical_11d":
            return self._encode_row_11d(meta)
        return self._encode_row_33d(meta)

    def _encode_row_11d(self, meta: Optional[Mapping[str, Any]] = None) -> np.ndarray:
        vec = np.zeros(self.output_dim, dtype=np.float32)
        if not meta:
            vec[1] = 1.0  # age_missing
            vec[2 + self.GENDERS.index("unknown")] = 1.0
            return vec

        idx = 0
        raw_age = meta.get("age")
        age_valid = False
        age_val = 0.0
        if raw_age is not None:
            try:
                f_age = float(raw_age)
                if math.isfinite(f_age) and 0.0 <= f_age <= 120.0:
                    age_valid = True
                    age_val = float(np.clip((f_age - self.age_mean) / self.age_std, -4.0, 4.0))
            except (TypeError, ValueError):
                age_valid = False
        vec[idx] = age_val if age_valid else 0.0
        vec[idx + 1] = 0.0 if age_valid else 1.0
        idx += 2

        raw_gender = str(meta.get("gender") or "").strip().upper()
        g_idx = self.GENDERS.index(raw_gender) if raw_gender in self.GENDERS else self.GENDERS.index("unknown")
        vec[idx + g_idx] = 1.0
        idx += len(self.GENDERS)

        region_tokens = self._split_tokens(meta.get("anatomical_region"))
        for tok in region_tokens:
            if tok in self.REGIONS_11D:
                vec[idx + self.REGIONS_11D.index(tok)] = 1.0
        idx += len(self.REGIONS_11D)

        view_tokens = self._split_tokens(meta.get("view_type", meta.get("view")))
        for tok in view_tokens:
            if tok in self.VIEWS_11D:
                vec[idx + self.VIEWS_11D.index(tok)] = 1.0

        return vec

    def _encode_row_33d(self, meta: Optional[Mapping[str, Any]] = None) -> np.ndarray:
        vec = np.zeros(self.output_dim, dtype=np.float32)
        if not meta:
            offset = 1
            vec[offset] = 1.0  # age_missing
            offset += 1 + self.GENDERS.index("unknown")
            vec[offset] = 1.0
            offset = 2 + len(self.GENDERS) + self.CENTERS.index("unknown")
            vec[offset] = 1.0
            offset = 2 + len(self.GENDERS) + len(self.CENTERS) + self.VIEWS.index("unspecified")
            vec[offset] = 1.0
            offset = (
                2 + len(self.GENDERS) + len(self.CENTERS) + len(self.VIEWS)
                + self.REGIONS.index("unspecified")
            )
            vec[offset] = 1.0
            offset = (
                2 + len(self.GENDERS) + len(self.CENTERS) + len(self.VIEWS) + len(self.REGIONS)
                + self.SITES.index("unspecified")
            )
            vec[offset] = 1.0
            return vec

        idx = 0
        raw_age = meta.get("age")
        age_valid = False
        age_val = 0.0
        if raw_age is not None:
            try:
                f_age = float(raw_age)
                if math.isfinite(f_age) and 0.0 <= f_age <= 120.0:
                    age_valid = True
                    age_val = float(np.clip((f_age - self.age_mean) / self.age_std, -4.0, 4.0))
            except (TypeError, ValueError):
                age_valid = False
        vec[idx] = age_val if age_valid else 0.0
        vec[idx + 1] = 0.0 if age_valid else 1.0
        idx += 2

        raw_gender = str(meta.get("gender") or "").strip().upper()
        g_idx = self.GENDERS.index(raw_gender) if raw_gender in self.GENDERS else self.GENDERS.index("unknown")
        vec[idx + g_idx] = 1.0
        idx += len(self.GENDERS)

        raw_center = meta.get("center")
        c_str = ""
        if raw_center is not None and not (isinstance(raw_center, float) and math.isnan(raw_center)):
            try:
                c_str = str(int(float(raw_center)))
            except (TypeError, ValueError):
                c_str = str(raw_center).strip()
        c_idx = self.CENTERS.index(c_str) if c_str in self.CENTERS else self.CENTERS.index("unknown")
        vec[idx + c_idx] = 1.0
        idx += len(self.CENTERS)

        view_tokens = self._split_tokens(meta.get("view_type", meta.get("view")))
        matched_view = False
        for tok in view_tokens:
            if tok in self.VIEWS:
                vec[idx + self.VIEWS.index(tok)] = 1.0
                matched_view = True
        if not matched_view:
            vec[idx + self.VIEWS.index("unspecified")] = 1.0
        idx += len(self.VIEWS)

        region_tokens = self._split_tokens(meta.get("anatomical_region"))
        matched_region = False
        for tok in region_tokens:
            if tok in self.REGIONS:
                vec[idx + self.REGIONS.index(tok)] = 1.0
                matched_region = True
        if not matched_region:
            vec[idx + self.REGIONS.index("unspecified")] = 1.0
        idx += len(self.REGIONS)

        site_tokens = self._split_tokens(meta.get("anatomical_site"))
        matched_site = False
        for tok in site_tokens:
            if tok in self.SITES:
                vec[idx + self.SITES.index(tok)] = 1.0
                matched_site = True
        if not matched_site:
            vec[idx + self.SITES.index("unspecified")] = 1.0

        return vec

    def encode_batch(self, metas: Sequence[Optional[Mapping[str, Any]]]) -> torch.Tensor:
        """Encode a sequence of metadata dicts into a ``(B, output_dim)`` float32 tensor."""
        rows = [self.encode_row(m) for m in metas]
        return torch.from_numpy(np.stack(rows, axis=0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "age_mean": self.age_mean,
            "age_std": self.age_std,
            "output_dim": self.output_dim,
            "feature_names": self.feature_names,
        }


class MetadataFusionClassifier(nn.Module):
    """Late-fusion radiograph + clinical metadata classifier wrapping ``BoneTumorClassifier``."""

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        num_classes: int = 3,
        metadata_dim: int = 0,
        pretrained: bool = True,
        dropout: float = 0.3,
        backend: str = "torchvision",
        metadata_hidden_dim: int = 64,
        metadata_mode: str = "legacy_33d",
    ) -> None:
        super().__init__()
        self.encoder = BoneTumorClassifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            backend=backend,
        )
        self.backbone_name = self.encoder.backbone_name
        self.backend = self.encoder.backend
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)
        self.pretrained_loaded = self.encoder.pretrained_loaded
        self.target_layer_doc = self.encoder.target_layer_doc
        self.weight_source_doc = self.encoder.weight_source_doc
        self.metadata_mode = metadata_mode
        self.metadata_hidden_dim = int(metadata_hidden_dim)

        self._default_encoder = MetadataEncoder(mode=metadata_mode)
        self.metadata_dim = int(metadata_dim) if metadata_dim > 0 else self._default_encoder.output_dim
        self.metadata_mlp = nn.Sequential(
            nn.Linear(self.metadata_dim, self.metadata_hidden_dim),
            nn.LayerNorm(self.metadata_hidden_dim),
            nn.GELU(),
            nn.Dropout(p=min(0.5, self.dropout)),
        )
        fused_dim = self.encoder.feature_dim + self.metadata_hidden_dim
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(p=self.dropout),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(p=self.dropout),
            nn.Linear(256, self.num_classes),
        )

    @property
    def backbone(self) -> nn.Module:
        return self.encoder.backbone

    def forward_from_features(
        self,
        img_feats: torch.Tensor,
        metadata: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Classify directly from cached image embeddings + metadata tensor."""
        if metadata is None:
            fallback = self._default_encoder.encode_row(None)
            meta_t = (
                torch.from_numpy(fallback)
                .unsqueeze(0)
                .expand(img_feats.shape[0], -1)
                .to(device=img_feats.device, dtype=img_feats.dtype)
            )
        else:
            meta_t = metadata.to(device=img_feats.device, dtype=img_feats.dtype)
        meta_feats = self.metadata_mlp(meta_t)
        fused = torch.cat([img_feats, meta_feats], dim=1)
        return self.fusion_head(fused)

    def forward(
        self,
        x: torch.Tensor,
        metadata: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        img_feats = self.encoder.extract_features(x)
        return self.forward_from_features(img_feats, metadata=metadata)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.encoder.get_gradcam_target_layer()

    def get_head_modules(self) -> Tuple[nn.Module, ...]:
        return (self.metadata_mlp, self.fusion_head, *self.encoder.get_head_modules())

    def set_backbone_trainable(self, trainable: bool) -> None:
        self.encoder.set_backbone_trainable(trainable)
        for mod in (self.metadata_mlp, self.fusion_head):
            for p in mod.parameters():
                p.requires_grad = True

    def set_partial_finetune(self, unfreeze_last_n_blocks: int = 2) -> int:
        self.encoder.set_partial_finetune(unfreeze_last_n_blocks=unfreeze_last_n_blocks)
        for mod in (self.metadata_mlp, self.fusion_head):
            for p in mod.parameters():
                p.requires_grad = True
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def load_mura_backbone(self, path: str, strict: bool = False) -> Dict[str, Any]:
        return self.encoder.load_mura_backbone(path=path, strict=strict)
