"""U-Net segmentation model builder with smp.Unet and pure-PyTorch fallback."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.logging import get_logger

logger = get_logger("boneguard.segmentation.model")


class _DoubleConv(nn.Module):
    """Two 3x3 Conv2d -> BatchNorm2d -> ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DownBlock(nn.Module):
    """Downsample via MaxPool2d followed by _DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            _DoubleConv(in_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class _UpBlock(nn.Module):
    """Upsample via bilinear interpolation, align spatial dimensions, concatenate skip, and refine."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = _DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class PurePyTorchUNet(nn.Module):
    """Clean pure-PyTorch U-Net fallback requiring no external model zoo packages."""

    def __init__(
        self,
        in_channels: int = 3,
        classes: int = 1,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.classes = int(classes)
        self.base_channels = int(base_channels)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.inc = _DoubleConv(self.in_channels, c1)
        self.down1 = _DownBlock(c1, c2)
        self.down2 = _DownBlock(c2, c3)
        self.down3 = _DownBlock(c3, c4)
        self.down4 = _DownBlock(c4, c5)

        self.up1 = _UpBlock(c5, c4, c4)
        self.up2 = _UpBlock(c4, c3, c3)
        self.up3 = _UpBlock(c3, c2, c2)
        self.up4 = _UpBlock(c2, c1, c1)
        self.outc = nn.Conv2d(c1, self.classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


def build_segmentation_model(
    encoder_name: str = "resnet18",
    encoder_weights: Optional[str] = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
    force_fallback: bool = False,
    base_channels: int = 32,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Build a U-Net segmentation model using `smp.Unet` with pure-PyTorch fallback.

    Returns:
        (model, model_meta) where `model` outputs raw logits of shape (B, classes, H, W).
    """
    normalized_encoder = (encoder_name or "resnet18").strip()
    weights_arg: Optional[str] = encoder_weights
    if isinstance(weights_arg, str) and weights_arg.strip().lower() in ("", "none", "null"):
        weights_arg = None

    if not force_fallback and normalized_encoder.lower() != "pure_pytorch_unet":
        try:
            import segmentation_models_pytorch as smp  # type: ignore[import-not-found]

            try:
                model = smp.Unet(
                    encoder_name=normalized_encoder,
                    encoder_weights=weights_arg,
                    in_channels=int(in_channels),
                    classes=int(classes),
                    activation=None,
                )
                meta = {
                    "architecture": "unet",
                    "backend": "segmentation_models_pytorch",
                    "encoder_name": normalized_encoder,
                    "encoder_weights": weights_arg,
                    "in_channels": int(in_channels),
                    "classes": int(classes),
                }
                return model, meta
            except Exception as exc:
                if weights_arg is not None:
                    logger.warning(
                        "Failed to load pretrained smp.Unet weights (%s, weights=%s): %s. "
                        "Retrying with encoder_weights=None.",
                        normalized_encoder,
                        weights_arg,
                        exc,
                    )
                    try:
                        model = smp.Unet(
                            encoder_name=normalized_encoder,
                            encoder_weights=None,
                            in_channels=int(in_channels),
                            classes=int(classes),
                            activation=None,
                        )
                        meta = {
                            "architecture": "unet",
                            "backend": "segmentation_models_pytorch",
                            "encoder_name": normalized_encoder,
                            "encoder_weights": None,
                            "in_channels": int(in_channels),
                            "classes": int(classes),
                        }
                        return model, meta
                    except Exception as inner_exc:
                        logger.warning(
                            "smp.Unet initialization failed (%s); falling back to PurePyTorchUNet.",
                            inner_exc,
                        )
                else:
                    logger.warning(
                        "smp.Unet initialization failed (%s); falling back to PurePyTorchUNet.",
                        exc,
                    )
        except ImportError:
            logger.info(
                "segmentation_models_pytorch not installed; using PurePyTorchUNet fallback."
            )

    model = PurePyTorchUNet(
        in_channels=int(in_channels),
        classes=int(classes),
        base_channels=int(base_channels),
    )
    meta = {
        "architecture": "unet",
        "backend": "pure_pytorch_unet",
        "encoder_name": "pure_pytorch_unet",
        "encoder_weights": None,
        "in_channels": int(in_channels),
        "classes": int(classes),
        "base_channels": int(base_channels),
    }
    return model, meta
