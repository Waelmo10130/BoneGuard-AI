"""Grad-CAM explainability for BoneGuard AI radiograph classifiers.

Supports EfficientNet-B0, ResNet50, and ConvNeXt-Tiny (both ``torchvision`` and
``timm`` implementations), plus explicit target layer overrides and model-provided
``get_gradcam_target_layer()`` hooks.

Disclaimer:
    Grad-CAM visualizes model sensitivity to input image regions and is NOT proof
    of a medically correct diagnosis or tumor boundary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

try:
    import cv2
except ImportError:  # pragma: no cover - fallback when opencv-python is unavailable
    cv2 = None  # type: ignore[assignment]

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.data.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResizeTransformMeta,
    denormalize_tensor,
    map_heatmap_to_original,
)

DEFAULT_COLORMAP: Optional[int] = int(cv2.COLORMAP_JET) if cv2 is not None else None

GRADCAM_DISCLAIMER: str = (
    "Grad-CAM visualizes model sensitivity to image regions and is NOT proof of "
    "a medically correct diagnosis or tumor boundary. Clinical decisions must be "
    "made by qualified medical professionals."
)

SUPPORTED_BACKBONE_TARGET_LAYERS: Dict[str, str] = {
    "mobilenet_v3_small": (
        "torchvision: features[-1] (final Conv2dNormActivation block, 576 ch); "
        "timm: conv_head"
    ),
    "efficientnet_b0": (
        "torchvision: features[-1] (final Conv2dNormActivation block, 1280 ch); "
        "timm: bn2 (post-conv_head BatchNormAct2d, 1280 ch) or conv_head"
    ),
    "efficientnet_v2_s": (
        "torchvision: features[-1] (final Conv2dNormActivation block, 1280 ch); "
        "timm: bn2 / conv_head"
    ),
    "resnet50": (
        "torchvision / timm: layer4[-1] (final stage-4 Bottleneck residual block, 2048 ch)"
    ),
    "convnext_tiny": (
        "torchvision: features[-1][-1] (final stage-3 CNBlock, 768 ch); "
        "timm: stages[-1].blocks[-1] (final stage-3 ConvNeXt block, 768 ch)"
    ),
    "densenet121": (
        "torchvision / timm: features.denseblock4 (final dense block before norm5/inplace ReLU, 1024 ch)"
    ),
}


@dataclass
class GradCAMResult:
    """Structured Grad-CAM output including images, paths, and safety metadata."""

    cam_map: np.ndarray
    original_image: np.ndarray
    heatmap_image: np.ndarray
    overlay_image: np.ndarray
    target_class_idx: int
    target_class_name: Optional[str]
    predicted_class_idx: int
    predicted_class_name: Optional[str]
    confidence: float
    target_layer_name: str
    alpha: float
    original_path: Optional[str] = None
    heatmap_path: Optional[str] = None
    overlay_path: Optional[str] = None
    disclaimer: str = GRADCAM_DISCLAIMER
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_arrays: bool = False) -> Dict[str, Any]:
        """Serialize Grad-CAM result to a JSON-safe dictionary."""
        data = asdict(self)
        if not include_arrays:
            data.pop("cam_map", None)
            data.pop("original_image", None)
            data.pop("heatmap_image", None)
            data.pop("overlay_image", None)
        else:
            data["cam_map"] = self.cam_map.tolist()
            data["original_image"] = self.original_image.tolist()
            data["heatmap_image"] = self.heatmap_image.tolist()
            data["overlay_image"] = self.overlay_image.tolist()
        return data


def _unwrap_backbone(model: nn.Module) -> nn.Module:
    """Unwrap common classifier wrapper attributes to inspect the underlying backbone."""
    for attr in ("backbone", "encoder", "model", "net", "features_extractor"):
        inner = getattr(model, attr, None)
        if isinstance(inner, nn.Module):
            return inner
    return model


def _find_last_conv2d(model: nn.Module) -> Tuple[nn.Module, str]:
    """Fallback resolver returning the final ``nn.Conv2d`` layer in module traversal order."""
    last_name: Optional[str] = None
    last_mod: Optional[nn.Module] = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_name = name
            last_mod = module
    if last_mod is None or last_name is None:
        raise ValueError(
            "Unable to auto-resolve a Grad-CAM target layer: no nn.Conv2d found in model."
        )
    return last_mod, f"{last_name} (fallback last nn.Conv2d)"


def resolve_gradcam_target_layer(
    model: nn.Module,
    architecture: Optional[str] = None,
    target_layer: Optional[Union[nn.Module, str]] = None,
) -> Tuple[nn.Module, str]:
    """Resolve and document the target convolutional layer for Grad-CAM.

    Resolution order:
    1. Explicit ``target_layer`` override (``nn.Module`` instance or dotted submodule path).
    2. Model's own ``get_gradcam_target_layer()`` hook if defined.
    3. Architecture-aware resolution for EfficientNet-B0, ResNet50, ConvNeXt-Tiny.
    4. Fallback to the final ``nn.Conv2d`` module in the network.
    """
    if isinstance(target_layer, nn.Module):
        return target_layer, f"override:{target_layer.__class__.__name__}"

    if isinstance(target_layer, str):
        module = model.get_submodule(target_layer)
        return module, target_layer

    hook_fn = getattr(model, "get_gradcam_target_layer", None)
    if callable(hook_fn):
        resolved = hook_fn()
        if isinstance(resolved, tuple) and len(resolved) == 2 and isinstance(resolved[0], nn.Module):
            return resolved[0], str(resolved[1])
        if isinstance(resolved, nn.Module):
            return resolved, f"model.get_gradcam_target_layer():{resolved.__class__.__name__}"

    net = _unwrap_backbone(model)
    arch_hint = (
        architecture
        or getattr(model, "backbone_name", None)
        or getattr(model, "architecture", None)
        or type(net).__name__
    ).lower()

    # ResNet50 (torchvision and timm)
    if hasattr(net, "layer4") and isinstance(net.layer4, nn.Sequential) and len(net.layer4) > 0:
        return net.layer4[-1], "layer4[-1] (final stage-4 Bottleneck block)"

    # ConvNeXt-Tiny (timm)
    if "convnext" in arch_hint and hasattr(net, "stages"):
        stages = net.stages
        if len(stages) > 0 and hasattr(stages[-1], "blocks") and len(stages[-1].blocks) > 0:
            return stages[-1].blocks[-1], "stages[-1].blocks[-1] (timm ConvNeXt final block)"

    # DenseNet121 (torchvision and timm; target denseblock4 before norm5 + inplace relu)
    if hasattr(net, "features") and hasattr(net.features, "denseblock4"):
        return net.features.denseblock4, "features.denseblock4 (DenseNet final dense block)"

    # ConvNeXt-Tiny (torchvision)
    if "convnext" in arch_hint and hasattr(net, "features") and isinstance(net.features, nn.Sequential):
        last_stage = net.features[-1]
        if isinstance(last_stage, nn.Sequential) and len(last_stage) > 0:
            return last_stage[-1], "features[-1][-1] (torchvision ConvNeXt final CNBlock)"

    # EfficientNet-B0 (timm)
    if hasattr(net, "conv_head"):
        if hasattr(net, "bn2") and isinstance(net.bn2, nn.Module):
            return net.bn2, "bn2 (timm EfficientNet post-conv_head BatchNormAct2d)"
        return net.conv_head, "conv_head (timm EfficientNet final 1x1 Conv2d)"

    # EfficientNet-B0 (torchvision)
    if hasattr(net, "features") and isinstance(net.features, nn.Sequential) and len(net.features) > 0:
        last_feat = net.features[-1]
        if isinstance(last_feat, nn.Sequential) and len(last_feat) > 0 and "convnext" in type(net).__name__.lower():
            return last_feat[-1], "features[-1][-1] (torchvision ConvNeXt final CNBlock)"
        return last_feat, "features[-1] (torchvision EfficientNet final Conv2dNormActivation)"

    # Generic ConvNeXt fallback if arch_hint omitted
    if hasattr(net, "stages") and len(net.stages) > 0 and hasattr(net.stages[-1], "blocks"):
        return net.stages[-1].blocks[-1], "stages[-1].blocks[-1] (final stage block)"

    return _find_last_conv2d(model)


def _resize_bilinear(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a 2D float32 or 3D uint8 array with bilinear interpolation."""
    if cv2 is not None:
        return cv2.resize(arr, (int(width), int(height)), interpolation=cv2.INTER_LINEAR)
    if arr.ndim == 2:
        pil = Image.fromarray(arr.astype(np.float32), mode="F")
        resized = pil.resize((int(width), int(height)), resample=Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32)
    pil = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    resized = pil.resize((int(width), int(height)), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def apply_colormap(
    cam: np.ndarray,
    colormap: Optional[int] = DEFAULT_COLORMAP,
) -> np.ndarray:
    """Convert a 2D normalized ``[0, 1]`` Grad-CAM map into an RGB uint8 heatmap."""
    cam_clipped = np.clip(cam.astype(np.float32), 0.0, 1.0)
    if cv2 is not None:
        cmap_id = int(cv2.COLORMAP_JET if colormap is None else colormap)
        cam_u8 = np.round(cam_clipped * 255.0).astype(np.uint8)
        bgr = cv2.applyColorMap(cam_u8, cmap_id)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb)

    import matplotlib

    rgba = matplotlib.colormaps["jet"](cam_clipped)
    rgb = np.round(rgba[:, :, :3] * 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize an image ndarray to contiguous uint8 RGB ``(H, W, 3)``."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected image of shape (H, W) or (H, W, 3), got {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(arr.max()) <= 1.0 else 1.0
        arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def overlay_heatmap(
    original_rgb: np.ndarray,
    heatmap_rgb: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Alpha-blend an RGB heatmap onto an RGB original image."""
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")

    orig = _ensure_rgb_uint8(original_rgb)
    heat = _ensure_rgb_uint8(heatmap_rgb)
    if heat.shape[:2] != orig.shape[:2]:
        heat = _resize_bilinear(heat, orig.shape[1], orig.shape[0])

    blended = (1.0 - float(alpha)) * orig.astype(np.float32) + float(alpha) * heat.astype(np.float32)
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _extract_logits(output: Any) -> torch.Tensor:
    """Normalize common model forward outputs (Tensor, tuple, dict) to a logits tensor."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):
        for key in ("logits", "out", "pred"):
            if key in output and isinstance(output[key], torch.Tensor):
                return output[key]
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model output type for Grad-CAM: {type(output).__name__}")


class GradCAM:
    """Gradient-weighted Class Activation Mapping for PyTorch image classifiers."""

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[Union[nn.Module, str]] = None,
        architecture: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.architecture = architecture
        self.target_layer, self.target_layer_name = resolve_gradcam_target_layer(
            model=model,
            architecture=architecture,
            target_layer=target_layer,
        )
        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        self.device = device
        self.last_predicted_class_idx: Optional[int] = None
        self.last_probabilities: Optional[np.ndarray] = None

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """Compute a normalized ``[0, 1]`` Grad-CAM map at input tensor resolution.

        Returns:
            ``(cam_map, target_class_idx, target_class_probability)``
        """
        if input_tensor.ndim == 3:
            x = input_tensor.unsqueeze(0)
        elif input_tensor.ndim == 4:
            if input_tensor.shape[0] != 1:
                raise ValueError(
                    f"GradCAM.generate expects a single image (batch=1), got shape {tuple(input_tensor.shape)}"
                )
            x = input_tensor
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(input_tensor.shape)}")

        _, _, in_h, in_w = x.shape
        x = x.detach().to(self.device).float().requires_grad_(True)

        captured: Dict[str, torch.Tensor] = {}

        def _forward_hook(_module: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> None:
            act = output[0] if isinstance(output, (tuple, list)) else output
            captured["activations"] = act

        was_training = self.model.training
        handle = self.target_layer.register_forward_hook(_forward_hook)
        try:
            self.model.eval()
            with torch.enable_grad():
                raw_out = self.model(x)
                logits = _extract_logits(raw_out)
                if logits.ndim != 2 or logits.shape[0] != 1:
                    raise ValueError(
                        f"Expected logits of shape (1, num_classes), got {tuple(logits.shape)}"
                    )

                if "activations" not in captured:
                    raise RuntimeError(
                        f"Forward hook on target layer '{self.target_layer_name}' did not fire."
                    )

                probs = torch.softmax(logits, dim=1)
                pred_idx = int(torch.argmax(probs, dim=1).item())
                cls_idx = pred_idx if target_class is None else int(target_class)
                if not (0 <= cls_idx < logits.shape[1]):
                    raise ValueError(
                        f"target_class={cls_idx} out of bounds for {logits.shape[1]} classes"
                    )

                self.last_predicted_class_idx = pred_idx
                self.last_probabilities = probs.detach()[0].cpu().numpy().astype(np.float32)

                score = logits[0, cls_idx]
                grads = torch.autograd.grad(
                    score,
                    captured["activations"],
                    retain_graph=False,
                    allow_unused=False,
                )[0]
                confidence = float(probs[0, cls_idx].item())
        finally:
            handle.remove()
            self.model.train(was_training)

        activations = captured["activations"].detach()[0]
        gradients = grads.detach()[0]

        if activations.ndim != 3 or gradients.ndim != 3:
            raise ValueError(
                f"Expected 3D spatial feature map (C, H, W), got activations={tuple(activations.shape)}"
            )

        weights = gradients.mean(dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * activations, dim=0)
        cam = torch.relu(cam)

        cam_np = cam.cpu().numpy().astype(np.float32)
        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        cam_resized = _resize_bilinear(cam_np, in_w, in_h)
        cam_resized = np.clip(cam_resized.astype(np.float32), 0.0, 1.0)
        return cam_resized, cls_idx, confidence


def _save_rgb_image(image: np.ndarray, path: Union[str, Path]) -> str:
    """Save an RGB uint8 numpy array cleanly to disk and return its string path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_ensure_rgb_uint8(image)).save(out_path)
    return str(out_path)


def generate_gradcam_artifacts(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Optional[np.ndarray] = None,
    transform_meta: Optional[ResizeTransformMeta] = None,
    target_class: Optional[int] = None,
    class_names: Optional[Sequence[str]] = None,
    architecture: Optional[str] = None,
    target_layer: Optional[Union[nn.Module, str]] = None,
    alpha: float = 0.4,
    colormap: Optional[int] = DEFAULT_COLORMAP,
    output_dir: Optional[Union[str, Path]] = None,
    prefix: str = "gradcam",
    original_path: Optional[Union[str, Path]] = None,
    heatmap_path: Optional[Union[str, Path]] = None,
    overlay_path: Optional[Union[str, Path]] = None,
    save_outputs: bool = True,
    device: Optional[torch.device] = None,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> GradCAMResult:
    """Run Grad-CAM, map to original image space, render heatmap/overlay, and optionally save files."""
    gradcam = GradCAM(
        model=model,
        target_layer=target_layer,
        architecture=architecture,
        device=device,
    )
    cam_input_space, target_idx, confidence = gradcam.generate(
        input_tensor=input_tensor,
        target_class=target_class,
    )
    pred_idx = (
        gradcam.last_predicted_class_idx
        if gradcam.last_predicted_class_idx is not None
        else target_idx
    )

    if original_image is not None:
        orig_rgb = _ensure_rgb_uint8(original_image)
    else:
        orig_rgb = denormalize_tensor(input_tensor, mean=mean, std=std)
        if transform_meta is not None:
            cropped = orig_rgb[
                transform_meta.pad_top : transform_meta.pad_top + transform_meta.resized_height,
                transform_meta.pad_left : transform_meta.pad_left + transform_meta.resized_width,
            ]
            orig_rgb = _resize_bilinear(
                cropped,
                transform_meta.original_width,
                transform_meta.original_height,
            )

    if transform_meta is not None:
        cam_orig = map_heatmap_to_original(cam_input_space, transform_meta)
        cam_orig = np.clip(cam_orig.astype(np.float32), 0.0, 1.0)
    elif cam_input_space.shape[:2] != orig_rgb.shape[:2]:
        cam_orig = _resize_bilinear(
            cam_input_space.astype(np.float32),
            orig_rgb.shape[1],
            orig_rgb.shape[0],
        )
        cam_orig = np.clip(cam_orig.astype(np.float32), 0.0, 1.0)
    else:
        cam_orig = cam_input_space

    heatmap_rgb = apply_colormap(cam_orig, colormap=colormap)
    if heatmap_rgb.shape[:2] != orig_rgb.shape[:2]:
        heatmap_rgb = _resize_bilinear(
            heatmap_rgb,
            orig_rgb.shape[1],
            orig_rgb.shape[0],
        )
    overlay_rgb = overlay_heatmap(orig_rgb, heatmap_rgb, alpha=alpha)

    saved_orig: Optional[str] = None
    saved_heat: Optional[str] = None
    saved_over: Optional[str] = None

    if save_outputs:
        base_dir = Path(output_dir) if output_dir is not None else None
        resolved_orig = original_path or (base_dir / f"{prefix}_original.png" if base_dir else None)
        resolved_heat = heatmap_path or (base_dir / f"{prefix}_heatmap.png" if base_dir else None)
        resolved_over = overlay_path or (base_dir / f"{prefix}_overlay.png" if base_dir else None)

        if resolved_orig is not None:
            saved_orig = _save_rgb_image(orig_rgb, resolved_orig)
        if resolved_heat is not None:
            saved_heat = _save_rgb_image(heatmap_rgb, resolved_heat)
        if resolved_over is not None:
            saved_over = _save_rgb_image(overlay_rgb, resolved_over)

    def _resolve_name(idx: int) -> Optional[str]:
        if class_names is not None and 0 <= idx < len(class_names):
            return str(class_names[idx])
        return None

    target_name = _resolve_name(target_idx)
    pred_name = _resolve_name(pred_idx)

    metadata: Dict[str, Any] = {
        "method": "Grad-CAM",
        "architecture": architecture or "auto",
        "target_layer": gradcam.target_layer_name,
        "alpha": float(alpha),
        "target_class_idx": target_idx,
        "target_class_name": target_name,
        "predicted_class_idx": pred_idx,
        "predicted_class_name": pred_name,
        "confidence": float(confidence),
        "output_dimensions": {"height": int(orig_rgb.shape[0]), "width": int(orig_rgb.shape[1])},
        "is_diagnostic_proof": False,
        "disclaimer": GRADCAM_DISCLAIMER,
    }

    return GradCAMResult(
        cam_map=cam_orig,
        original_image=orig_rgb,
        heatmap_image=heatmap_rgb,
        overlay_image=overlay_rgb,
        target_class_idx=target_idx,
        target_class_name=target_name,
        predicted_class_idx=pred_idx,
        predicted_class_name=pred_name,
        confidence=float(confidence),
        target_layer_name=gradcam.target_layer_name,
        alpha=float(alpha),
        original_path=saved_orig,
        heatmap_path=saved_heat,
        overlay_path=saved_over,
        disclaimer=GRADCAM_DISCLAIMER,
        metadata=metadata,
    )
