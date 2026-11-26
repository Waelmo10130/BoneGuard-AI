"""Reusable image preprocessing utilities for BoneGuard AI.

Guarantees identical deterministic image loading, channel normalization, resizing,
and tensor conversion across dataset inspection, training, evaluation, and inference.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import cv2
except ImportError:  # pragma: no cover - PIL fallback when OpenCV is absent
    cv2 = None

SUPPORTED_IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".tif", ".tiff"}

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (384, 384)  # (height, width)


@dataclass(frozen=True)
class ImageMetadata:
    """Validation and structural metadata for a single image file."""

    path: str
    width: int
    height: int
    mode: str
    channels: int
    file_size_bytes: int
    exif_orientation: Optional[int]
    is_valid: bool
    error: Optional[str] = None


@dataclass(frozen=True)
class ResizeTransformMeta:
    """Tracks coordinate mapping between original and resized/padded image spaces."""

    original_width: int
    original_height: int
    target_width: int
    target_height: int
    resized_width: int
    resized_height: int
    scale_x: float
    scale_y: float
    pad_left: int
    pad_top: int
    keep_aspect_ratio: bool


def is_supported_image_path(path: Union[str, Path]) -> bool:
    """Return True if path has a supported image extension."""
    return Path(path).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def _extract_exif_orientation(img: Image.Image) -> Optional[int]:
    """Read EXIF orientation tag if present without mutating the image."""
    try:
        exif = img.getexif()
        if exif:
            val = exif.get(274)  # 274 = Orientation tag
            return int(val) if val is not None else None
    except Exception:
        return None
    return None


def validate_image(path: Union[str, Path], apply_exif: bool = False) -> ImageMetadata:
    """Validate an image file safely without crashing on corrupt or truncated files."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ImageMetadata(
            path=str(p),
            width=0,
            height=0,
            mode="",
            channels=0,
            file_size_bytes=0,
            exif_orientation=None,
            is_valid=False,
            error="File does not exist",
        )

    file_size = p.stat().st_size
    if not is_supported_image_path(p):
        return ImageMetadata(
            path=str(p),
            width=0,
            height=0,
            mode="",
            channels=0,
            file_size_bytes=file_size,
            exif_orientation=None,
            is_valid=False,
            error=f"Unsupported extension: {p.suffix}",
        )

    try:
        with Image.open(p) as img:
            img.verify()

        with Image.open(p) as img:
            exif_ori = _extract_exif_orientation(img)
            if apply_exif:
                img = ImageOps.exif_transpose(img)
            img.load()
            width, height = img.size
            mode = img.mode
            channels = len(img.getbands())
            if width <= 0 or height <= 0:
                raise ValueError(f"Non-positive image dimensions: {width}x{height}")
            return ImageMetadata(
                path=str(p),
                width=int(width),
                height=int(height),
                mode=mode,
                channels=channels,
                file_size_bytes=file_size,
                exif_orientation=exif_ori,
                is_valid=True,
                error=None,
            )
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        return ImageMetadata(
            path=str(p),
            width=0,
            height=0,
            mode="",
            channels=0,
            file_size_bytes=file_size,
            exif_orientation=None,
            is_valid=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def _pil_to_rgb_array(img: Image.Image) -> np.ndarray:
    """Convert any PIL Image (grayscale, 16-bit, RGBA, palette, RGB) to uint8 RGB."""
    if img.mode == "RGB":
        return np.asarray(img, dtype=np.uint8)
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float32)
        max_val = float(arr.max()) if arr.size > 0 else 1.0
        min_val = float(arr.min()) if arr.size > 0 else 0.0
        if max_val > min_val:
            arr = (arr - min_val) / (max_val - min_val) * 255.0
        else:
            arr = np.zeros_like(arr)
        gray = np.clip(arr, 0, 255).astype(np.uint8)
        return np.stack([gray, gray, gray], axis=-1)
    if img.mode == "RGBA":
        background = Image.new("RGB", img.size, (0, 0, 0))
        background.paste(img, mask=img.split()[3])
        return np.asarray(background, dtype=np.uint8)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_image_rgb(
    source: Union[str, Path, bytes, Image.Image, np.ndarray],
    apply_exif: bool = False,
) -> Tuple[np.ndarray, Tuple[int, int], str]:
    """Load an image source into an RGB uint8 numpy array (H, W, 3).

    Returns (rgb_array, (orig_width, orig_height), original_mode).
    Note: apply_exif defaults to False so coordinates match LabelMe annotations
    recorded in raw stored pixel coordinates; set apply_exif=True only when
    explicitly desired for raw camera uploads without coordinate annotations.
    """
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            rgb = np.stack([arr, arr, arr], axis=-1)
            mode = "L"
        elif arr.ndim == 3 and arr.shape[2] == 1:
            rgb = np.repeat(arr, 3, axis=2)
            mode = "L"
        elif arr.ndim == 3 and arr.shape[2] == 3:
            rgb = arr
            mode = "RGB"
        elif arr.ndim == 3 and arr.shape[2] == 4:
            rgb = arr[:, :, :3]
            mode = "RGBA"
        else:
            raise ValueError(f"Unsupported ndarray image shape: {arr.shape}")
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        h, w = rgb.shape[:2]
        return np.ascontiguousarray(rgb), (w, h), mode

    if isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source) if apply_exif else source
        mode = img.mode
        w, h = img.size
        return _pil_to_rgb_array(img), (w, h), mode

    if isinstance(source, (bytes, bytearray)):
        with Image.open(io.BytesIO(source)) as img:
            if apply_exif:
                img = ImageOps.exif_transpose(img)
            img.load()
            mode = img.mode
            w, h = img.size
            return _pil_to_rgb_array(img), (w, h), mode

    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")
    with Image.open(p) as img:
        if apply_exif:
            img = ImageOps.exif_transpose(img)
        img.load()
        mode = img.mode
        w, h = img.size
        return _pil_to_rgb_array(img), (w, h), mode


def _resize_array(image: np.ndarray, width: int, height: int, downsample: bool) -> np.ndarray:
    """Resize a 2D or 3D image array using OpenCV when available, else PIL."""
    if cv2 is not None:
        interp = cv2.INTER_AREA if downsample else cv2.INTER_LINEAR
        return cv2.resize(image, (width, height), interpolation=interp)
    resample = Image.Resampling.BOX if downsample else Image.Resampling.BILINEAR
    if image.dtype == np.float32 or image.dtype == np.float64:
        pil_img = Image.fromarray(image.astype(np.float32), mode="F")
        return np.asarray(pil_img.resize((width, height), resample=resample), dtype=np.float32)
    pil_img = Image.fromarray(image)
    return np.asarray(pil_img.resize((width, height), resample=resample), dtype=image.dtype)


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    keep_aspect_ratio: bool = False,
    pad_value: int = 0,
) -> Tuple[np.ndarray, ResizeTransformMeta]:
    """Deterministically resize an RGB image and record exact coordinate mapping.

    Args:
        image: RGB uint8 image array (H, W, 3).
        target_size: (target_height, target_width).
        keep_aspect_ratio: If True, letterbox-pad to preserve aspect ratio.
        pad_value: Padding pixel value when keep_aspect_ratio=True.
    """
    orig_h, orig_w = image.shape[:2]
    target_h, target_w = int(target_size[0]), int(target_size[1])

    if keep_aspect_ratio:
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = _resize_array(
            image, new_w, new_h, downsample=(new_w < orig_w or new_h < orig_h)
        )

        canvas = np.full((target_h, target_w, 3), pad_value, dtype=resized.dtype)
        pad_left = (target_w - new_w) // 2
        pad_top = (target_h - new_h) // 2
        canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
        meta = ResizeTransformMeta(
            original_width=orig_w,
            original_height=orig_h,
            target_width=target_w,
            target_height=target_h,
            resized_width=new_w,
            resized_height=new_h,
            scale_x=new_w / orig_w,
            scale_y=new_h / orig_h,
            pad_left=pad_left,
            pad_top=pad_top,
            keep_aspect_ratio=True,
        )
        return canvas, meta

    resized = _resize_array(
        image, target_w, target_h, downsample=(target_w < orig_w or target_h < orig_h)
    )
    meta = ResizeTransformMeta(
        original_width=orig_w,
        original_height=orig_h,
        target_width=target_w,
        target_height=target_h,
        resized_width=target_w,
        resized_height=target_h,
        scale_x=target_w / orig_w,
        scale_y=target_h / orig_h,
        pad_left=0,
        pad_top=0,
        keep_aspect_ratio=False,
    )
    return resized, meta


def normalize_to_tensor(
    image: np.ndarray,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    """Convert uint8 RGB image (H, W, 3) to normalized float32 CHW tensor."""
    arr = image.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw))


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Invert normalization on a CHW tensor back to uint8 RGB HWC array for visualization."""
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.transpose(arr, (1, 2, 0))
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr * std_arr) + mean_arr
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def preprocess_image(
    source: Union[str, Path, bytes, Image.Image, np.ndarray],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    keep_aspect_ratio: bool = False,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    apply_exif: bool = False,
) -> Tuple[torch.Tensor, ResizeTransformMeta]:
    """Unified deterministic preprocessing for evaluation and inference."""
    rgb, _, _ = load_image_rgb(source, apply_exif=apply_exif)
    resized, meta = resize_image(rgb, target_size=image_size, keep_aspect_ratio=keep_aspect_ratio)
    tensor = normalize_to_tensor(resized, mean=mean, std=std)
    return tensor, meta


def build_eval_transform(
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    keep_aspect_ratio: bool = False,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> Callable[[np.ndarray], torch.Tensor]:
    """Return a deterministic callable transforming an RGB HWC array into a model tensor."""

    def _transform(image: np.ndarray) -> torch.Tensor:
        resized, _ = resize_image(image, target_size=image_size, keep_aspect_ratio=keep_aspect_ratio)
        return normalize_to_tensor(resized, mean=mean, std=std)

    return _transform


def build_train_transform(
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    keep_aspect_ratio: bool = False,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    horizontal_flip_prob: float = 0.5,
    rotation_limit: int = 10,
    brightness_contrast_prob: float = 0.3,
) -> Callable[[np.ndarray], torch.Tensor]:
    """Return conservative radiograph-safe augmentation + identical resize/normalize pipeline.

    Avoids destructive transforms (hue/saturation shifts, heavy random crops that
    cut off peripheral bone lesions, or vertical flips on standing/frontal radiographs).
    """
    try:
        import albumentations as A
    except ImportError:
        A = None

    if A is not None:
        aug = A.Compose(
            [
                A.HorizontalFlip(p=horizontal_flip_prob),
                A.Affine(
                    scale=(0.95, 1.05),
                    translate_percent=(-0.03, 0.03),
                    rotate=(-rotation_limit, rotation_limit),
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.1,
                    contrast_limit=0.1,
                    p=brightness_contrast_prob,
                ),
            ]
        )

        def _transform_albu(image: np.ndarray) -> torch.Tensor:
            resized, _ = resize_image(
                image, target_size=image_size, keep_aspect_ratio=keep_aspect_ratio
            )
            augmented = aug(image=resized)["image"]
            return normalize_to_tensor(augmented, mean=mean, std=std)

        return _transform_albu

    rng = np.random.default_rng()

    def _transform_fallback(image: np.ndarray) -> torch.Tensor:
        resized, _ = resize_image(
            image, target_size=image_size, keep_aspect_ratio=keep_aspect_ratio
        )
        if rng.random() < horizontal_flip_prob:
            resized = np.ascontiguousarray(resized[:, ::-1, :])
        return normalize_to_tensor(resized, mean=mean, std=std)

    return _transform_fallback


def map_bbox_to_original(
    bbox: Sequence[float],
    meta: ResizeTransformMeta,
) -> Tuple[float, float, float, float]:
    """Map [x1, y1, x2, y2] from resized/padded space back to original image pixel space."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    ox1 = np.clip((x1 - meta.pad_left) / meta.scale_x, 0.0, float(meta.original_width))
    oy1 = np.clip((y1 - meta.pad_top) / meta.scale_y, 0.0, float(meta.original_height))
    ox2 = np.clip((x2 - meta.pad_left) / meta.scale_x, 0.0, float(meta.original_width))
    oy2 = np.clip((y2 - meta.pad_top) / meta.scale_y, 0.0, float(meta.original_height))
    return float(ox1), float(oy1), float(ox2), float(oy2)


def map_heatmap_to_original(
    heatmap: np.ndarray,
    meta: ResizeTransformMeta,
) -> np.ndarray:
    """Map a 2D saliency/Grad-CAM map from resized/padded space back to original (H, W)."""
    cropped = heatmap[
        meta.pad_top : meta.pad_top + meta.resized_height,
        meta.pad_left : meta.pad_left + meta.resized_width,
    ]
    return _resize_array(
        cropped.astype(np.float32),
        meta.original_width,
        meta.original_height,
        downsample=False,
    )
