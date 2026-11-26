"""Inference wrapper and CLI for BoneGuard AI tumor segmentation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

import numpy as np
import torch
from PIL import Image

from src.data.preprocessing import (
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResizeTransformMeta,
    load_image_rgb,
    normalize_to_tensor,
    resize_image,
    validate_image,
)
from src.segmentation.model import build_segmentation_model
from src.utils.device import get_device
from src.utils.logging import get_logger

logger = get_logger("boneguard.segmentation.predict")


def map_prob_mask_to_original(
    prob_map: np.ndarray,
    meta: ResizeTransformMeta,
) -> np.ndarray:
    """Resize a 2D probability map from model space back to original (H, W) pixel space."""
    cropped = prob_map[
        meta.pad_top : meta.pad_top + meta.resized_height,
        meta.pad_left : meta.pad_left + meta.resized_width,
    ].astype(np.float32)
    if cv2 is not None:
        resized = cv2.resize(
            cropped,
            (meta.original_width, meta.original_height),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        pil_prob = Image.fromarray(cropped, mode="F")
        resized = np.asarray(
            pil_prob.resize((meta.original_width, meta.original_height), resample=Image.BILINEAR),
            dtype=np.float32,
        )
    return np.clip(resized, 0.0, 1.0)


def extract_mask_contours(binary_mask: np.ndarray) -> List[Dict[str, Any]]:
    """Extract JSON-serializable contour summaries (bbox, area, vertex count) from a binary mask."""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    summaries: List[Dict[str, Any]] = []
    if cv2 is not None:
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area <= 0.0 and len(cnt) < 3:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            summaries.append(
                {
                    "bbox_xyxy": [int(x), int(y), int(x + w), int(y + h)],
                    "area_pixels": int(round(area)) if area > 0 else int(len(cnt)),
                    "num_points": int(len(cnt)),
                }
            )
    else:
        from scipy.ndimage import find_objects, label  # type: ignore[import-not-found]

        labeled, num_features = label(mask_u8)
        slices = find_objects(labeled)
        for idx in range(1, num_features + 1):
            slc = slices[idx - 1]
            if slc is None:
                continue
            comp = labeled[slc] == idx
            area = int(comp.sum())
            y1, y2 = int(slc[0].start), int(slc[0].stop)
            x1, x2 = int(slc[1].start), int(slc[1].stop)
            summaries.append(
                {
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "area_pixels": area,
                    "num_points": area,
                }
            )
    summaries.sort(key=lambda c: c["area_pixels"], reverse=True)
    return summaries


def create_mask_overlay(
    rgb: np.ndarray,
    binary_mask: np.ndarray,
    alpha: float = 0.4,
    fill_color: Tuple[int, int, int] = (220, 45, 45),
    contour_color: Tuple[int, int, int] = (255, 220, 40),
) -> np.ndarray:
    """Overlay a binary tumor mask and crisp contour outline onto an RGB uint8 image."""
    overlay = rgb.copy()
    fg = binary_mask > 0
    if np.any(fg):
        color_arr = np.asarray(fill_color, dtype=np.float32)
        overlay[fg] = np.clip(
            (1.0 - alpha) * overlay[fg].astype(np.float32) + alpha * color_arr,
            0,
            255,
        ).astype(np.uint8)
        if cv2 is not None:
            contours, _ = cv2.findContours(fg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, contour_color, thickness=2)
        else:
            from scipy.ndimage import binary_erosion  # type: ignore[import-not-found]

            eroded = binary_erosion(fg, structure=np.ones((3, 3), dtype=bool), border_value=0)
            border = np.logical_and(fg, ~eroded)
            overlay[border] = np.asarray(contour_color, dtype=np.uint8)
    return overlay


class SegmentationPredictor:
    """Reusable U-Net tumor segmentation predictor with graceful unavailable handling."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = "models/best_segmenter.pth",
        config_path: Union[str, Path] = "models/segmentation_config.json",
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path)
        self.device = get_device(device)

        self.available: bool = False
        self.unavailable_reason: Optional[str] = None
        self.model: Optional[torch.nn.Module] = None
        self.model_version: str = "unavailable"
        self.architecture: str = "unet"
        self.backend: str = "unavailable"
        self.encoder_name: str = "unknown"
        self.classes: int = 1
        self.in_channels: int = 3
        self.image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE
        self.keep_aspect_ratio: bool = False
        self.mean: Tuple[float, float, float] = IMAGENET_MEAN
        self.std: Tuple[float, float, float] = IMAGENET_STD
        self.threshold: float = 0.5

        self._load()

    @property
    def is_available(self) -> bool:
        return self.available

    def _load(self) -> None:
        if not self.checkpoint_path.is_file():
            self.available = False
            self.unavailable_reason = (
                f"Segmentation checkpoint not found at '{self.checkpoint_path}'. "
                "Train the segmenter before running inference."
            )
            logger.warning(self.unavailable_reason)
            return

        try:
            cfg: Dict[str, Any] = {}
            if self.config_path.is_file():
                with open(self.config_path, "r", encoding="utf-8") as fh:
                    cfg = json.load(fh)

            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            model_meta = dict(ckpt.get("model_meta") or {})

            self.architecture = str(cfg.get("architecture", model_meta.get("architecture", "unet")))
            self.backend = str(cfg.get("backend", model_meta.get("backend", "segmentation_models_pytorch")))
            self.encoder_name = str(cfg.get("encoder_name", model_meta.get("encoder_name", "resnet18")))
            self.in_channels = int(cfg.get("in_channels", ckpt.get("in_channels", 3)))
            self.classes = int(cfg.get("classes", ckpt.get("classes", 1)))

            img_sz = cfg.get("image_size", ckpt.get("image_size", list(DEFAULT_IMAGE_SIZE)))
            self.image_size = (int(img_sz[0]), int(img_sz[1]))
            self.keep_aspect_ratio = bool(cfg.get("keep_aspect_ratio", ckpt.get("keep_aspect_ratio", False)))
            mean_val = cfg.get("mean", ckpt.get("mean", list(IMAGENET_MEAN)))
            std_val = cfg.get("std", ckpt.get("std", list(IMAGENET_STD)))
            self.mean = (float(mean_val[0]), float(mean_val[1]), float(mean_val[2]))
            self.std = (float(std_val[0]), float(std_val[1]), float(std_val[2]))
            self.threshold = float(cfg.get("threshold", ckpt.get("threshold", 0.5)))
            self.model_version = str(cfg.get("model_version", ckpt.get("model_version", "unet-unknown")))

            model, built_meta = build_segmentation_model(
                encoder_name=self.encoder_name,
                encoder_weights=None,
                in_channels=self.in_channels,
                classes=self.classes,
                force_fallback=(self.backend == "pure_pytorch_unet"),
                base_channels=int(model_meta.get("base_channels", 32)),
            )
            state_dict = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()

            self.model = model
            self.backend = str(built_meta.get("backend", self.backend))
            self.available = True
            self.unavailable_reason = None
            logger.info(
                "Loaded segmentation model %s (%s/%s) from %s",
                self.model_version,
                self.backend,
                self.encoder_name,
                self.checkpoint_path,
            )
        except Exception as exc:
            self.available = False
            self.model = None
            self.model_version = "unavailable"
            self.unavailable_reason = f"Failed to load segmentation checkpoint: {type(exc).__name__}: {exc}"
            logger.error(self.unavailable_reason)

    def get_info(self) -> Dict[str, Any]:
        """Return structured model availability and configuration metadata."""
        return {
            "available": self.available,
            "status": "loaded" if self.available else "unavailable",
            "modality": "xray",
            "model_version": self.model_version,
            "architecture": self.architecture,
            "backend": self.backend,
            "encoder_name": self.encoder_name,
            "classes": self.classes,
            "image_size": list(self.image_size),
            "threshold": self.threshold,
            "device": str(self.device),
            "checkpoint_path": str(self.checkpoint_path),
            "config_path": str(self.config_path),
            "unavailable_reason": self.unavailable_reason,
        }

    def predict(
        self,
        image_source: Union[str, Path, bytes, Image.Image, np.ndarray],
        threshold: Optional[float] = None,
        save_dir: Optional[Union[str, Path]] = None,
        output_stem: Optional[str] = None,
        save_outputs: bool = False,
        return_arrays: bool = False,
    ) -> Dict[str, Any]:
        """Run tumor segmentation on a radiograph; never fabricates masks when unavailable."""
        warnings: List[str] = []

        if isinstance(image_source, (str, Path)):
            meta_check = validate_image(image_source, apply_exif=False)
            if not meta_check.is_valid:
                return {
                    "status": "error",
                    "modality": "xray",
                    "mask_path": None,
                    "overlay_path": None,
                    "tumor_area_pixels": 0,
                    "tumor_area_ratio": 0.0,
                    "contours": [],
                    "num_contours": 0,
                    "model_version": self.model_version,
                    "inference_time_ms": 0.0,
                    "warnings": [meta_check.error or "Invalid image file."],
                }

        if not self.available or self.model is None:
            return {
                "status": "unavailable",
                "modality": "xray",
                "mask_path": None,
                "overlay_path": None,
                "tumor_area_pixels": 0,
                "tumor_area_ratio": 0.0,
                "contours": [],
                "num_contours": 0,
                "model_version": self.model_version,
                "inference_time_ms": 0.0,
                "warnings": [
                    self.unavailable_reason
                    or "Segmentation model is unavailable; no mask was generated."
                ],
            }

        t0 = time.perf_counter()
        rgb, (orig_w, orig_h), orig_mode = load_image_rgb(image_source, apply_exif=False)
        resized_rgb, resize_meta = resize_image(
            rgb,
            target_size=self.image_size,
            keep_aspect_ratio=self.keep_aspect_ratio,
        )
        tensor = normalize_to_tensor(resized_rgb, mean=self.mean, std=self.std).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            if logits.shape[1] == 1:
                prob_small = torch.sigmoid(logits[0, 0]).detach().cpu().numpy()
            else:
                probs = torch.softmax(logits[0], dim=0)
                prob_small = (1.0 - probs[0]).detach().cpu().numpy()

        orig_prob = map_prob_mask_to_original(prob_small, resize_meta)
        active_thresh = float(self.threshold if threshold is None else threshold)
        binary_mask = (orig_prob >= active_thresh).astype(np.uint8)

        tumor_area_pixels = int(binary_mask.sum())
        total_pixels = max(1, int(orig_h) * int(orig_w))
        tumor_area_ratio = float(tumor_area_pixels / total_pixels)
        contours = extract_mask_contours(binary_mask)

        mask_path_str: Optional[str] = None
        overlay_path_str: Optional[str] = None

        if save_outputs or save_dir is not None:
            out_dir = Path(save_dir or "outputs/predictions")
            out_dir.mkdir(parents=True, exist_ok=True)
            if output_stem:
                stem = output_stem
            elif isinstance(image_source, (str, Path)):
                stem = Path(image_source).stem
            else:
                stem = f"seg_{int(time.time() * 1000)}"

            mask_file = out_dir / f"{stem}_mask.png"
            overlay_file = out_dir / f"{stem}_overlay.png"

            Image.fromarray((binary_mask * 255).astype(np.uint8), mode="L").save(mask_file)
            overlay_rgb = create_mask_overlay(rgb, binary_mask)
            Image.fromarray(overlay_rgb, mode="RGB").save(overlay_file)

            mask_path_str = str(mask_file)
            overlay_path_str = str(overlay_file)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mean_fg_prob = float(orig_prob[binary_mask > 0].mean()) if tumor_area_pixels > 0 else 0.0

        result: Dict[str, Any] = {
            "status": "ok",
            "modality": "xray",
            "mask_path": mask_path_str,
            "overlay_path": overlay_path_str,
            "tumor_area_pixels": tumor_area_pixels,
            "tumor_area_ratio": round(tumor_area_ratio, 6),
            "contours": contours,
            "num_contours": len(contours),
            "mean_mask_probability": round(mean_fg_prob, 4),
            "max_probability": round(float(orig_prob.max()), 4),
            "original_size": [int(orig_w), int(orig_h)],
            "original_mode": orig_mode,
            "threshold": active_thresh,
            "model_version": self.model_version,
            "inference_time_ms": round(elapsed_ms, 2),
            "warnings": warnings,
        }
        if return_arrays:
            result["binary_mask"] = binary_mask
            result["probability_map"] = orig_prob
        return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run BoneGuard AI tumor segmentation inference.")
    parser.add_argument("--image", type=str, required=True, help="Path to input radiograph image.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/best_segmenter.pth",
        help="Path to trained segmentation checkpoint.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="models/segmentation_config.json",
        help="Path to segmentation inference config JSON.",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override mask probability threshold.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save mask & overlay PNGs.")
    parser.add_argument("--save", action="store_true", help="Save mask & overlay PNGs (defaults to outputs/predictions).")
    parser.add_argument("--device", type=str, default=None, help="Device override (auto, cpu, cuda).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    predictor = SegmentationPredictor(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=args.device,
    )
    result = predictor.predict(
        image_source=args.image,
        threshold=args.threshold,
        save_dir=args.output_dir,
        save_outputs=bool(args.save or args.output_dir is not None),
        return_arrays=False,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
