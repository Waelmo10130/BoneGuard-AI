"""Reusable YOLOv8 tumor detection predictor and CLI for BoneGuard AI."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import yaml
from PIL import Image, ImageDraw, UnidentifiedImageError

from src.data.preprocessing import load_image_rgb, validate_image
from src.utils.device import get_device
from src.utils.logging import get_logger

logger = get_logger("boneguard.detection.predict")


class DetectionPredictor:
    """Reusable YOLOv8 radiograph lesion detector with safe unavailability handling."""

    def __init__(
        self,
        weights_path: Union[str, Path] = "models/best_detector.pt",
        config_path: Optional[Union[str, Path]] = "models/detection_config.yaml",
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
        device: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.config_path = Path(config_path) if config_path is not None else None
        self.config: Dict[str, Any] = {}
        self._model: Any = None
        self._unavailable_reason: Optional[str] = None

        if self.config_path is not None and self.config_path.is_file():
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    self.config = yaml.safe_load(f) or {}
            except Exception as exc:
                logger.warning("Failed to read detection config %s: %s", self.config_path, exc)

        self.conf_threshold = float(
            conf_threshold
            if conf_threshold is not None
            else self.config.get("conf_threshold", 0.25)
        )
        self.iou_threshold = float(
            iou_threshold
            if iou_threshold is not None
            else self.config.get("iou_threshold", 0.45)
        )
        self.imgsz = int(imgsz if imgsz is not None else self.config.get("imgsz", 640))
        self.model_version: Optional[str] = self.config.get("model_version")

        raw_names = self.config.get("class_names", {})
        self.class_names: Dict[int, str] = (
            {int(k): str(v) for k, v in raw_names.items()}
            if isinstance(raw_names, dict)
            else {}
        )

        pytorch_dev = get_device(device or self.config.get("device", "auto"))
        if pytorch_dev.type == "cuda":
            self._yolo_device = str(pytorch_dev.index if pytorch_dev.index is not None else 0)
        elif pytorch_dev.type == "mps":
            self._yolo_device = "mps"
        else:
            self._yolo_device = "cpu"

        self._load_model()

    def _load_model(self) -> None:
        if not self.weights_path.is_file():
            self._unavailable_reason = (
                f"Detection weights not found at '{self.weights_path}'. "
                "Train the detector first (`python -m src.detection.train`)."
            )
            logger.warning(self._unavailable_reason)
            return

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            self._unavailable_reason = f"ultralytics package unavailable: {exc}"
            logger.warning(self._unavailable_reason)
            return

        try:
            self._model = YOLO(str(self.weights_path))
            model_names = getattr(self._model, "names", None)
            if isinstance(model_names, dict) and not self.class_names:
                self.class_names = {int(k): str(v) for k, v in model_names.items()}
            if not self.model_version:
                self.model_version = f"{self.weights_path.stem}-imgsz{self.imgsz}"
            logger.info(
                "Loaded DetectionPredictor weights from %s (version=%s, device=%s)",
                self.weights_path,
                self.model_version,
                self._yolo_device,
            )
        except Exception as exc:
            self._model = None
            self._unavailable_reason = f"Failed to load detection weights '{self.weights_path}': {exc}"
            logger.error(self._unavailable_reason)

    @property
    def is_available(self) -> bool:
        return self._model is not None

    @property
    def available(self) -> bool:
        return self.is_available

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._unavailable_reason

    @staticmethod
    def _validate_and_load(
        source: Union[str, Path, bytes, bytearray, Image.Image, np.ndarray],
    ) -> tuple[Optional[np.ndarray], Optional[tuple[int, int]], Optional[str]]:
        if isinstance(source, (str, Path)):
            meta = validate_image(source)
            if not meta.is_valid:
                return None, None, f"Invalid input image: {meta.error}"
        try:
            rgb, (orig_w, orig_h), _ = load_image_rgb(source)
        except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as exc:
            return None, None, f"Failed to decode input image: {exc}"
        if orig_w <= 0 or orig_h <= 0:
            return None, None, f"Invalid image dimensions: {orig_w}x{orig_h}"
        return rgb, (orig_w, orig_h), None

    @staticmethod
    def save_visualization(
        rgb: np.ndarray,
        detections: Sequence[Dict[str, Any]],
        output_path: Union[str, Path],
    ) -> str:
        """Draw predicted bounding boxes onto RGB image and save to disk."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        h, w = rgb.shape[:2]
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)
        thickness = max(2, int(round(max(w, h) / 250)))

        palette = {
            "Benign": (40, 200, 90),
            "Malignant": (235, 55, 55),
            "Tumor": (0, 180, 240),
        }

        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
            label = str(det["label"])
            conf = float(det["confidence"])
            color = palette.get(label, (255, 165, 0))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)
            text = f"{label} {conf:.2f}"
            ty = max(4, y1 - 14)
            draw.text((x1, ty), text, fill=color)

        pil_img.save(out)
        return str(out)

    def predict(
        self,
        source: Union[str, Path, bytes, bytearray, Image.Image, np.ndarray],
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        save_vis_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Run tumor bounding-box detection on a single radiograph.

        Returns bounding boxes in original pixel `xyxy` coordinates, or explicit
        `status="unavailable"` if the trained checkpoint is missing.
        """
        rgb, dims, img_err = self._validate_and_load(source)
        image_size = [int(dims[0]), int(dims[1])] if dims is not None else None

        if not self.is_available:
            warnings = [self._unavailable_reason or "Detector model is unavailable."]
            if img_err:
                warnings.append(img_err)
            return {
                "status": "unavailable",
                "modality": "xray",
                "detections": [],
                "num_detections": 0,
                "top_label": None,
                "top_confidence": None,
                "image_size": image_size,
                "model_version": self.model_version,
                "inference_time_ms": 0.0,
                "annotated_image_path": None,
                "warnings": warnings,
            }

        if img_err or rgb is None or dims is None:
            return {
                "status": "error",
                "modality": "xray",
                "detections": [],
                "num_detections": 0,
                "top_label": None,
                "top_confidence": None,
                "image_size": None,
                "model_version": self.model_version,
                "inference_time_ms": 0.0,
                "annotated_image_path": None,
                "warnings": [img_err or "Invalid input image."],
            }

        orig_w, orig_h = dims
        conf = float(self.conf_threshold if conf_threshold is None else conf_threshold)
        iou = float(self.iou_threshold if iou_threshold is None else iou_threshold)
        warnings: List[str] = []

        t0 = time.perf_counter()
        results = self._model.predict(
            source=Image.fromarray(rgb),
            imgsz=self.imgsz,
            conf=conf,
            iou=iou,
            device=self._yolo_device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[Dict[str, Any]] = []
        if results and results[0].boxes is not None:
            boxes_obj = results[0].boxes
            xyxy_arr = boxes_obj.xyxy.cpu().numpy()
            conf_arr = boxes_obj.conf.cpu().numpy()
            cls_arr = boxes_obj.cls.cpu().numpy().astype(int)
            names_map = getattr(results[0], "names", None) or self.class_names

            for (x1, y1, x2, y2), score, cid in zip(xyxy_arr, conf_arr, cls_arr):
                cx1 = float(np.clip(x1, 0.0, float(orig_w)))
                cy1 = float(np.clip(y1, 0.0, float(orig_h)))
                cx2 = float(np.clip(x2, 0.0, float(orig_w)))
                cy2 = float(np.clip(y2, 0.0, float(orig_h)))
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                label = str(
                    names_map.get(int(cid), self.class_names.get(int(cid), f"class_{int(cid)}"))
                )
                detections.append(
                    {
                        "bbox_xyxy": [round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)],
                        "bbox_xyxy_norm": [
                            round(cx1 / orig_w, 6),
                            round(cy1 / orig_h, 6),
                            round(cx2 / orig_w, 6),
                            round(cy2 / orig_h, 6),
                        ],
                        "confidence": round(float(score), 4),
                        "class_id": int(cid),
                        "label": label,
                    }
                )

        detections.sort(key=lambda d: d["confidence"], reverse=True)

        annotated_path: Optional[str] = None
        if save_vis_path is not None:
            annotated_path = self.save_visualization(rgb, detections, save_vis_path)

        return {
            "status": "ok",
            "modality": "xray",
            "detections": detections,
            "num_detections": len(detections),
            "top_label": detections[0]["label"] if detections else None,
            "top_confidence": detections[0]["confidence"] if detections else None,
            "image_size": [int(orig_w), int(orig_h)],
            "model_version": self.model_version,
            "conf_threshold": conf,
            "iou_threshold": iou,
            "inference_time_ms": round(elapsed_ms, 2),
            "annotated_image_path": annotated_path,
            "warnings": warnings,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLOv8 bone tumor detection inference.")
    parser.add_argument("--image", required=True, help="Path to input radiograph image")
    parser.add_argument("--weights", default="models/best_detector.pt")
    parser.add_argument("--config", default="models/detection_config.yaml")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-vis", default=None, help="Optional path to save annotated image")
    args = parser.parse_args()

    predictor = DetectionPredictor(
        weights_path=args.weights,
        config_path=args.config,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
    )
    result = predictor.predict(args.image, save_vis_path=args.save_vis)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
