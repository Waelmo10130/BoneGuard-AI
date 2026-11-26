"""Single-image local CPU inference CLI with optional user ROI, uncertainty, OOD, and Grad-CAM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.resource_monitor import configure_cpu_environment

configure_cpu_environment(num_threads=2, num_interop_threads=1)

from src.classification.predict import ClassificationPredictor
from src.detection.predict import DetectionPredictor
from src.explainability.gradcam import generate_gradcam_artifacts
from src.segmentation.predict import SegmentationPredictor


def _parse_roi(roi_str: Optional[str]) -> Optional[List[float]]:
    if not roi_str:
        return None
    parts = [float(x.strip()) for x in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--roi expects 4 comma-separated coordinates 'x1,y1,x2,y2', got {roi_str!r}")
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description="BoneGuard AI — Local CPU Single-Image Prediction")
    parser.add_argument("--image", type=str, required=True, help="Path to input X-ray image.")
    parser.add_argument("--checkpoint", type=str, default="models/best_classifier.pth")
    parser.add_argument("--config", type=str, default="models/classifier_config.json")
    parser.add_argument("--class-mapping", type=str, default="models/class_mapping.json")
    parser.add_argument("--roi", type=str, default=None, help="Optional user ROI 'x1,y1,x2,y2' in original pixels.")
    parser.add_argument("--roi-margin", type=float, default=0.25)
    parser.add_argument("--metadata-json", type=str, default=None, help="Optional JSON string with age, gender, anatomical_region, view_type.")
    parser.add_argument("--gradcam", action="store_true", help="Save Grad-CAM overlay under outputs/predictions/.")
    parser.add_argument("--output-dir", type=str, default="outputs/predictions")
    parser.add_argument("--tta", action="store_true", help="Enable horizontal-flip TTA.")
    args = parser.parse_args()

    roi_box = _parse_roi(args.roi)
    meta = json.loads(args.metadata_json) if args.metadata_json else None

    cls_pred = ClassificationPredictor(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        class_mapping_path=args.class_mapping,
        device="cpu",
        tta=args.tta,
    )
    cls_res = cls_pred.predict(
        args.image,
        tta=args.tta,
        metadata=meta,
        roi_box=roi_box,
        roi_margin=args.roi_margin,
    )

    gradcam_info: Optional[Dict[str, Any]] = None
    if args.gradcam and cls_pred.is_available and cls_pred.model is not None:
        tensor, orig_rgb, tf_meta = cls_pred.preprocess(
            args.image, roi_box=roi_box, roi_margin=args.roi_margin
        )
        cam_res = generate_gradcam_artifacts(
            model=cls_pred.model,
            input_tensor=tensor,
            original_image=orig_rgb,
            transform_meta=tf_meta,
            class_names=cls_pred.class_names,
            architecture=cls_pred.backbone,
            target_layer=cls_pred.target_layer,
            output_dir=Path(args.output_dir),
            prefix=Path(args.image).stem,
            save_outputs=True,
            device=cls_pred.device,
        )
        gradcam_info = cam_res.to_dict(include_arrays=False)

    det_pred = DetectionPredictor(device="cpu")
    det_res = (
        det_pred.predict(args.image)
        if det_pred.is_available
        else {"status": "unavailable", "reason": det_pred.unavailable_reason}
    )

    seg_pred = SegmentationPredictor(device="cpu")
    seg_res = (
        seg_pred.predict(args.image, save_dir=Path(args.output_dir), save_outputs=True)
        if seg_pred.is_available
        else {"status": "unavailable", "reason": seg_pred.unavailable_reason}
    )

    payload = {
        "image": args.image,
        "classification": cls_res,
        "gradcam": gradcam_info,
        "detection": det_res,
        "segmentation": seg_res,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
