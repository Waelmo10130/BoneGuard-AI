"""Train and evaluate Ultralytics YOLOv8 tumor detector on prepared BTXRD splits."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
import numpy as np
import yaml
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.preprocessing import load_image_rgb
import torch
from src.utils.device import (
    clear_device_cache,
    get_device,
    get_device_info,
    is_amp_supported,
    recommend_batch_size,
    recommend_num_workers,
)
from src.utils.logging import get_logger
from src.utils.reproducibility import set_seed

logger = get_logger("boneguard.detection.train")


def load_detection_config(config_path: Union[str, Path] = "configs/detection.yaml") -> Dict[str, Any]:
    """Load YAML detection configuration file."""
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Detection config not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def _to_yolo_device(device_pref: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    """Resolve PyTorch device via src.utils.device and convert to Ultralytics device arg."""
    dev = get_device(device_pref)
    info = get_device_info(dev).to_dict()
    if dev.type == "cuda":
        yolo_dev = str(dev.index if dev.index is not None else 0)
    elif dev.type == "mps":
        yolo_dev = "mps"
    else:
        yolo_dev = "cpu"
    return yolo_dev, info


def _extract_val_metrics(val_result: Any, class_names: Dict[int, str]) -> Dict[str, Any]:
    """Safely extract mAP@50, mAP@50:95, precision, recall, and per-class AP from YOLO val."""
    box = getattr(val_result, "box", None)
    if box is None:
        return {}

    def _safe_float(val: Any) -> Optional[float]:
        if val is None:
            return None
        try:
            return round(float(val), 6)
        except (TypeError, ValueError):
            return None

    metrics: Dict[str, Any] = {
        "map50": _safe_float(getattr(box, "map50", None)),
        "map50_95": _safe_float(getattr(box, "map", None)),
        "map75": _safe_float(getattr(box, "map75", None)),
        "precision": _safe_float(getattr(box, "mp", None)),
        "recall": _safe_float(getattr(box, "mr", None)),
        "per_class": {},
    }

    ap50_arr = getattr(box, "ap50", None)
    maps_arr = getattr(box, "maps", None)
    names_map = getattr(val_result, "names", None) or class_names

    if ap50_arr is not None or maps_arr is not None:
        ap50_list = np.asarray(ap50_arr).tolist() if ap50_arr is not None else []
        maps_list = np.asarray(maps_arr).tolist() if maps_arr is not None else []
        n_cls = max(len(ap50_list), len(maps_list))
        for idx in range(n_cls):
            cname = str(names_map.get(idx, f"class_{idx}"))
            metrics["per_class"][cname] = {
                "map50": round(float(ap50_list[idx]), 6) if idx < len(ap50_list) else None,
                "map50_95": round(float(maps_list[idx]), 6) if idx < len(maps_list) else None,
            }

    speed = getattr(val_result, "speed", None)
    if isinstance(speed, dict):
        metrics["speed_ms"] = {str(k): round(float(v), 3) for k, v in speed.items()}

    return metrics


def _read_yolo_gt_boxes(label_path: Path, img_w: int, img_h: int) -> List[Tuple[int, float, float, float, float]]:
    """Read normalized YOLO label file and convert back to pixel xyxy tuples."""
    if not label_path.is_file():
        return []
    boxes: List[Tuple[int, float, float, float, float]] = []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return boxes
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(float(parts[0]))
        xc, yc, bw, bh = [float(v) for v in parts[1:]]
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
        boxes.append((cid, x1, y1, x2, y2))
    return boxes


def _render_inference_grid(
    model: Any,
    data_yaml: Path,
    class_names: Dict[int, str],
    output_path: Path,
    imgsz: int = 640,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    yolo_device: str = "cpu",
    max_samples: int = 8,
) -> Optional[str]:
    """Render sample validation/test Ground-Truth vs YOLO Prediction comparison grid."""
    with open(data_yaml, "r", encoding="utf-8") as f:
        dy = yaml.safe_load(f) or {}

    base_dir = Path(dy.get("path", data_yaml.parent))
    split_rel = dy.get("test") or dy.get("val") or "images/val"
    split_name = Path(split_rel).name
    img_dir = base_dir / split_rel
    lbl_dir = base_dir / "labels" / split_name

    if not img_dir.is_dir():
        logger.warning("Image directory %s not found; skipping inference visualization.", img_dir)
        return None

    image_files = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in {".jpeg", ".jpg", ".png", ".bmp"}
    )
    if not image_files:
        return None

    # Prioritize positive tumor images plus up to 2 normal images
    pos_imgs: List[Path] = []
    neg_imgs: List[Path] = []
    for p in image_files:
        lbl = lbl_dir / f"{p.stem}.txt"
        if lbl.is_file() and lbl.read_text(encoding="utf-8").strip():
            pos_imgs.append(p)
        else:
            neg_imgs.append(p)

    selected = pos_imgs[: max(1, max_samples - 2)] + neg_imgs[:2]
    selected = selected[:max_samples]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(selected)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.4 * nrows), squeeze=False)

    for idx, ax in enumerate(axes.flat):
        if idx >= n:
            ax.axis("off")
            continue

        img_path = selected[idx]
        rgb, (w, h), _ = load_image_rgb(img_path)
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)
        thickness = max(2, int(round(max(w, h) / 250)))

        # Draw GT boxes in green
        gt_boxes = _read_yolo_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)
        for cid, x1, y1, x2, y2 in gt_boxes:
            draw.rectangle(
                [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                outline=(40, 210, 90),
                width=thickness,
            )
            draw.text(
                (int(round(x1)), max(4, int(round(y1)) - 14)),
                f"GT:{class_names.get(cid, cid)}",
                fill=(40, 210, 90),
            )

        # Predict with YOLO (PIL RGB avoids BGR conversion issues)
        preds = model.predict(
            source=Image.fromarray(rgb),
            imgsz=imgsz,
            conf=conf_threshold,
            iou=iou_threshold,
            device=yolo_device,
            verbose=False,
        )
        n_pred = 0
        if preds and preds[0].boxes is not None:
            boxes_obj = preds[0].boxes
            xyxy_arr = boxes_obj.xyxy.cpu().numpy()
            conf_arr = boxes_obj.conf.cpu().numpy()
            cls_arr = boxes_obj.cls.cpu().numpy().astype(int)
            n_pred = len(xyxy_arr)
            for (px1, py1, px2, py2), pconf, pcid in zip(xyxy_arr, conf_arr, cls_arr):
                draw.rectangle(
                    [int(round(px1)), int(round(py1)), int(round(px2)), int(round(py2))],
                    outline=(255, 80, 40),
                    width=thickness,
                )
                draw.text(
                    (int(round(px1)), min(h - 14, int(round(py2)) + 4)),
                    f"Pred:{class_names.get(int(pcid), pcid)} {float(pconf):.2f}",
                    fill=(255, 80, 40),
                )

        ax.imshow(np.asarray(pil_img))
        ax.set_title(f"{split_name}: {img_path.name}\nGT={len(gt_boxes)} (green) | Pred={n_pred} (red)", fontsize=9)
        ax.axis("off")

    fig.suptitle("BoneGuard AI - YOLOv8 Detection GT vs Predictions", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    logger.info("Saved detection inference grid to %s", output_path)
    return str(output_path)


def _is_oom_error(exc: BaseException) -> bool:
    """Return True if an exception represents a CPU/CUDA/MPS Out-Of-Memory error."""
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda out of memory" in msg
        or "cublas_status_alloc_failed" in msg
        or "mps backend out of memory" in msg
    )


def _resolve_resume_checkpoint(
    resume_override: Optional[Union[str, bool]],
    train_cfg: Dict[str, Any],
    project_dir: Path,
    run_name: str,
) -> Optional[Path]:
    """Resolve optional resume checkpoint path (`last.pt`) and verify it exists."""
    raw = (
        resume_override
        if resume_override is not None
        else (train_cfg.get("resume_checkpoint") or train_cfg.get("resume", False))
    )
    if raw is None or raw is False:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped.lower() in ("false", "none", "0"):
            return None
        if stripped.lower() == "true":
            candidate = project_dir / run_name / "weights" / "last.pt"
        else:
            candidate = Path(stripped)
    elif raw is True:
        candidate = project_dir / run_name / "weights" / "last.pt"
    else:
        candidate = Path(str(raw))

    if not candidate.is_file():
        raise FileNotFoundError(
            f"Resume checkpoint not found at '{candidate}'. Cannot resume YOLO training."
        )
    return candidate


def train_detector(
    config: Dict[str, Any],
    epochs_override: Optional[int] = None,
    batch_override: Optional[int] = None,
    imgsz_override: Optional[int] = None,
    model_override: Optional[str] = None,
    device_override: Optional[str] = None,
    workers_override: Optional[int] = None,
    data_yaml_override: Optional[str] = None,
    fraction: float = 1.0,
    eval_only: bool = False,
    resume_override: Optional[Union[str, bool]] = None,
) -> Dict[str, Any]:
    """Train and/or evaluate YOLOv8 detector and save best weights, config, and metrics."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required for detection training. Install it in .venv."
        ) from exc

    seed = int(config.get("seed", 42))
    set_seed(seed)

    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    out_cfg = config.get("outputs", {})

    data_yaml = Path(data_yaml_override or data_cfg.get("data_yaml", "data/processed/detection/data.yaml"))
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Prepared YOLO data.yaml not found at {data_yaml}. Run `python -m src.detection.prepare_data` first."
        )

    with open(data_yaml, "r", encoding="utf-8") as f:
        data_meta = yaml.safe_load(f) or {}
    raw_names = data_meta.get("names", {})
    class_names: Dict[int, str] = (
        {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, dict)
        else {idx: str(name) for idx, name in enumerate(raw_names)}
    )

    preferred_dev = device_override or train_cfg.get("device", "auto")
    yolo_device, device_info = _to_yolo_device(preferred_dev)
    pytorch_dev = get_device(preferred_dev)

    variant = model_override or model_cfg.get("variant", "yolov8n.pt")
    imgsz = int(imgsz_override if imgsz_override is not None else model_cfg.get("imgsz", 640))
    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 30))
    patience = int(train_cfg.get("patience", 10))
    conf_thresh = float(model_cfg.get("conf_threshold", 0.25))
    iou_thresh = float(model_cfg.get("iou_threshold", 0.45))

    cfg_batch = batch_override if batch_override is not None else train_cfg.get("batch", 8)
    if isinstance(cfg_batch, str) and cfg_batch.lower() == "auto":
        batch = recommend_batch_size(default_gpu_batch=16, default_cpu_batch=8, device=pytorch_dev)
    else:
        batch = max(1, int(cfg_batch))

    cfg_workers = workers_override if workers_override is not None else train_cfg.get("workers", 0)
    if isinstance(cfg_workers, str) and cfg_workers.lower() == "auto":
        workers = recommend_num_workers(max_workers=4, device=pytorch_dev)
    else:
        workers = max(0, int(cfg_workers))

    amp_enabled = bool(train_cfg.get("amp", True)) and is_amp_supported(pytorch_dev)

    best_weights_dst = Path(out_cfg.get("best_weights_path", "models/best_detector.pt"))
    saved_config_dst = Path(out_cfg.get("saved_config_path", "models/detection_config.yaml"))
    metrics_dst = Path(out_cfg.get("metrics_report_path", "outputs/reports/detection_metrics.json"))
    inference_fig_dst = Path(out_cfg.get("inference_fig", "outputs/figures/detection_predictions.png"))

    project_dir = Path(train_cfg.get("project_dir", "outputs/logs/yolo_runs")).resolve()
    run_name = str(train_cfg.get("run_name", "btxrd_yolov8"))

    logger.info(
        "Detection setup | device=%s (%s) | variant=%s | imgsz=%d | epochs=%d | batch=%d | workers=%d | amp=%s | fraction=%.2f",
        yolo_device,
        device_info.get("device_name"),
        variant,
        imgsz,
        epochs,
        batch,
        workers,
        amp_enabled,
        fraction,
    )

    training_time_sec = 0.0
    train_run_dir: Optional[Path] = None
    oom_retries = 0
    current_batch = batch
    resume_ckpt: Optional[Path] = None

    if eval_only:
        if not best_weights_dst.is_file():
            raise FileNotFoundError(f"--eval-only specified but {best_weights_dst} does not exist.")
        eval_weights = best_weights_dst
    else:
        resume_ckpt = _resolve_resume_checkpoint(
            resume_override=resume_override,
            train_cfg=train_cfg,
            project_dir=project_dir,
            run_name=run_name,
        )
        max_oom_retries = max(0, int(train_cfg.get("max_oom_retries", 3)))
        model_source = str(resume_ckpt) if resume_ckpt is not None else variant
        if resume_ckpt is not None:
            logger.info("Resuming YOLO training from checkpoint %s", resume_ckpt)

        t0 = time.perf_counter()
        train_kwargs: Dict[str, Any] = {
            "data": str(data_yaml.resolve()),
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": current_batch,
            "device": yolo_device,
            "workers": workers,
            "patience": patience,
            "seed": seed,
            "amp": amp_enabled,
            "cache": bool(train_cfg.get("cache", False)),
            "lr0": float(train_cfg.get("lr0", 0.01)),
            "lrf": float(train_cfg.get("lrf", 0.01)),
            "optimizer": str(train_cfg.get("optimizer", "auto")),
            "project": str(project_dir),
            "name": run_name,
            "exist_ok": True,
            "plots": True,
            "verbose": True,
        }
        if resume_ckpt is not None:
            train_kwargs["resume"] = True
        if 0.0 < fraction < 1.0:
            train_kwargs["fraction"] = float(fraction)

        model = None
        results = None
        for attempt in range(max_oom_retries + 1):
            attempt_kwargs = dict(train_kwargs)
            attempt_kwargs["batch"] = current_batch
            try:
                model = YOLO(model_source)
                results = model.train(**attempt_kwargs)
                break
            except Exception as exc:
                if not _is_oom_error(exc):
                    raise
                clear_device_cache(pytorch_dev)
                if current_batch <= 1 or attempt >= max_oom_retries:
                    logger.error(
                        "YOLO training failed due to OOM at batch=%d (retries=%d).",
                        current_batch,
                        attempt,
                    )
                    raise
                next_batch = max(1, current_batch // 2)
                logger.warning(
                    "OOM detected during YOLO training at batch=%d (attempt %d/%d); "
                    "clearing cache and retrying with batch=%d.",
                    current_batch,
                    attempt + 1,
                    max_oom_retries,
                    next_batch,
                )
                current_batch = next_batch
                oom_retries += 1

        training_time_sec = round(time.perf_counter() - t0, 2)

        trainer = getattr(model, "trainer", None)
        save_dir = Path(getattr(trainer, "save_dir", getattr(results, "save_dir", project_dir / run_name)))
        train_run_dir = save_dir
        best_candidate = Path(getattr(trainer, "best", save_dir / "weights" / "best.pt"))
        if not best_candidate.is_file():
            last_candidate = Path(getattr(trainer, "last", save_dir / "weights" / "last.pt"))
            if not last_candidate.is_file():
                raise FileNotFoundError(
                    f"Neither best.pt nor last.pt was produced in {save_dir / 'weights'}"
                )
            logger.warning("best.pt not found; falling back to last.pt at %s", last_candidate)
            best_candidate = last_candidate

        best_weights_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_candidate, best_weights_dst)
        eval_weights = best_weights_dst
        logger.info("Copied best detector weights to %s", best_weights_dst)

    clear_device_cache(pytorch_dev)
    eval_model = YOLO(str(eval_weights))

    # Evaluate on val and test splits
    logger.info("Evaluating detector on validation split...")
    val_res = eval_model.val(
        data=str(data_yaml.resolve()),
        split="val",
        imgsz=imgsz,
        batch=current_batch,
        conf=conf_thresh,
        iou=iou_thresh,
        device=yolo_device,
        workers=workers,
        plots=True,
        verbose=False,
    )
    val_metrics = _extract_val_metrics(val_res, class_names=class_names)

    test_metrics: Dict[str, Any] = {}
    if data_meta.get("test"):
        logger.info("Evaluating detector on test split...")
        test_res = eval_model.val(
            data=str(data_yaml.resolve()),
            split="test",
            imgsz=imgsz,
            batch=current_batch,
            conf=conf_thresh,
            iou=iou_thresh,
            device=yolo_device,
            workers=workers,
            plots=True,
            verbose=False,
        )
        test_metrics = _extract_val_metrics(test_res, class_names=class_names)

    vis_path = _render_inference_grid(
        model=eval_model,
        data_yaml=data_yaml,
        class_names=class_names,
        output_path=inference_fig_dst,
        imgsz=imgsz,
        conf_threshold=conf_thresh,
        iou_threshold=iou_thresh,
        yolo_device=yolo_device,
    )

    model_version = f"{Path(variant).stem}-imgsz{imgsz}-{data_cfg.get('class_mode', 'superclass_2')}"
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    resolved_config = {
        "model_version": model_version,
        "trained_at_utc": timestamp_utc,
        "variant": variant,
        "class_mode": data_cfg.get("class_mode", "superclass_2"),
        "class_names": class_names,
        "imgsz": imgsz,
        "epochs": epochs,
        "batch": current_batch,
        "batch_initial": batch,
        "oom_retries": oom_retries,
        "resumed_from": str(resume_ckpt) if resume_ckpt is not None else None,
        "patience": patience,
        "seed": seed,
        "conf_threshold": conf_thresh,
        "iou_threshold": iou_thresh,
        "device": yolo_device,
        "amp": amp_enabled,
        "fraction": fraction,
        "data_yaml": str(data_yaml),
        "best_weights_path": str(best_weights_dst),
    }

    saved_config_dst.parent.mkdir(parents=True, exist_ok=True)
    with open(saved_config_dst, "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_config, f, sort_keys=False)

    report = {
        "model_version": model_version,
        "timestamp_utc": timestamp_utc,
        "eval_only": eval_only,
        "weights_path": str(best_weights_dst),
        "config_path": str(saved_config_dst),
        "train_run_dir": str(train_run_dir) if train_run_dir else None,
        "training_time_sec": training_time_sec,
        "epochs_configured": epochs,
        "fraction": fraction,
        "imgsz": imgsz,
        "batch": current_batch,
        "batch_initial": batch,
        "oom_retries": oom_retries,
        "resumed_from": str(resume_ckpt) if resume_ckpt is not None else None,
        "class_names": class_names,
        "device_info": device_info,
        "validation": val_metrics,
        "test": test_metrics,
        "inference_visualization": vis_path,
    }

    metrics_dst.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_dst, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "Detector evaluation complete | Val mAP@50=%.4f mAP@50:95=%.4f | Test mAP@50=%s mAP@50:95=%s",
        val_metrics.get("map50") or 0.0,
        val_metrics.get("map50_95") or 0.0,
        test_metrics.get("map50"),
        test_metrics.get("map50_95"),
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate YOLOv8 bone tumor detector.")
    parser.add_argument("--config", default="configs/detection.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--model", default=None, help="YOLOv8 variant or checkpoint, e.g. yolov8n.pt")
    parser.add_argument("--device", default=None, help="auto, cpu, cuda, cuda:0")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--data-yaml", default=None)
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction (0 < f <= 1.0) for fast smoke tests")
    parser.add_argument("--resume", default=None, help="Checkpoint path (e.g. last.pt) or 'true' to resume interrupted YOLO training")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    cfg = load_detection_config(args.config)
    report = train_detector(
        config=cfg,
        epochs_override=args.epochs,
        batch_override=args.batch,
        imgsz_override=args.imgsz,
        model_override=args.model,
        device_override=args.device,
        workers_override=args.workers,
        data_yaml_override=args.data_yaml,
        fraction=args.fraction,
        eval_only=args.eval_only,
        resume_override=args.resume,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
