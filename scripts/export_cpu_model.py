"""CPU inference optimization, TorchScript/ONNX export, and equivalence verification."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.resource_monitor import atomic_json_save, configure_cpu_environment

configure_cpu_environment(num_threads=2, num_interop_threads=1)

import numpy as np
import torch

from src.classification.model import load_classifier_from_checkpoint


def export_and_benchmark(
    checkpoint_path: Path = Path("models/best_classifier.pth"),
    output_dir: Path = Path("outputs/models"),
    report_path: Path = Path("outputs/reports/cpu_inference_export.json"),
    runs: int = 30,
) -> Dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {checkpoint_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model, payload = load_classifier_from_checkpoint(checkpoint_path, device="cpu", strict=True)
    cfg = payload.get("config", {})
    img_sz = cfg.get("image_size", [160, 160])
    h, w = int(img_sz[0]), int(img_sz[1])
    use_fusion = bool(cfg.get("use_metadata_fusion", False))
    meta_dim = int(cfg.get("metadata_dim", 0))

    model.eval()
    sample_x = torch.randn(1, 3, h, w)
    sample_meta = torch.zeros(1, meta_dim) if use_fusion and meta_dim > 0 else None

    # Benchmark eager PyTorch batch=1 CPU latency
    with torch.no_grad():
        for _ in range(3):
            _ = model(sample_x, metadata=sample_meta) if sample_meta is not None else model(sample_x)
        t0 = time.perf_counter()
        for _ in range(runs):
            ref_out = model(sample_x, metadata=sample_meta) if sample_meta is not None else model(sample_x)
        eager_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    # Export TorchScript trace
    ts_path = output_dir / "best_classifier_cpu.pt"
    inputs = (sample_x, sample_meta) if sample_meta is not None else (sample_x,)
    traced = torch.jit.trace(model, inputs)
    traced.save(str(ts_path))
    reloaded_ts = torch.jit.load(str(ts_path), map_location="cpu")
    with torch.no_grad():
        ts_out = reloaded_ts(*inputs)
        ts_max_diff = float((ref_out - ts_out).abs().max().item())
        t1 = time.perf_counter()
        for _ in range(runs):
            _ = reloaded_ts(*inputs)
        ts_ms = ((time.perf_counter() - t1) / runs) * 1000.0

    # Optional ONNX export + equivalence check
    onnx_status: Dict[str, Any]
    try:
        import onnx  # type: ignore[import-not-found]  # noqa: F401
        import onnxruntime as ort  # type: ignore[import-not-found]

        onnx_path = output_dir / "best_classifier_cpu.onnx"
        input_names = ["image", "metadata"] if sample_meta is not None else ["image"]
        torch.onnx.export(
            model,
            inputs,
            str(onnx_path),
            input_names=input_names,
            output_names=["logits"],
            opset_version=14,
        )
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_inputs = {"image": sample_x.numpy()}
        if sample_meta is not None:
            ort_inputs["metadata"] = sample_meta.numpy()
        ort_out = sess.run(None, ort_inputs)[0]
        onnx_diff = float(np.max(np.abs(ref_out.numpy() - ort_out)))
        onnx_status = {
            "exported": True,
            "onnx_path": str(onnx_path),
            "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
            "max_abs_diff": onnx_diff,
            "equivalence_passed": bool(onnx_diff < 1e-4),
        }
    except ImportError as exc:
        onnx_status = {
            "exported": False,
            "reason": f"ONNX/onnxruntime not installed ({exc}); PyTorch CPU & TorchScript used instead.",
        }

    report = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_size_mb": round(checkpoint_path.stat().st_size / (1024 * 1024), 3),
        "backbone": cfg.get("backbone"),
        "image_size": [h, w],
        "use_metadata_fusion": use_fusion,
        "eager_cpu_bs1_ms": round(eager_ms, 3),
        "torchscript": {
            "path": str(ts_path),
            "size_mb": round(ts_path.stat().st_size / (1024 * 1024), 3),
            "max_abs_diff": ts_max_diff,
            "equivalence_passed": bool(ts_max_diff < 1e-4),
            "bs1_ms": round(ts_ms, 3),
        },
        "onnx": onnx_status,
    }
    atomic_json_save(report, report_path)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export and benchmark CPU inference model.")
    parser.add_argument("--checkpoint", type=str, default="models/best_classifier.pth")
    args = parser.parse_args()
    res = export_and_benchmark(checkpoint_path=Path(args.checkpoint))
    print(json.dumps(res, indent=2))
