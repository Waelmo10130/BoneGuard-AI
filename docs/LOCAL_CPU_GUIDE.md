# BoneGuard AI — Local Windows CPU Guide

## 1. Hardware Profile (`configs/cpu_low_ram.yaml`)

Designed specifically for constrained Windows CPU laptops:
- **CPU**: Intel Core i5-6300U (2 cores / 4 logical threads), CPU-only PyTorch (`device: cpu`)
- **RAM**: 8 GB (`7.89 GiB` usable)
- **Thread Caps**: `torch.set_num_threads(2)`, `torch.set_num_interop_threads(1)`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1`
- **DataLoader Safety**: `num_workers=0`, `pin_memory=False`, disk-backed `160x160` PNG and feature caches (`data/cache/`)

---

## 2. Resource Monitor & Atomic Checkpointing

Implemented in [`src/utils/resource_monitor.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/src/utils/resource_monitor.py):
- Warns when system RAM reaches **80%**.
- Triggers `gc.collect()` and stops gracefully with an atomic `last_*.pth` checkpoint if RAM remains **>= 85%** or available RAM drops below **350 MB**.
- Catches `Ctrl+C` (`KeyboardInterrupt`) and saves an atomic checkpoint with optimizer, scheduler, epoch, global step, and Python/NumPy/PyTorch RNG states.
- Use `--resume auto` to continue seamlessly from the latest checkpoint without resetting epoch or optimizer state.

---

## 3. Windows Local Commands

### Activate Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### 1. Hardware & Throughput Benchmark
```powershell
python scripts/benchmark_cpu.py
```

### 2. Local CPU Training (Resumable)
```powershell
python scripts/run_local_training.py --profile low_ram_cpu --task classification --resume auto
# Or via Windows batch launcher:
.\run_local_training.bat
```
Optional segmentation training:
```powershell
python scripts/run_local_training.py --profile low_ram_cpu --task segmentation --resume auto
```

### 3. Validation & Final Held-Out Test Evaluation
```powershell
python scripts/evaluate_all.py --split validation
python scripts/evaluate_all.py --split test --final
```

### 4. Single-Image Inference & Grad-CAM
```powershell
python scripts/predict_image.py --image "data\raw\images\IMG000013.jpeg" --gradcam
# With optional user-provided ROI [x1,y1,x2,y2]:
python scripts/predict_image.py --image "data\raw\images\IMG000013.jpeg" --roi "200,300,900,1100" --gradcam
# Or via Windows batch launcher:
.\run_local_inference.bat "data\raw\images\IMG000013.jpeg" --gradcam
```

### 5. CPU Inference Export & Latency Benchmark
```powershell
python scripts/export_cpu_model.py --checkpoint models/best_classifier.pth
```

### 6. Start FastAPI Local Service
```powershell
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```
