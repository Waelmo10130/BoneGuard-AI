# BoneGuard AI

**Modular Bone Tumor Radiograph (X-Ray) Classification, Localization, Segmentation & Explainability System**

> **Important Clinical & Safety Disclaimer:** BoneGuard AI is a **research and engineering prototype** trained and evaluated exclusively on musculoskeletal **X-ray radiographs** from the BTXRD dataset. It is **not** a clinical diagnostic device, has **not** undergone prospective clinical trials or regulatory clearance, and **must not** be used as standalone medical advice or autonomous diagnostic proof. All Grad-CAM heatmaps, segmentation masks, and high-sensitivity screening policies (`EXPERIMENTAL_REVIEW_ORIENTED_MODE`) are decision-support outputs only. MRI and CT analysis modules are **not implemented** (`not_implemented / unvalidated`) and are explicitly rejected by the API (`HTTP 422 unsupported_modality`).

---

## Table of Contents

1. [Overview](#1-overview)
2. [System Architecture & Repository Layout](#2-system-architecture--repository-layout)
3. [Dataset Citation, Quarantine & Local Placement](#3-dataset-citation-quarantine--local-placement)
4. [Installation](#4-installation)
5. [Environment Setup](#5-environment-setup)
6. [Local CPU & Full Pipeline Commands](#6-local-cpu--full-pipeline-commands)
7. [Evaluation & Verification Commands](#7-evaluation--verification-commands)
8. [Inference Commands & FastAPI Service](#8-inference-commands--fastapi-service)
9. [API Usage Examples](#9-api-usage-examples)
10. [Measured Results & Phase 1–2 Summary](#10-measured-results--phase-12-summary)
11. [Limitations & Safety Constraints](#11-limitations--safety-constraints)
12. [Future MRI / CT Extension Roadmap](#12-future-mri--ct-extension-roadmap)
13. [License, Citation & Documentation Index](#13-license-citation--documentation-index)

---

## 1. Overview

BoneGuard AI is an end-to-end medical imaging research and MLOps system for musculoskeletal bone tumor analysis on planar X-ray radiographs. It executes **100% locally on CPU** (tested on Windows Intel Core i5-6300U, 8 GB RAM, CPU-only PyTorch) with RAM-aware guardrails and atomic checkpoint recovery (`--resume auto`), while also supporting optional GPU training notebooks:

- **3-Class Radiograph Classification** (`src/classification/`, `src/phase2/`): `Normal`, `Benign`, and `Malignant` classification across `mobilenet_v3_small`, `efficientnet_b0`, `efficientnet_v2_s`, `densenet121`, `resnet50`, and `convnext_tiny`, with disk-cached embeddings, `effective_num` / `sqrt` / `FocalLoss`, train-fitted `clinical_11d` / demographic metadata fusion (excluding shortcut-prone `center` and `anatomical_site`), validation temperature scaling, operating-point selection, predictive `uncertainty`, and radiograph `ood` screening.
- **Automatic Lesion Localization & ROI Pipelines** (`src/detection/`, `src/phase2/phase_d_localization.py`): Strict separation between **Oracle ROI** (ground-truth LabelMe reference upper bound), **Real Full-Image**, and **Predicted-ROI / Dual-Stream** (`SpatialTumorLocalizer` trained on BTXRD boxes with zero LabelMe access at inference), plus Ultralytics YOLOv8 preparation & training interface (`src/detection/`).
- **Tumor Segmentation** (`src/segmentation/`, `src/phase2/phase_e_*.py`): U-Net (`PurePyTorchUNet` CPU baseline & `GroupNormUNet` / `MobileNetV3SegUNet` / `smp.Unet` support) with Dice + BCE/Focal losses, OOM batch halving, and `--resume`.
- **Explainability & Reporting** (`src/explainability/`, `src/evaluation/`, `src/reliability/`): Grad-CAM saliency mapped back to native radiograph coordinates (`ResizeTransformMeta`), per-class `FP`/`FN` & HD95 metrics, calibration metrics (Brier, LogLoss, ECE), Pydantic-validated JSON/Markdown reports, and PDF report generation (`save_pdf_report`).
- **Auxiliary Stanford MURA Integration** (`src/mura/`): Strictly isolated binary (`Normal`/`Abnormal`) supervised and SimCLR SSL pretraining & backbone transfer (`--export-backbone`), never mixing MURA into BTXRD validation/test sets.

---

## 2. System Architecture & Repository Layout

```text
BoneGuard-AI/
├── configs/                 # cpu_low_ram.yaml, classification.yaml, detection.yaml, segmentation.yaml, mura_pretrain.yaml
├── data/
│   ├── raw/                 # BTXRD dataset.xlsx, images/, Annotations/ (git-ignored, read-only)
│   ├── splits/              # Leak-free train/val/test CSVs + quarantined_samples.csv + split_summary.json
│   ├── processed/           # Prepared YOLO detection manifests (git-ignored)
│   └── cache/               # Disk-backed resized PNG & feature caches (git-ignored)
├── docs/                    # Technical reports, error analysis, architecture, model card, API docs
├── logs/                    # local_training.log
├── models/                  # Saved local checkpoints (git-ignored)
├── notebooks/               # Exploration, optional Colab GPU, and MURA pretraining notebooks
├── outputs/
│   ├── experiments/         # Experiment registry JSONs
│   └── reports/             # Evaluation, quarantine, shortcut, error-analysis, and audit reports
├── scripts/                 # benchmark_cpu.py, run_local_training.py, evaluate_all.py, predict_image.py, export_cpu_model.py
├── src/
│   ├── api/                 # FastAPI app, schemas, routes, thread-safe BoneGuardPipeline
│   ├── classification/      # Classifier backbones, training, evaluation, prediction, fusion, ROI, ensemble
│   ├── data/                # Ingestion, preprocessing, LabelMe annotations, duplicate/series splitting, quarantine audit
│   ├── detection/           # YOLO data prep, training wrapper, predictor
│   ├── evaluation/          # Metrics, plots, Pydantic-validated JSON/MD/PDF reporting
│   ├── explainability/      # Multi-backbone Grad-CAM
│   ├── mura/                # Stanford MURA binary/SSL auxiliary pretraining
│   ├── phase2/              # Phase A-G optimization, calibration, localization, segmentation audit
│   ├── reliability/         # Temperature scaling & validation calibration helpers
│   ├── segmentation/        # Synchronized image-mask dataset, U-Net models, trainer, predictor
│   └── utils/               # Device detection, logging, reproducibility, ResourceMonitor
├── tests/                   # 70 automated unit, integration, reliability, MURA, and API tests
├── run_local_training.bat   # Windows CPU training launcher
└── run_local_inference.bat  # Windows single-image inference launcher
```

See [`docs/architecture.md`](docs/architecture.md) for architecture details and [`docs/LOCAL_CPU_GUIDE.md`](docs/LOCAL_CPU_GUIDE.md) for low-RAM CPU execution.

---

## 3. Dataset Citation, Quarantine & Local Placement

BoneGuard AI uses the **BTXRD** (Bone Tumor X-Ray Radiograph) public dataset:

- **Source / DOI**: [`https://doi.org/10.6084/m9.figshare.27865398`](https://doi.org/10.6084/m9.figshare.27865398)
- **Raw Scale**: `3,746` radiographs (`2,895` grayscale `L`, `851` RGB), `37` columns in `dataset.xlsx`, `1,867` LabelMe JSONs (`2,324` rectangles, `2,318` polygons) across `9` tumor subtypes and `3` centers (`Normal = 1,879`, `Benign = 1,525`, `Malignant = 342`).
- **Quarantine & Active Splits**: `4` exact-byte duplicate radiographs with conflicting upstream labels in `dataset.xlsx` (`IMG000591.jpeg`, `IMG003456.jpeg`, `IMG000707.jpeg`, `IMG003346.jpeg`) are preserved untouched in `data/raw/` and quarantined in [`data/splits/quarantined_samples.csv`](data/splits/quarantined_samples.csv). All active splits (`train = 2,620`, `val = 561`, `test = 561`; total `3,742`) and `data/processed/detection/` (`3,742` files) exclude them with `verified_zero_leakage = true`.

Place downloaded raw files under `data/raw/` (git-ignored, read-only):

```text
data/
└── raw/
    ├── dataset.xlsx        # 3,746 rows, 37 columns
    ├── images/             # 3,746 radiographs (.jpeg / .jpg)
    └── Annotations/        # 1,867 LabelMe JSON files
```

> **Patient-ID Limitation**: BTXRD has no explicit `patient_id` column. [`src/data/splitting.py`](src/data/splitting.py) enforces `duplicate_and_series` grouping (SHA-256 + perceptual dHash + contiguous demographic/region series), which guarantees duplicate/series separation—**not** verified patient-level independence.

See [`docs/dataset.md`](docs/dataset.md) and [`outputs/reports/quarantine_enforcement_report.json`](outputs/reports/quarantine_enforcement_report.json).

---

## 4. Installation

Tested with **Python 3.13.9** on Windows (`CPU-only` PyTorch `2.15.0+cpu`):

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

> **Optional Packages**: [`requirements.txt`](requirements.txt) pins all core packages (`torch==2.15.0`, `torchvision==0.29.2`, `opencv-python-headless==5.1.0.95`, `fastapi==0.165.0`, `scikit-learn==1.7.2`, etc.). `timm`, `albumentations`, `ultralytics`, and `segmentation-models-pytorch` are optional; built-in PIL, `torchvision`, and `PurePyTorchUNet` fallbacks allow full classification, localization, segmentation, Grad-CAM, and FastAPI operation without them.

### Docker Container

```bash
docker build -t boneguard-ai .
docker run --rm -p 8000:8000 --env-file .env boneguard-ai
```

---

## 5. Environment Setup

Copy [`.env.example`](.env.example) to `.env` if you want to customize runtime paths or thresholds:

```bash
cp .env.example .env
```

---

## 6. Local CPU & Full Pipeline Commands

### Windows One-Click Launchers

```bat
run_local_training.bat
run_local_inference.bat data\raw\images\IMG000013.jpeg
```

### Step-by-Step Python Commands (Low-RAM CPU Profile)

```powershell
# 1. Benchmark CPU & RAM
.venv\Scripts\python.exe scripts/benchmark_cpu.py

# 2. Dataset inspection & quarantine-enforced splitting
.venv\Scripts\python.exe -m src.data.inspect_dataset --raw-dir data/raw --reports-dir outputs/reports --figures-dir outputs/figures
.venv\Scripts\python.exe -m src.data.splitting --raw-dir data/raw --splits-dir data/splits --group-strategy duplicate_and_series --seed 42
.venv\Scripts\python.exe -m src.data.quarantine_audit

# 3. Sequential local CPU classification + segmentation (with --resume auto & 85% RAM guard)
.venv\Scripts\python.exe scripts/run_local_training.py --profile low_ram_cpu --task classification --resume auto
.venv\Scripts\python.exe scripts/run_local_training.py --profile low_ram_cpu --task segmentation --resume auto

# 4. TorchScript CPU export & latency benchmark
.venv\Scripts\python.exe scripts/export_cpu_model.py

# 5. Optional Stanford MURA auxiliary pretraining (requires AIMI registration; see docs/mura_integration.md)
.venv\Scripts\python.exe -m src.mura.pretrain --config configs/mura_pretrain.yaml --mode supervised --backbone densenet121 --export-backbone models/mura_backbone.pth
```

---

## 7. Evaluation & Verification Commands

```powershell
# Evaluate local models on validation or locked test split
.venv\Scripts\python.exe scripts/evaluate_all.py --split validation
.venv\Scripts\python.exe scripts/evaluate_all.py --split test --final

# Run complete automated test suite (70 tests)
.venv\Scripts\python.exe -m pytest -v
```

---

## 8. Inference Commands & FastAPI Service

### Single-Image CLI Inference

```powershell
# Full-image analysis with Grad-CAM & segmentation
.venv\Scripts\python.exe scripts/predict_image.py --image "data\raw\images\IMG000013.jpeg" --gradcam

# Optional user-provided ROI crop (x1,y1,x2,y2)
.venv\Scripts\python.exe scripts/predict_image.py --image "data\raw\images\IMG000013.jpeg" --roi "200,300,900,1100" --gradcam
```

### FastAPI Service

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`.

---

## 9. API Usage Examples

The API exposes 6 endpoints (see [`docs/api.md`](docs/api.md)):

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health (`ok` / `degraded`), device, loaded model flags |
| `GET` | `/models/info` | Model versions, supported (`xray`) & rejected (`mri`, `ct`) modalities |
| `POST` | `/predict/classification` | 3-class prediction, probabilities, `uncertainty`, `ood`, optional `roi_box` & `metadata_json` |
| `POST` | `/predict/detection` | Bounding-box lesion detection (`HTTP 503` when `models/best_detector.pt` is absent) |
| `POST` | `/predict/segmentation` | Tumor segmentation mask stats & overlay artifact paths |
| `POST` | `/predict/full-analysis` | Unified Classification + Detection + Segmentation + Grad-CAM + optional `export_pdf` |

```bash
curl -s -X POST "http://localhost:8000/predict/full-analysis" \
  -F "file=@data/raw/images/IMG000013.jpeg" \
  -F "modality=xray" \
  -F "gradcam_alpha=0.4" \
  -F "export_pdf=true"
```

---

## 10. Measured Results & Phase 1–2 Summary

All metrics below were measured locally on CPU (`test.csv`, `n = 561`: `281` Normal, `229` Benign, `51` Malignant). **No metrics are fabricated.**

### 10.1 Held-Out Test Evaluation (`n = 561`)

| Model / Mode | Input Mode | Acc | Bal. Acc | Macro F1 | Macro AUROC | Macro PR-AUC | Mal. Sens | Mal. Prec | Mal. FN | Mal→Norm | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Phase 1 `E6`** (`EfficientNet-B0 + clinical_11d`, `T=1.10`) | `REAL_FULL_IMAGE` | 0.6702 | 0.6453 | 0.6071 | 0.8420 | 0.6972 | 0.6078 | 0.3483 | 20 | 6 | 0.0566 |
| **Phase 2 `F3_img_demographics`** (raw, OvR `t=0.50`) | `REAL_FULL_IMAGE` | 0.6791 | **0.6868** | 0.6403 | 0.8363 | 0.7019 | 0.7255 | 0.4253 | 14 | 8 | 0.0471 |
| **Phase 2 `F2_img_age`** (`t=0.40`, `guard=0.50`) *[Exp. Review]* | `REAL_FULL_IMAGE` | 0.6542 | 0.6854 | 0.6135 | 0.8382 | 0.7060 | **0.7843** | 0.3509 | **11** | **3** | 0.0419 |
| **Phase 2 `B4d_focal`** (`T=0.761`, OvR `t=0.25`) | `REAL_FULL_IMAGE` | 0.6845 | 0.6810 | **0.6421** | 0.8391 | 0.6819 | 0.6863 | **0.4268** | 16 | 6 | 0.0663 |
| **Phase 2 `D2_dual_full_pred_roi_160`** (`SpatialTumorLocalizer`) | `DUAL_FULL_PLUS_PREDICTED_ROI` | 0.6667 | 0.6491 | 0.6226 | 0.8260 | **0.7088** | 0.6078 | 0.4247 | 20 | 6 | **0.0361** |
| **Oracle ROI Reference (`E3b`)** *(upper bound, GT boxes)* | `ORACLE_ROI — GROUND_TRUTH` | 0.9234 | 0.8527 | 0.8540 | 0.9691 | 0.8959 | 0.6667 | 0.6800 | 17 | 0 | 0.0517 |

### 10.2 Segmentation, Detection & CPU Export Status
- **Segmentation**: Phase 1 `PurePyTorchUNet` (`128×128`, 3 epochs) achieved `0.1049` tumor-only test Dice (`219/281` normal FPs on val); Phase 2 `GroupNormUNet(bc=8)` (`160×160`, 5 epochs) eliminated normal FPs at `0.50` (`normal_spec=1.0000`) but collapsed on tumor pixels (`0.0000` Dice @ `0.50`, `0.0836` @ `0.40`). **Not clinical-grade.**
- **YOLOv8 Detection**: `NOT_TRAINED` (`ultralytics` absent & multi-epoch YOLOv8 impractical on 2-core CPU). `SpatialTumorLocalizer` (`19.07 ms/img`) was trained and evaluated for Phase D predicted-ROI experiments.
- **CPU Inference Latency**: `models/best_classifier.pth` batch-1 eager latency `63.08 ms`; TorchScript CPU export `46.92 ms` (`max_abs_diff=0.0`).
- **Automated Tests**: `.venv\Scripts\python.exe -m pytest -q` → **`70 passed, 1 warning`** (`StarletteDeprecationWarning` on `httpx`).

See [`docs/PHASE2_OPTIMIZATION_RESULTS.md`](docs/PHASE2_OPTIMIZATION_RESULTS.md), [`docs/PHASE2_ERROR_ANALYSIS.md`](docs/PHASE2_ERROR_ANALYSIS.md), and [`docs/PHASE2_ROI_LOCALIZATION.md`](docs/PHASE2_ROI_LOCALIZATION.md).

---

## 11. Limitations & Safety Constraints

1. **No Clinical Validation**: Research prototype only; not cleared for clinical diagnosis or treatment decisions.
2. **Class & Center Imbalance**: Malignant cases make up `9.13%` (`342 / 3,746`) of BTXRD, and `78.4%` originate from Center `1`.
3. **No True Patient IDs**: Splits prevent duplicate/perceptual-hash/series leakage, not verified patient-level independence.
4. **X-Ray Only**: MRI and CT inputs are explicitly rejected (`HTTP 422 unsupported_modality`).
5. **Localization & Segmentation Limits**: Closing the gap between full-image (`~0.68` Acc) and Oracle-ROI (`0.9234` Acc) requires higher-resolution lesion detection beyond this 8 GB CPU host's memory budget.

---

## 12. Future MRI / CT Extension Roadmap

MRI and CT capabilities are **`not_implemented / unvalidated`**. Future work requires decoupled modality modules (`src/modalities/mri/`, `src/modalities/ct/`), volumetric DICOM/NIfTI ingestion, and dedicated multi-center MRI/CT cohorts.

---

## 13. License, Citation & Documentation Index

If you use the BTXRD dataset, cite Figshare DOI [`10.6084/m9.figshare.27865398`](https://doi.org/10.6084/m9.figshare.27865398) and respect original licensing and patient-privacy terms.

### Documentation Index

- [`docs/LOCAL_CPU_GUIDE.md`](docs/LOCAL_CPU_GUIDE.md) — Low-RAM CPU setup, thread pinning, and RAM monitor guide
- [`docs/LOCAL_TRAINING_RESULTS.md`](docs/LOCAL_TRAINING_RESULTS.md) — Phase 1 sequential CPU experiments (`E1`–`E7`) and test results
- [`docs/PHASE2_ERROR_ANALYSIS.md`](docs/PHASE2_ERROR_ANALYSIS.md) — Phase A validation error, subgroup, and Grad-CAM audit
- [`docs/PHASE2_OPTIMIZATION_RESULTS.md`](docs/PHASE2_OPTIMIZATION_RESULTS.md) — Phase B–G optimization, calibration, fairness, and held-out test results
- [`docs/PHASE2_ROI_LOCALIZATION.md`](docs/PHASE2_ROI_LOCALIZATION.md) — Phase D annotation audit and `SpatialTumorLocalizer` vs Oracle-ROI results
- [`docs/RESEARCH_BENCHMARK.md`](docs/RESEARCH_BENCHMARK.md) — Comparison with BTXRD literature benchmark
- [`docs/architecture.md`](docs/architecture.md) — System design & MRI/CT roadmap
- [`docs/dataset.md`](docs/dataset.md) — BTXRD schema, duplicates, and split rules
- [`docs/model_card.md`](docs/model_card.md) — Intended use, limitations, and clinical safety disclaimers
- [`docs/api.md`](docs/api.md) — FastAPI endpoints, schemas, and client examples
- [`docs/mura_integration.md`](docs/mura_integration.md) — Stanford MURA registration and auxiliary pretraining guide
- [`docs/full_system_test_report.md`](docs/full_system_test_report.md) — System reliability & automated testing report
