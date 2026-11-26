# BoneGuard AI — Full System Reliability & Verification Report

> **Clinical & Scope Disclaimer:** BoneGuard AI is a **research and engineering prototype** for musculoskeletal X-ray radiograph analysis. Full-dataset GPU model training has **not** been executed on this 2-core CPU host (`models/` contains zero trained checkpoints, and full model test accuracy/mAP/Dice metrics remain **`not_measured`**). It is **not** a clinical diagnostic device.

This report consolidates:
1. The raw BTXRD dataset & Stanford MURA presence audit ([`outputs/reports/btxrd_dataset_audit.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/btxrd_dataset_audit.json)),
2. The Phase 5 System Reliability Audit (Domains **A–F** — pre-Wave-1 baseline vs post-Wave-1 resolved status),
3. The final Phase 6 automated test suite results (`.venv\Scripts\python.exe -m pytest -v`), and
4. Explicitly remaining unmeasured capabilities, limitations, and operational risks.

---

## 1. Executive Summary

| Verification Dimension | Status | Grounded Evidence |
| :--- | :--- | :--- |
| **A. Data Integrity, Audit & Zero-Leakage Splits** | **PASS** (BTXRD) / **Gated** (MURA absent) | `3,746` valid BTXRD images (`0` invalid/corrupt, `0` label mismatches, `verified_zero_leakage=true` across `1,801` groups); `0` MURA files bundled (`MURADataMissingError` verified) |
| **B. Training Reliability (GPU/CPU, OOM, `--resume`)** | **PASS** (Code & Recovery Verified) | OOM batch-size halving + per-epoch `last_*.pth` + `--resume` verified across Classification, Segmentation, Detection (mocked YOLO), and MURA |
| **C. Inference, Uncertainty, OOD & Grad-CAM** | **PASS** (Logic & Smoke Verified) | Honest `unavailable` checks, `uncertainty` (`entropy`, `top2_margin`, `needs_review`), color/intensity `ood` screening, 5-backbone Grad-CAM |
| **D. FastAPI Concurrency, Validation & Error Handling** | **PASS** | `400`/`413`/`422`/`503`/`500` `ErrorResponse` contracts, `anyio.to_thread.run_sync`, per-component `threading.Lock`, `4/4` concurrent `/predict/full-analysis?export_pdf=true` |
| **E. Reporting (JSON Schema, MD, PDF)** | **PASS** | Pydantic v2 `EvaluationReportSchema`, `malignant_false_positives`/`false_negatives`, real `save_pdf_report()` (`%PDF-`) |
| **F. Deployment & Automated Test Suite** | **PASS (`48/48`)** / **Partial Env & Empty `models/`** | **`48 passed, 0 failed, 0 skipped, 1 warning in 98.19s`** (`pytest`); `4` optional PyPI packages & full GPU `models/` weights remain pending |

---

## 2. Dataset & External Data Audit (`btxrd_dataset_audit.json`)

Audited across `data/raw/` and `data/splits/` (`outputs/reports/btxrd_dataset_audit.json`):

- **BTXRD Raw Integrity**: `3,746` rows in `dataset.xlsx` matching `3,746` valid images on disk (`0` missing/orphan/invalid; `2,895` grayscale `L`, `851` RGB).
- **Labels & Subtypes**: `Normal = 1,879`, `Benign = 1,525`, `Malignant = 342` across `9` subtypes (`osteochondroma: 754`, `osteosarcoma: 297`, `multiple osteochondromas: 263`, `simple bone cyst: 206`, `other bt: 115`, `giant cell tumor: 93`, `synovial osteochondroma: 51`, `other mt: 45`, `osteofibroma: 44`; `IMG001276.jpeg` carries `2` benign flags).
- **Annotations**: `1,867` LabelMe JSONs, `2,324` non-zero-area rectangles, `2,318` non-empty polygon masks, `0` tumor-vs-annotation presence mismatches, `0` `dataset.xlsx`-vs-JSON label mismatches, `0` warnings.
- **Metadata & Patient ID Absence**: `patient_or_case_id_columns_present = []` (no explicit patient/case ID); `center` (`1: 2938`, `2: 549`, `3: 259`), `3` region flags (`lower limb: 2406`, `upper limb: 1124`, `pelvis: 216`), `15` anatomical site flags, `3` views (`frontal: 2181`, `lateral: 1269`, `oblique: 296`).
- **Duplicates & Zero-Leakage Splits**: `21` exact SHA-256 pairs (including `2` raw BTXRD label-conflicting exact pairs: `IMG000591.jpeg`/`IMG003456.jpeg` and `IMG000707.jpeg`/`IMG003346.jpeg` grouped together) + `16` near-pHash pairs (`Hamming <= 4`). `train.csv` (`2,622`), `val.csv` (`562`), `test.csv` (`562`) passed `splits_integrity_ok=true` and `verified_zero_leakage=true` (`0` cross-split overlap).
- **Stanford MURA Check**: `mura_present = false` (`0` MURA files in `data/`). Access requires registration & Research Use Agreement at [`https://aimi.stanford.edu/datasets/mura-msk-xrays`](https://aimi.stanford.edu/datasets/mura-msk-xrays).

---

## 3. System Reliability Audit Matrix (Domains A–F: Baseline vs Resolved)

The initial read-only audit (`#90`) identified reliability gaps in training recovery, inference uncertainty/OOD, API concurrency/query validation, and PDF reporting. Each was implemented in Wave 1 (`#96–#101`) and verified in Phase 6 (`#103`):

| Domain | Baseline Audit (`#90`) | Remediation Implemented (Wave 1) | Post-Fix Verification |
| :--- | :--- | :--- | :--- |
| **A. Data** | **PASS** (BTXRD), **GAP** (no MURA) | Added `configs/mura_pretrain.yaml` & `src/mura/` (`dataset.py`, `pretrain.py`, `evaluate.py`) with strict binary `Normal=0/Abnormal=1` isolation & `MURADataMissingError` (`exit 2`) | Synthetic `tmp_path` MURA tests pass (`3/3` in `test_mura.py`); real MURA remains absent externally |
| **B. Training** | **PARTIAL** (missing `--resume`; seg/det lacked OOM batch halving) | Added `last_classifier.pth`, `last_segmenter.pth`, `last_mura_pretrained.pth`, YOLO `resume` + `--resume` across all 4 trainers; added OOM batch-halving in `segmentation/train.py` & `detection/train.py`; added `effective_num`, `box_crop`, `MetadataFusionClassifier`, `calibrate_thresholds` | `--resume` & mocked OOM batch-halving (`seg` `4->2`, `det` `8->4`) pass in `test_phase6_reliability.py` |
| **C. Inference** | **PARTIAL** (no uncertainty or visual OOD screening) | `ClassificationPredictor` computes `uncertainty` (`predictive_entropy`, `normalized_entropy`, `top2_margin`, `needs_review`) & `ood` (`ood_score`, `is_ood_suspected`); added `efficientnet_v2_s`, `densenet121`, `ensemble_predict`, `load_mura_backbone` | Real held-out BTXRD `test.csv` (`Normal`/`Benign`/`Malignant`), 5-backbone Grad-CAM, uncertainty & color-vs-gray OOD pass |
| **D. API** | **PARTIAL** (missing global 500 handler, numeric query catch, thread/GradCAM locks, off-loop execution) | Added global `@app.exception_handler(Exception)` (`500 ErrorResponse`), `_parse_float_param` / `_parse_bool_param` (`422 invalid_query_parameter`), `anyio.to_thread.run_sync`, per-component `threading.Lock` guards, surfaced `uncertainty`/`ood` & `export_pdf` | `9/9` `test_api.py` + `4/4` concurrent `/predict/full-analysis?export_pdf=true` (`ThreadPoolExecutor`) pass |
| **E. Reporting** | **PARTIAL** (no PDF generator; unvalidated report dict) | Added Pydantic v2 `EvaluationReportSchema` (`save_evaluation_report`), explicit per-class `false_positives`/`false_negatives`, and `save_pdf_report()` via `PdfPages` | `%PDF-` headers, schema rejection on invalid status, and evaluation/full-analysis PDFs verified |
| **F. Deployment** | **PARTIAL** (`opencv` pinned, `4` vision deps pending, `models/` empty) | `requirements.txt` pins `19` core packages (`cv2==5.1.0.95`); PIL/`torchvision`/`PurePyTorchUNet` fallbacks active | Full `48/48` pytest pass; optional `4` PyPI deps & full GPU weights in `models/` remain pending |

---

## 4. Phase 6 Automated Test Suite Results (`pytest`)

- **Command**: `.venv\Scripts\python.exe -m pytest -v`
- **Outcome**: **`48 passed, 0 failed, 0 skipped, 1 warning in 98.19s (0:01:38)`** (exit code `0`)
  *(Single warning: `StarletteDeprecationWarning` on `httpx` inside `fastapi/testclient.py`.)*

| Test File | Passed | Coverage Summary |
| :--- | ---: | :--- |
| [`tests/test_api.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_api.py) | 9 | `/health`, `/models/info`, `/predict/{classification,detection,segmentation,full-analysis}`, `503 unavailable`, `422 unsupported_modality`, `400/422` bad uploads, `ok` & `partial` flows |
| [`tests/test_data_and_preprocessing.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_data_and_preprocessing.py) | 6 | `validate_image`, `load_image_rgb` (`L`/`RGB`/`RGBA`/`I;16`/bytes), `ResizeTransformMeta`, LabelMe polygon/bbox/mask math, SHA-256 & dHash duplicate checks, `verify_zero_leakage`, DataLoaders |
| [`tests/test_evaluation_controlled.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_evaluation_controlled.py) | 2 | Hand-derived mathematical equality checks (`accuracy=0.5`, `macro_f1=47/90`, continuous `softmax` AUROC/PR-AUC differentiation, asymmetric `[Normal, Benign, Malignant]` CM ordering) |
| [`tests/test_models_and_xai.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_models_and_xai.py) | 14 | All 5 backbones (`efficientnet_b0`, `efficientnet_v2_s`, `resnet50`, `convnext_tiny`, `densenet121`) + Grad-CAM, U-Net (`PurePyTorchUNet` + `build_segmentation_model`), unavailable/loaded predictors, `compute_hd95`, plots & reports |
| [`tests/test_mura.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_mura.py) | 3 | MURA binary (`Normal=0`/`Abnormal=1`) + non-BTXRD isolation, `MURADataMissingError` / CLI exit `2`, supervised & SimCLR SSL training, `--resume`, study-level eval, `--export-backbone` -> `BoneTumorClassifier` & `MetadataFusionClassifier` |
| [`tests/test_phase6_reliability.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_phase6_reliability.py) | 13 | Real held-out BTXRD `test.csv` (`Normal`/`Benign`/`Malignant`) inference + Grad-CAM + Segmentation, `effective_num`, `MetadataEncoder` (33-dim) & `MetadataFusionClassifier`, `box_crop`, `calibrate_thresholds`, `ensemble_predict`, cls/seg `--resume`, mocked OOM batch halving (`seg` & `det`), `uncertainty` & color-vs-gray `ood`, `save_pdf_report`, `EvaluationReportSchema` rejection, `422` bad query params, 1x1 tiny image & invalid backbone negative tests, `ThreadPoolExecutor(max_workers=4)` concurrent PDF full-analysis |
| [`tests/test_smoke_pipeline.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_smoke_pipeline.py) | 1 | Full synthetic end-to-end raw -> splits -> YOLO prep -> train/reload -> Grad-CAM -> evaluation -> FastAPI `/predict/full-analysis` |

---

## 5. What Is Measured vs Unmeasured, Limitations & Remaining Risks

### Strictly Unmeasured (`not_measured` / `not_implemented`)
1. **Full-Dataset BTXRD Classification, Detection & Segmentation Test Performance (`not_measured`)**: On the local `Intel(R) Core(TM) i5-6300U` 2-core CPU (`7.89 GiB` RAM, no CUDA GPU), full 25–30 epoch training is computationally prohibitive and `models/` contains zero production checkpoints.
2. **Real Stanford MURA Pretraining & Transfer Gain (`not_measured`)**: `data/raw/mura/` is empty locally pending Stanford AIMI registration; all MURA tests ran against synthetic `tmp_path` fixtures.
3. **Live Ultralytics YOLOv8 `.pt` Training/Inference (`not_measured`)**: `ultralytics`, `timm`, `albumentations`, and `segmentation-models-pytorch` are not installed in `.venv`; YOLO OOM/`--resume` and `DetectionPredictor` output formatting were verified via mocked `YOLO` / `StubDetectionPredictor`.
4. **MRI & CT Modality Support (`not_implemented / unvalidated`)**: Blocked cleanly with HTTP `422 unsupported_modality`.

### Known Limitations & Remaining Operational Risks
- **No Patient ID in BTXRD**: Splitting relies on hash + heuristic contiguous-series clustering (`duplicate_and_series`); absolute zero same-patient separation across distinct dates cannot be mathematically proven without upstream hospital `PatientID`s.
- **Extreme Class & Center Skew**: Only `9.13%` (`342 / 3,746`) of BTXRD radiographs are `Malignant`, and `78.43%` (`2,938 / 3,746`) originate from Center `1`.
- **Heuristic OOD Scope**: Lightweight color-saturation / intensity OOD screening flags obvious non-radiograph RGB photos, not subtle non-orthopedic grayscale radiographs (e.g., chest X-rays).
- **Single-Process Threading Model**: `BoneGuardPipeline` ensures thread safety inside a single FastAPI worker via `threading.Lock`, which serializes concurrent GPU/CPU forward passes; high-throughput production deployments should run GPU batching or multi-worker replicas behind a load balancer.
