# BoneGuard AI — Experiments, Root-Cause Diagnostics & Evaluation Status

> **Research Prototype Disclaimer:** BoneGuard AI is a research and engineering prototype for musculoskeletal radiograph (X-ray) analysis. It is **not** a clinical diagnostic device, has **not** undergone prospective clinical trials or regulatory clearance, and **must not** be used to make autonomous clinical decisions.

This document summarizes the measured data-pipeline experiments, configured training hyperparameters, hardware timing benchmarks, the classification failure root-cause investigation & fixes (Phases 1–4), bounded smoke-run diagnostics, and the official evaluation report ([`outputs/reports/evaluation_report.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/evaluation_report.json), [`outputs/reports/evaluation_report.md`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/evaluation_report.md)).

Per project engineering integrity rules, **measured full-pipeline metrics**, **bounded non-converged smoke-run diagnostics**, **illustrative visual artifacts**, and **not-measured / unvalidated capabilities** are strictly separated. Full-dataset trained model performance metrics remain **`not_measured`** (`models/` contains zero checkpoints).

---

## 1. Execution Status Summary

| Component / Capability | Status | Grounded Source / Evidence |
| :--- | :--- | :--- |
| **BTXRD Dataset Audit & Integrity Check** | **Measured** | [`outputs/reports/dataset_inspection.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/dataset_inspection.json) |
| **Leak-Free Dataset Splitting (`seed=42`)** | **Measured** (`verified_zero_leakage=true`) | [`data/splits/split_summary.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/data/splits/split_summary.json) |
| **YOLOv8 Detection Dataset Preparation** | **Measured** | [`outputs/reports/detection_data_summary.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/detection_data_summary.json) |
| **CPU Timing & Pre-Resized Cache Benchmarks** | **Measured** | [`outputs/reports/evaluation_report.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/evaluation_report.json) & `#84` |
| **Automated Unit, MURA, Reliability & API Tests** | **Measured** (`48 passed, 0 failed, 0 skipped, 1 warning in 98.19s`) | `.venv\Scripts\python.exe -m pytest -v` & [`docs/full_system_test_report.md`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/docs/full_system_test_report.md) |
| **BTXRD Full Dataset & MURA Audit** | **Measured** (`3,746` valid BTXRD / `0` MURA files) | [`outputs/reports/btxrd_dataset_audit.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/btxrd_dataset_audit.json) |
| **Bounded Smoke Runs (`outputs/smoke_runs/`)** | **Measured (non-converged smoke tests only)** | [`outputs/smoke_runs/classification/diagnostics/diagnostics.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/smoke_runs/classification/diagnostics/diagnostics.json), `outputs/smoke_runs/segmentation/`, `outputs/smoke_runs/api/` |
| **Full-Dataset 3-Class Classification Evaluation** | **`not_measured`** | Hardware-limited 2-core CPU; `models/` empty; use [`notebooks/02_colab_gpu_training.ipynb`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/notebooks/02_colab_gpu_training.ipynb) on GPU |
| **Stanford MURA Pretraining & Transfer Evaluation** | **`not_measured`** | `mura_present: false` (`data/raw/mura/` absent pending AIMI registration); use [`notebooks/03_mura_auxiliary_pretraining.ipynb`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/notebooks/03_mura_auxiliary_pretraining.ipynb) |
| **Full-Dataset Tumor Detection Evaluation** | **`not_measured`** | Hardware-limited 2-core CPU + `ultralytics` pending throttled PyPI download |
| **Full-Dataset Tumor Segmentation Evaluation** | **`not_measured`** | Hardware-limited 2-core CPU; `models/` empty |
| **MRI & CT Bone Tumor Analysis** | **`not_implemented / unvalidated`** | Explicitly rejected with HTTP 422 (`unsupported_modality`) |
| **Prospective Clinical / Multi-Center Validation** | **`unvalidated`** | Research prototype only |

---

## 2. Hardware & Reproducible Environment

All measured inspections, splits, benchmarks, smoke tests, and pytest runs executed in `.venv` (`Python 3.13.9`, `include-system-site-packages = true`):

- **CPU**: `Intel(R) Core(TM) i5-6300U CPU @ 2.40GHz` (`2` physical cores / `4` logical processors)
- **System RAM**: `7.89 GiB`
- **GPU / Accelerator**: `Intel(R) HD Graphics 520` (`1.00 GiB` AdapterRAM); no CUDA GPU / no `nvidia-smi` -> CPU-only PyTorch (`torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`), AMP automatically disabled via [`src/utils/device.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/src/utils/device.py).
- **Verified Installed Stack (`19` pinned packages)**: `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `opencv-python-headless==5.1.0.95` (`cv2 5.1.0`), `numpy==2.5.4`, `pillow==13.0.0`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.7.2`, `matplotlib==3.10.6`, `seaborn==0.13.2`, `openpyxl==3.1.5`, `PyYAML==6.0.4`, `psutil==7.2.2`, `fastapi==0.165.0`, `uvicorn==0.54.0`, `pydantic==2.14.4`, `python-multipart==0.0.34`, `httpx==0.28.1`, `pytest==9.2.0`.
- **Optional / Pending Vision Packages**: `timm>=1.0.0`, `albumentations>=2.0.0`, `ultralytics>=8.3.0`, `segmentation-models-pytorch>=0.4.0` (awaiting PyPI installation). Pretrained `torchvision` `efficientnet_b0` (`IMAGENET1K_V1`, `21,444,401` B) downloaded & cached cleanly at `C:\Users\Hassan\.cache\torch\hub\checkpoints\efficientnet_b0_rwightman-7f5810bc.pth` (`30.47s`).

---

## 3. Measured Data Pipeline & Splitting Results

### 3.1 Raw BTXRD Inspection
Measured by `python -m src.data.inspect_dataset`:
- **Total rows / images / LabelMe JSONs**: `3,746` / `3,746` / `1,867` (`0` missing, `0` orphan, `0` invalid images)
- **3-Class Distribution**: `Normal = 1,879`, `Benign = 1,525`, `Malignant = 342`
- **Image Modes & Sizes**: `2,895` grayscale (`L`), `851` RGB; width median `1,612 px` (max `3,594 px`), height median `2,256 px` (max `4,881 px`)
- **Annotations**: `2,324` rectangles and `2,318` polygons (`0` validation warnings)
- **Duplicates Identified**: `21` exact SHA-256 pairs + `16` near-duplicate perceptual dHash pairs (Hamming `<= 4`) = `37` pairs total

### 3.2 Leak-Free Splitting (`duplicate_and_series`, `seed=42`)
Measured by `python -m src.data.splitting`:
- **Unique Leakage Groups**: `1,801` (exact SHA-256, dHash `<= 4`, and contiguous study series heuristic due to the absence of `patient_id` in BTXRD)
- **Zero-Leakage Verification**: `group_overlap_count = 0`, `sha256_cross_split_count = 0`, `near_dhash_cross_split_count = 0`, `verified_zero_leakage = true`

| Split | Images | Fraction | Unique Groups | Annotated | Normal | Benign | Malignant | Centers (1 / 2 / 3) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Train** | 2,622 | 0.6999 | 1,259 | 1,306 | 1,316 | 1,066 | 240 | 2,056 / 384 / 182 |
| **Validation** | 562 | 0.1500 | 272 | 281 | 281 | 230 | 51 | 441 / 83 / 38 |
| **Test** | 562 | 0.1500 | 270 | 280 | 282 | 229 | 51 | 441 / 82 / 39 |
| **Total** | **3,746** | **1.0000** | **1,801** | **1,867** | **1,879** | **1,525** | **342** | **2,938 / 549 / 259** |

### 3.3 Detection Dataset Export (`superclass_2`)
Measured by `python -m src.detection.prepare_data` (`configs/detection.yaml`):
- **Class Mapping**: `0 = Benign`, `1 = Malignant` (`include_normal_negatives = true`)
- **Exported Images**: `3,746` hardlinked images (`1,867` tumor images with `2,324` boxes: `1,980` Benign / `344` Malignant; `1,879` empty normal label files; `0` skipped; `0` dimension mismatches; `0` polygon fallbacks)

---

## 4. Configured Training Specifications

| Task | Config File | Architecture / Model | Input Size | Key Hyperparameters | Loss / Selection Objective |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Classification** | [`configs/classification.yaml`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/configs/classification.yaml) | `efficientnet_b0`, `efficientnet_v2_s`, `densenet121`, `resnet50`, `convnext_tiny` (+ optional `MetadataFusionClassifier`, `--mura-backbone`) | `224x224` (`roi_mode: none \| box_crop`, `--cache-resized-dir`) | `epochs=25`, `batch_size=16`, `pretrained=true`, `freeze_backbone_epochs=2`, `AdamW` (`lr=3e-4`), Cosine, `--resume`, `tta=true`, `--calibrate-thresholds` | `weighted_ce` (`sqrt` \| `effective_num` \| `inverse`) or `focal`, `label_smoothing=0.05`, early stopping on `0.45*macro_f1 + 0.35*malignant_recall + 0.20*macro_auroc` |
| **Detection** | [`configs/detection.yaml`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/configs/detection.yaml) | YOLOv8 (`yolov8n.pt`, `superclass_2`) | `640` | `epochs=30`, `batch=8`, `patience=10`, `lr0=0.01`, `lrf=0.01`, `conf=0.25`, `iou=0.45` | Ultralytics box + cls + DFL loss; mAP@0.5 / mAP@0.5:0.95 |
| **Segmentation** | [`configs/segmentation.yaml`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/configs/segmentation.yaml) | U-Net (`resnet18` via `smp`, or `PurePyTorchUNet`) | `256x256` | `epochs=25`, `batch_size=8`, `grad_accum=2`, `AdamW` (`lr=5e-4`, `wd=1e-4`), Cosine (`min_lr=1e-6`), `patience=6` | `0.5 * Dice + 0.5 * BCE` (`threshold=0.5`); evaluated via Dice, IoU, Pixel P/R, Boundary HD95 |

---

## 5. Classification Root-Cause Investigation & Fixes (Phases 1–4)

During early verification, an initial 15-step `--no-pretrained` CPU smoke run collapsed to predicting `Malignant` for every validation sample (`accuracy=0.0907`, `macro_f1=0.0555`, `auroc_macro_ovr=0.5008`). An independent 12-point read-only audit (`#82`) + controlled synthetic-logits math verification (`#81`) + diagnostic instrumentation (`#84`) isolated the exact root cause and landed structural improvements:

### 5.1 Root Cause Identified
- **Confirmed NOT a label/index or evaluation bug**: `Normal=0, Benign=1, Malignant=2` mapping (`src/data/annotations.py`, `src/data/dataset.py`), loss `(logits, targets)`, `softmax`/`argmax` evaluation, and confusion matrix ordering (`labels=[0,1,2]`) all passed independent inspection and controlled mathematical tests (`tests/test_evaluation_controlled.py`).
- **Confirmed NOT double-weighting**: `use_weighted_sampler` was `false` in that run.
- **Actual Root Cause (`eval()` BatchNorm Collapse from Random Init + Aggressive Inverse Weights)**: Inspecting the smoke checkpoint on 29 real validation radiographs showed that with `--no-pretrained` and only `15` optimization steps, `efficientnet_b0` BatchNorm `running_mean` / `running_var` statistics remained uncalibrated in `eval()` mode, collapsing extracted features to a constant vector (`diff ~1.19e-7`) and constant logits (`[-0.1560, -0.1135, 0.2254]`, `std=[0.0, 0.0, 0.0]`), whose classifier bias was pushed toward `Malignant` by raw `inverse` class weights (`[0.3887, 0.4799, 2.1314]`, `5.48x` Malignant-to-Normal weight ratio).

### 5.2 Fixes & Accuracy / ROC-AUC Enhancements Landed
In [`configs/classification.yaml`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/configs/classification.yaml) and [`src/classification/`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/src/classification/train.py):
1. **Smoothed Class Weights & Label Smoothing**: Added `class_weight_mode: "sqrt"` (`[0.6737, 0.7486, 1.5777]` on `train.csv`) and `label_smoothing: 0.05`.
2. **Double-Imbalance Guard**: `train.py` disables loss `class_weights` with an explicit warning if `use_weighted_sampler=true` (unless `allow_double_weighting=true`).
3. **Two-Stage Transfer Learning**: Added `freeze_backbone_epochs: 2` (`head_warmup_lr=0.001`), followed by full fine-tuning with differential `backbone_lr_scale=0.25`.
4. **Horizontal-Flip Test-Time Augmentation (`tta: true`)**: Enabled in `evaluate.py` and `ClassificationPredictor`.
5. **Pre-Resized Image Cache (`--cache-resized-dir`)**: Eliminates repeated decoding of `1612x2256`–`3594x4881` JPEGs every epoch.
6. **Composite Early-Stopping Key Fix**: Fixed `_compute_monitor_score` to read `weights.get("macro_auroc", weights.get("auroc", 0.20))`.
7. **Automated Diagnostics**: `training_diagnostics.json` (verifying `max_param_delta > 0`), `diagnostics/diagnostics.json` (class/prediction distributions, per-class P/R/F1, `logits_stats`, `collapsed_to_single_class`, `collapsed_logits_warning`), `diagnostics/sample_predictions_grid.png`, and `classification_loss_curves.png`.

---

## 6. Measured CPU Timing Benchmarks & Bounded Smoke-Run Diagnostics

> **Important Scope Note:** All metrics in Section 6.2 below are from **bounded, intentionally non-converged CPU smoke tests** (`outputs/smoke_runs/`). They verify end-to-end training, diagnostics, and API serving mechanics—**they do NOT represent trained model performance (`not_measured`)**, and `models/` remains empty.

### 6.1 Measured CPU Timing Benchmarks (`i5-6300U`, `7.89 GiB` RAM, CPU-only)

| Pipeline / Setup | Measured Timing | Extrapolated Full Epoch (`2,622` train samples) |
| :--- | :--- | :--- |
| **Classification (`efficientnet_b0`, `bs=8`, PIL fallback)** | `224x224`: `~41s/step`; `384x384`: `~37s/step` | `~3.4–3.7 hours/epoch` (`~85–92h` for `25` epochs) |
| **Classification (`efficientnet_b0`, `224x224`, `bs=8`, `cv2 5.1.0`, raw JPEG)** | `15` train steps = `47.82s` (`3.19s/step`); `562` val = `73.30s` | `~18.7 min/epoch` (`~7.8h` for `25` epochs) |
| **Classification (`efficientnet_b0`, `224x224`, `bs=16`, `cv2`, raw JPEG)** | Frozen head: `3.225s/step`; Full: `7.027s/step` | Frozen `~9.6m/epoch`; Full `~20.1 min/epoch` |
| **Classification (`efficientnet_b0`, `224x224`, `bs=16`, `--cache-resized-dir` PNG)** | Frozen head: **`1.893s/step`**; Full: **`5.043s/step`** (cache build: `208` imgs in `23.14s` ≈ `~6.9 min` one-time for `3,746` imgs) | Frozen **`~5.7 min/epoch`**; Full **`~14.3 min/epoch`** |
| **Segmentation (`PurePyTorchUNet`, `256x256`, `bs=8`, PIL fallback)** | `4` batches (`32` samples) = `221.62s` | `~5.0 hours/epoch` |
| **Segmentation (`PurePyTorchUNet`, `128x128`, `bs=4`, `cv2 5.1.0`)** | `120` train + `120` val = `89.26s`; `120` val eval = `24.35s` | `~25 min/epoch` |
| **Detection (`YOLOv8n`)** | `not_measured` (`ultralytics` pending PyPI install) | `not_measured` |

### 6.2 Bounded Smoke-Run Diagnostics (`outputs/smoke_runs/`)

| Smoke Run | Configuration | Measured Val Metrics (Non-Converged) | Key Diagnostic Observations |
| :--- | :--- | :--- | :--- |
| **Classification Pre-Fix Smoke (`#71`)** | `efficientnet_b0`, `pretrained=False`, `224x224`, `bs=8`, `1` epoch × `15` steps, raw `inverse` weights | `n=562`: `acc=0.0907`, `macro_f1=0.0555`, `auroc=0.5008`, `pr_auc=0.3336` | **Collapsed** (`eval()` BN uncalibrated + raw inverse weights -> all `Malignant` predictions) |
| **Classification Post-Fix Smoke (`#84`)** | `efficientnet_b0`, `pretrained=True`, `224x224`, `bs=8`, `2` epochs (`freeze=1`) × `15` steps, `sqrt` weights, `label_smoothing=0.05`, `tta=True` | `n=562`: **`acc=0.5552`**, **`macro_f1=0.3492`**, **`auroc=0.6640`**, **`pr_auc=0.4510`**, `mal_sens=0.0` | **No collapse** (`weights_updated=true`, `max_param_delta=0.0010`, logit channel stds `[0.3373, 0.2504, 0.5589]`, preds `Normal: 456 / Benign: 106 / Malignant: 0`; only ~11 Malignant samples seen across 30 steps -> full GPU epochs required for Malignant recall) |
| **Segmentation Smoke (`#73`)** | `pure_pytorch_unet`, `128x128`, `bs=4`, `epochs=1`, `--subset 120`, `--val-subset 120` | `n=120` (all tumor-positive): `dice=0.0800`, `iou=0.0461`, `pixel_precision=0.0475`, `pixel_recall=0.6389`, `hd95=74.51 px` | End-to-end mask resize/restoration (`3320x3408`) verified on `IMG000013.jpeg` |
| **Live API Smoke (`#75`)** | `TestClient` w/ smoke cls + seg checkpoints, missing `best_detector.pt`, `IMG000013.jpeg` | `/health`: `200 ok`; `/predict/classification`: `200` (`431 ms`); `/predict/detection`: `503 unavailable`; `/predict/segmentation`: `200` (`3.09s`); `/predict/full-analysis`: `200 partial` (`8.61s`) | Saved all 5 PNGs (`gradcam_{original,heatmap,overlay}.png`, `segmentation_{mask,overlay}.png`) under `outputs/smoke_runs/api/` |

---

## 7. Automated Test Suite Verification

- **Command**: `.venv\Scripts\python.exe -m pytest -v`
- **Result**: **`48 passed, 0 failed, 0 skipped, 1 warning in 98.19s (0:01:38)`** (exit code `0`; only warning is `StarletteDeprecationWarning` on `httpx` in `fastapi/testclient.py`), across:
  - [`tests/test_data_and_preprocessing.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_data_and_preprocessing.py) (`6` tests)
  - [`tests/test_models_and_xai.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_models_and_xai.py) (`14` tests — all `5` classifier backbones + Grad-CAM + U-Net + reports)
  - [`tests/test_evaluation_controlled.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_evaluation_controlled.py) (`2` mathematical checks proving `compute_classification_metrics` computes exact Accuracy/Macro-F1/Malignant-Recall/confusion-matrix ordering and derives ROC-AUC/PR-AUC from continuous `softmax(logits)`)
  - [`tests/test_mura.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_mura.py) (`3` tests — binary-only MURA isolation, missing-data error, supervised/SSL `--resume`, study eval, backbone transfer)
  - [`tests/test_phase6_reliability.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_phase6_reliability.py) (`13` tests — held-out BTXRD `test.csv` inference, `effective_num`, `MetadataFusionClassifier`, `box_crop`, `calibrate_thresholds`, `ensemble_predict`, cls/seg `--resume`, mocked OOM halving, `uncertainty`/`ood`, `save_pdf_report`, `EvaluationReportSchema` validation, negative tests, and `ThreadPoolExecutor` concurrent PDF full-analysis)
  - [`tests/test_api.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_api.py) (`9` tests)
  - [`tests/test_smoke_pipeline.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/tests/test_smoke_pipeline.py) (`1` end-to-end synthetic test)
- *Scope note*: Because `ultralytics` is pending installation, live Ultralytics `.pt` weight loading was not exercised; `DetectionPredictor` formatting and YOLO OOM/`--resume` behavior were tested via mocked `ultralytics.YOLO` / `StubDetectionPredictor`. See [`docs/full_system_test_report.md`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/docs/full_system_test_report.md) for the complete system reliability matrix.

---

## 8. Illustrative Visual Artifacts (Non-Diagnostic)

- [`outputs/figures/class_distribution.png`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/figures/class_distribution.png) — BTXRD 3-class, subtype, anatomical region, and center distributions.
- [`outputs/figures/image_dimensions_distribution.png`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/figures/image_dimensions_distribution.png) — Radiograph width, height, and aspect-ratio distributions.
- [`outputs/figures/sample_grid.png`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/figures/sample_grid.png) — Sample BTXRD radiographs with ground-truth LabelMe overlays.
- [`outputs/figures/detection_gt_verification.png`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/figures/detection_gt_verification.png) — Exported YOLO `superclass_2` ground-truth box verification grid.
- Smoke diagnostics figures under `outputs/smoke_runs/classification/{figures,diagnostics}/` (`sample_predictions_grid.png`, `classification_loss_curves.png`, `classification_val_{confusion_matrix,roc_curves,pr_curves}.png`).

---

## 9. Running Full GPU Training & Evaluation

For full multi-epoch GPU training (`efficientnet_b0`, `resnet50`, `convnext_tiny`) on Google Colab, use [`notebooks/02_colab_gpu_training.ipynb`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/notebooks/02_colab_gpu_training.ipynb) or run:

```bash
# 1. Classification training & test evaluation with TTA + diagnostics
python -m src.classification.train --config configs/classification.yaml --cache-resized-dir outputs/cache_224
python -m src.classification.evaluate --config configs/classification.yaml --checkpoint models/best_classifier.pth --split test --tta --diagnostics-dir outputs/reports/diagnostics_test

# 2. Detection preparation & training
python -m src.detection.prepare_data --config configs/detection.yaml
python -m src.detection.train --config configs/detection.yaml

# 3. Segmentation training & test evaluation
python -m src.segmentation.train --config configs/segmentation.yaml

# 4. Aggregate official evaluation report
python -m src.evaluation.report --reports-dir outputs/reports --figures-dir outputs/figures --output-dir outputs/reports --basename evaluation_report
```
