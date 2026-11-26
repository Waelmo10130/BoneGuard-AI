# BoneGuard AI — System Architecture

BoneGuard AI is a modular, multi-task medical imaging decision-support prototype for **bone tumor analysis on plain radiographs (X-rays)** built around the **BTXRD** (Bone Tumor X-Ray Radiograph) dataset.

> **Research & Safety Notice**: BoneGuard AI is a research and engineering prototype. It is **not** a cleared clinical diagnostic device and must never be used for autonomous medical decision-making.

---

## 1. High-Level Modular Architecture

The codebase is organized as independent, composable Python packages under `src/` with YAML-driven configuration in `configs/`:

```text
configs/
  ├── classification.yaml       # 3-class classifier settings (5 backbones, CB/sqrt loss, fusion, ROI, resume)
  ├── detection.yaml            # YOLOv8 lesion detector settings (OOM retry & resume)
  ├── segmentation.yaml         # U-Net polygon segmentation settings (OOM retry & resume)
  └── mura_pretrain.yaml        # Optional Stanford MURA binary (Normal/Abnormal) auxiliary pretraining

src/
  ├── utils/                    # Cross-cutting infrastructure
  │   ├── device.py             # CPU/CUDA/MPS detection, VRAM/RAM inspection, AMP & batch helpers
  │   ├── logging.py            # Plain & JSON structured logging
  │   └── reproducibility.py    # Deterministic RNG seeding (Python, NumPy, PyTorch, DataLoader)
  ├── data/                     # Read-only raw data ingestion, validation, splitting
  │   ├── preprocessing.py      # Deterministic RGB loading, resize metadata, normalization
  │   ├── annotations.py        # BTXRD spreadsheet + LabelMe JSON parser & bbox/mask converters
  │   ├── splitting.py          # SHA-256 + dHash + clinical-series grouping & zero-leakage split
  │   ├── dataset.py            # PyTorch Dataset, class weights, WeightedRandomSampler, DataLoaders
  │   └── inspect_dataset.py    # Phase 1/2 EDA reports & figures CLI
  ├── mura/                     # Isolated Stanford MURA-v1.1 binary auxiliary pretraining
  │   ├── dataset.py            # MURADataset, manifest loader, MURADataMissingError
  │   ├── pretrain.py           # Supervised / SimCLR SSL pretraining, --resume, --export-backbone
  │   └── evaluate.py           # Study-level AUROC, accuracy, Cohen's kappa evaluation
  ├── classification/           # 3-class X-ray classification (Normal / Benign / Malignant)
  │   ├── model.py              # BoneTumorClassifier (5 backbones) + load_mura_backbone()
  │   ├── fusion.py             # MetadataEncoder (dim=33) + MetadataFusionClassifier
  │   ├── ensemble.py           # Multi-checkpoint ensemble_predict()
  │   ├── train.py              # Imbalance-aware loop, roi_mode, OOM recovery, last_classifier.pth --resume
  │   ├── evaluate.py           # Split eval, TTA, calibrate_thresholds, FP/FN & diagnostics
  │   └── predict.py            # ClassificationPredictor + TTA + predictive uncertainty + OOD check
  ├── detection/                # Lesion bounding-box localization (Ultralytics YOLOv8)
  │   ├── prepare_data.py       # Export leak-free splits + LabelMe boxes to YOLO format
  │   ├── train.py              # YOLOv8 training with OOM batch halving, --resume, val/test mAP
  │   └── predict.py            # DetectionPredictor + CLI
  ├── segmentation/             # Pixel-level tumor mask segmentation (U-Net)
  │   ├── dataset.py            # BTXRDSegmentationDataset with synchronized image-mask transforms
  │   ├── model.py              # smp.Unet (ResNet/EfficientNet encoders) + PurePyTorchUNet fallback
  │   ├── train.py              # Soft Dice + BCE, OOM batch halving, last_segmenter.pth --resume
  │   └── predict.py            # SegmentationPredictor + CLI
  ├── explainability/           # Post-hoc visual attribution
  │   └── gradcam.py            # GradCAM, 5-backbone target layer resolution, original/heatmap/overlay export
  ├── evaluation/               # Shared clinical/quantitative metrics & automated reporting
  │   ├── metrics.py            # Multi-class metrics (incl. malignant FP/FN) & HD95
  │   ├── plots.py              # Loss/F1, CM, ROC, PR, detection, segmentation, Grad-CAM grids
  │   └── report.py             # Pydantic EvaluationReportSchema, MD/JSON reports, save_pdf_report()
  └── api/                      # FastAPI serving & unified multi-model orchestrator
      ├── schemas.py            # Pydantic v2 contracts (incl. UncertaintyInfo, OODCheckInfo, pdf_report_path)
      ├── pipeline.py           # Thread-safe BoneGuardPipeline orchestrator, locks & modality guardrails
      ├── routes.py             # 6 endpoints + upload/param validation + anyio.to_thread.run_sync
      └── main.py               # FastAPI app factory (`create_app`, `app`) + global 500 JSON handler
```

---

## 2. End-to-End Data & Inference Flow

```mermaid
flowchart LR
    Raw["data/raw/ (Read-Only)<br/>dataset.xlsx + images/ + Annotations/"] --> Inspect["inspect_dataset.py<br/>Schema, integrity & duplicate audit"]
    Raw --> Split["splitting.py<br/>SHA-256 + dHash + series Union-Find"]
    Split --> Splits["data/splits/<br/>train.csv / val.csv / test.csv"]

    Splits --> ClsTrain["classification/train.py<br/>3-class BoneTumorClassifier"]
    Splits --> DetPrep["detection/prepare_data.py<br/>YOLO labels + data.yaml"] --> DetTrain["detection/train.py<br/>YOLOv8"]
    Splits --> SegTrain["segmentation/train.py<br/>U-Net (Dice + BCE)"]

    ClsTrain --> Weights["models/<br/>best_classifier.pth"]
    DetTrain --> DetW["models/<br/>best_detector.pt"]
    SegTrain --> SegW["models/<br/>best_segmenter.pth"]

    Upload["Uploaded Radiograph + modality"] --> Gate{"Modality == 'xray'?"}
    Gate -- "mri / ct / other" --> Reject["HTTP 422 unsupported_modality<br/>Never runs X-ray models"]
    Gate -- "xray" --> Val["validate_image()<br/>Extension, MIME, size, PIL decode"]
    Val --> Pipe["BoneGuardPipeline"]
    Pipe --> ClsP["ClassificationPredictor + GradCAM"]
    Pipe --> DetP["DetectionPredictor"]
    Pipe --> SegP["SegmentationPredictor"]
    ClsP & DetP & SegP --> Resp["FullAnalysisResponse +<br/>outputs/predictions/<request_id>/"]
```

---

## 3. Active Scope: X-Ray Only & Modality Guardrails

All datasets, preprocessing transforms, pretrained backbones, bounding-box/polygon parsers, and trained weights in the current release are **exclusively for 2D bone X-ray radiographs**.

In `src/api/pipeline.py`:
- `SUPPORTED_MODALITIES = ("xray",)`
- `BoneGuardPipeline.is_supported_modality(modality)` returns `True` **only** for `"xray"`.
- `FUTURE_MODALITY_STUBS` explicitly marks `"mri"` and `"ct"` with `status="not_implemented"` and `validated=False`.
- Any API call specifying `modality=mri` or `modality=ct` is immediately rejected with HTTP `422` (`status="unsupported_modality"`) and an explicit message stating that BoneGuard AI will not run X-ray models on non-X-ray inputs or simulate outputs.

---

## 4. Preprocessing & Leak-Free Splitting Design

### 4.1 Deterministic Preprocessing Parity (`src/data/preprocessing.py`)
Training evaluation and inference share the exact same deterministic image pipeline:
- **Supported formats**: `.jpeg`, `.jpg`, `.png`, `.bmp`, `.tif`, `.tiff` (`SUPPORTED_IMAGE_EXTENSIONS`).
- **Safe validation**: `validate_image()` runs `PIL.Image.verify()` followed by `img.load()` to catch truncated/corrupt files without crashing.
- **Channel standardization**: `_pil_to_rgb_array()` and `load_image_rgb()` convert grayscale (`L`), 16-bit (`I;16*`, min-max rescaled to `uint8`), `RGBA` (alpha-composited on black), and palette images cleanly into contiguous `(H, W, 3)` `uint8` RGB arrays.
- **EXIF coordinate safety**: `apply_exif` defaults to `False` so pixel coordinates remain aligned with BTXRD LabelMe JSON annotations (which are recorded in stored pixel coordinates).
- **Exact coordinate mapping**: `resize_image()` returns a `ResizeTransformMeta` dataclass storing `(original_width, original_height, target_width, target_height, resized_width, resized_height, scale_x, scale_y, pad_left, pad_top, keep_aspect_ratio)`. Both `map_bbox_to_original()` and `map_heatmap_to_original()` invert this transform back into original pixel space.
- **Conservative radiograph augmentations**: `build_train_transform()` uses Albumentations (`HorizontalFlip`, small `Affine` scale `0.95–1.05`, translate `±3%`, rotate `±10°`, mild `RandomBrightnessContrast`) and explicitly avoids hue/saturation distortions, aggressive crops (which can clip peripheral lesions), or vertical flips.
- **Synchronized segmentation transforms**: `src/segmentation/dataset.py` uses `resize_image_and_mask()` (`INTER_NEAREST` for masks) and Albumentations dual-target transforms so image and binary tumor mask never drift out of alignment.

### 4.2 Leak-Free Splitting (`src/data/splitting.py`)
BTXRD `dataset.xlsx` does **not** include a `patient_id` column, yet consecutive `image_id` rows frequently capture multi-view radiographs (frontal, lateral, oblique) from the same patient study. To minimize patient/study leakage across `train`, `val`, and `test`:
1. **Exact duplicates**: SHA-256 file hash matching (`compute_sha256`).
2. **Perceptual near-duplicates**: 64-bit horizontal difference hash (`compute_dhash`) clustered at Hamming distance `<= 4`.
3. **Consecutive clinical-series grouping**: Under the default `group_strategy="duplicate_and_series"`, consecutive `image_id` rows sharing `(center, age, gender, target_3class, anatomical_region)` are merged via `UnionFind`.
4. **Stratified group allocation**: `stratified_group_split()` assigns entire groups atomically to `train` (70%), `val` (15%), or `test` (15%), placing rarest `primary_subtype` groups first while balancing 3-class, subtype, and center proportions.
5. **Hard verification**: `verify_zero_leakage()` asserts zero cross-split overlap in `group_id`, SHA-256 hashes, and near-duplicate dHash pairs.

---

## 5. Grad-CAM Explainability Design (`src/explainability/gradcam.py`)

- **Target layer resolution**: `resolve_gradcam_target_layer()` resolves layers in order: explicit override -> `model.get_gradcam_target_layer()` -> architecture-specific defaults (`SUPPORTED_BACKBONE_TARGET_LAYERS`) -> final `nn.Conv2d` fallback:
  - `efficientnet_b0`: `backbone.features[-1]` (torchvision, 1280 ch) / `backbone.conv_head` or `bn2` (timm)
  - `efficientnet_v2_s`: `backbone.features[-1]` (torchvision)
  - `densenet121`: `backbone.features.denseblock4` (avoids `F.relu(..., inplace=True)` after `norm5`)
  - `resnet50`: `backbone.layer4[-1]` (torchvision & timm, 2048 ch)
  - `convnext_tiny`: `backbone.features[-1][-1]` (torchvision, 768 ch) / `backbone.stages[-1].blocks[-1]` (timm)
- **Gradient computation**: Computes positive gradient-weighted activation maps (`ReLU(sum_k alpha_k * A_k)`), normalizes to `[0, 1]`, resizes back to original image dimensions via `map_heatmap_to_original()`, applies `cv2.COLORMAP_JET`, and alpha-blends onto the original RGB radiograph.
- **Artifact export**: `generate_gradcam_artifacts()` saves three distinct PNGs (`*_original.png`, `*_heatmap.png`, `*_overlay.png`) and attaches `GRADCAM_DISCLAIMER` (`is_diagnostic_proof=False`).

---

## 6. Future MRI / CT Modular Extension Roadmap

BoneGuard AI is designed so **MRI** and **CT** support can be added as isolated modality adapters without touching or contaminating the validated X-ray pipeline:

| Layer | Current X-Ray Implementation | Planned MRI / CT Extension Requirements |
| :--- | :--- | :--- |
| **Ingestion & Format** | 2D JPEG/PNG/BMP/TIFF (`src/data/preprocessing.py`) | DICOM (`.dcm`) and NIfTI (`.nii.gz`) volumetric readers (`pydicom`, `SimpleITK`, `nibabel`), PHI header stripping |
| **Normalization** | 8-bit RGB `[0, 255]` + ImageNet mean/std | CT Hounsfield Unit (HU) bone/soft-tissue windowing; MRI bias-field correction & per-volume z-score / percentile normalization |
| **Splitting** | Hash + clinical-series heuristic (`splitting.py`) | True DICOM `PatientID` / `StudyInstanceUID` / `SeriesInstanceUID` patient-level splitting |
| **Backbones** | 2D CNN/ViT (`efficientnet_b0`, `resnet50`, `convnext_tiny`), YOLOv8, 2D U-Net | 2.5D slice-context or 3D volumetric networks (3D ResNet / DenseNet, nnU-Net / 3D U-Net / MONAI) |
| **Serving & Routing** | `FUTURE_MODALITY_STUBS` in `src/api/pipeline.py` | Dedicated `MRIPipeline` / `CTPipeline` adapters registered per modality in `BoneGuardPipeline`, enabled only after external multi-center validation |
