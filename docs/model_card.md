# BoneGuard AI — Model Card

## 1. Model Overview & Intended Use

**BoneGuard AI** is a modular multi-task deep learning system developed for **research and competition prototyping** on bone tumor **X-ray radiographs** (BTXRD dataset):
1. **3-Class Radiograph Classification**: Distinguishes `Normal`, `Benign`, and `Malignant` bone radiographs.
2. **Lesion Bounding-Box Detection**: Localizes benign and malignant bone tumor lesions (`superclass_2` by default).
3. **Tumor Pixel Segmentation**: Produces binary tumor region masks from LabelMe polygon annotations.
4. **Grad-CAM Explainability**: Generates class-discriminative spatial sensitivity heatmaps and overlays.

### Intended Use
- Academic research, benchmark experimentation, educational walkthroughs, and engineering demonstration of modular medical-imaging pipelines.

### Out-of-Scope / Prohibited Use
- **NOT a medical device**: BoneGuard AI has **no** FDA/CE/regulatory clearance and has **not** undergone prospective clinical validation.
- **NOT for clinical diagnosis or triage**: Outputs must never replace review by a board-certified radiologist, orthopedic oncologist, or pathology workflow.
- **NOT for MRI or CT**: The system strictly supports 2D X-ray radiographs (`modality="xray"`). MRI and CT requests are explicitly rejected (`HTTP 422 / unsupported_modality`) and X-ray weights are never applied to MRI/CT scans.

---

## 2. Model Architectures

### 2.1 Classification (`src/classification/model.py`, `configs/classification.yaml`)
- **Class**: `BoneTumorClassifier`
- **Supported Backbones**:
  - `efficientnet_b0` (default active config; Grad-CAM target: `backbone.features[-1]` in torchvision / `conv_head` in timm)
  - `resnet50` (Grad-CAM target: `backbone.layer4[-1]`)
  - `convnext_tiny` (Grad-CAM target: `backbone.features[-1][-1]` in torchvision / `stages[-1].blocks[-1]` in timm)
- **Head**: Configurable dropout (`0.3` default) + linear layer for `3` classes (`Normal`, `Benign`, `Malignant`), with ImageNet pretraining and automatic `pretrained=False` fallback if offline weights cannot be downloaded.
- **Input**: `384 × 384` RGB tensor normalized with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
- **Imbalance & Selection Strategy**: Supports class-weighted Cross-Entropy (`weighted_ce`), Focal Loss (`focal`), and `WeightedRandomSampler`. Early stopping selects the best checkpoint using a composite clinical validation score (`0.45 * macro_f1 + 0.35 * malignant_recall + 0.20 * macro_auroc`) rather than raw accuracy, prioritizing malignant sensitivity.

### 2.2 Tumor Detection (`src/detection/`, `configs/detection.yaml`)
- **Architecture**: Ultralytics YOLOv8 (`yolov8n.pt` default, configurable to `yolov8s.pt`, etc.).
- **Class Modes**:
  - `superclass_2` (default): `0 = Benign`, `1 = Malignant`
  - `tumor_1`: `0 = Tumor` (class-agnostic localization)
  - `subtype_9`: 9 BTXRD tumor subtypes
- **Input & Thresholds**: `imgsz=640`, default inference `conf_threshold=0.25`, `iou_threshold=0.45`.
- **Training Data Policy**: Uses LabelMe `rectangle` boxes validated against actual image dimensions (falling back to `polygon_to_bbox` only when rectangles are absent); normal (`tumor=0`) radiographs are included as empty-label negative examples.

### 2.3 Tumor Segmentation (`src/segmentation/model.py`, `configs/segmentation.yaml`)
- **Architecture**: U-Net via `segmentation_models_pytorch.Unet` (`resnet18` ImageNet-pretrained encoder default; also supports `resnet34`, `efficientnet-b0`) with a built-in pure-PyTorch `PurePyTorchUNet` fallback.
- **Output**: Single-channel logits (`classes=1`, binary tumor mask) at `256 × 256`, bilinearly resampled back to original pixel dimensions at inference.
- **Loss & Augmentation**: Combined Soft Dice (`0.5`) + `BCEWithLogitsLoss` (`0.5`). Geometric augmentations are applied synchronously to image and mask (`INTER_NEAREST` for masks). Tumor images lacking polygon annotations are skipped rather than fabricating masks from bounding boxes (`fallback_to_rectangle: false`).

### 2.4 Explainability (`src/explainability/gradcam.py`)
- **Method**: Standard Grad-CAM (`ReLU(sum_k mean_hw(dY_c / dA_k) * A_k)`), mapped back to original radiograph dimensions via `map_heatmap_to_original()`, rendered with `cv2.COLORMAP_JET`, and saved as separate `*_original.png`, `*_heatmap.png`, and `*_overlay.png` artifacts.

---

## 3. Training & Evaluation Data

- **Dataset**: BTXRD (`3,746` X-ray images: `1,879` Normal, `1,525` Benign, `342` Malignant; `1,867` LabelMe JSON annotations).
- **Splitting**: Leak-free `train` / `val` / `test` (`70% / 15% / 15%`) grouped by SHA-256 exact hash, 64-bit dHash (`<=4`), and consecutive `(center, age, gender, target_3class, anatomical_region)` clinical series (`src/data/splitting.py`).
- **Measured Results**: See [docs/experiments.md](experiments.md) and `outputs/reports/` for actual measured test metrics (never extrapolated or simulated).

---

## 4. Known Limitations & Failure Modes

1. **Class Imbalance**: Malignant cases account for only **342 / 3,746 (9.13%)** radiographs (`osteosarcoma=297`, `other mt=45`). Rare subtypes (`osteofibroma=44`, `other mt=45`, `synovial osteochondroma=51`) and rare anatomical joints (`wrist-joint=0`, `hip-joint=3`, `ankle-joint=4`, `elbow-joint=5`) have very small sample sizes.
2. **Center Skew**: `center=1` represents **2,938 / 3,746 (78.4%)** of the dataset, whereas `center=2` (549) and `center=3` (259) are much smaller; domain shift across external hospitals or X-ray machines is unvalidated.
3. **Missing Patient Identifiers**: Because `dataset.xlsx` lacks `patient_id`, multi-view grouping relies on consecutive clinical metadata signatures and perceptual hashing; non-adjacent repeat visits by the same patient cannot be guaranteed to be grouped.
4. **Multi-Label Subtype Edge Case**: `IMG001276.jpeg` contains two active benign subtypes (`osteochondroma` and `synovial osteochondroma`); single-label subtype heads map only `primary_subtype`.
5. **Grad-CAM Interpretability Limits**: Grad-CAM highlights coarse final-layer spatial sensitivity for the predicted logit. High activation on background markers, bone edges, or implants does not imply clinical causality, and low overlap with tumor masks does not invalidate or validate a prediction.
6. **Unavailable Weights Semantics**: When trained checkpoints are absent (`models/best_classifier.pth`, `models/best_detector.pt`, `models/best_segmenter.pth`), all predictors and API routes return explicit `status: "unavailable"` (or HTTP `503`) rather than random/mocked outputs.

---

## 5. Safety Disclaimers

- **Decision-Support Disclaimer**: *"Decision-support research output only. This automated analysis is NOT a clinical diagnosis and must be reviewed by a qualified radiologist or orthopedic oncologist."*
- **Grad-CAM Disclaimer**: *"Grad-CAM visualizes relative model gradient sensitivity for the predicted class and is NOT proof of a medically correct diagnosis or exact anatomical tumor boundary."*
- **Elevated Malignant Probability Warning**: `ClassificationPredictor` emits an explicit warning whenever `probabilities["Malignant"] >= 0.25` even if the argmax class is `Normal` or `Benign`.
