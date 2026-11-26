# BTXRD Research Benchmark & Local CPU Adaptation Analysis

> **Disclaimer:** BoneGuard AI's local CPU pipeline is a **new CPU-friendly local implementation** inspired by the published BTXRD literature. It is **not** an exact reproduction of the workstation GPU paper, and no clinical validation or accuracy guarantee is claimed.

---

## 1. Reference Research Implementation

- **Paper**: [Three-Class Bone Lesion Classification on BTXRD](https://www.mdpi.com/2075-4418/16/12/1811)
- **GitHub**: [`ccatak/three_class_bone_lesion_classification`](https://github.com/ccatak/three_class_bone_lesion_classification)
- **Zenodo Artifact**: [`https://zenodo.org/records/20701479`](https://zenodo.org/records/20701479)

### Published Workstation Results (RTX 4090 24 GB VRAM, 64 GB RAM)

| Metric | Published Value |
| :--- | ---: |
| Accuracy | 96.05% |
| Balanced Accuracy | 93.94% |
| Macro F1 | 92.62% |
| Macro AUC | 99.21% |
| Malignant F1 | 83.53% |

### Published Methodology

- **Backbone**: EfficientNetV2-S
- **Input & Compute**: `384 x 384`, batch size `16`, `70` epochs, 5-fold stratified cross-validation, multiple seeds
- **Pipeline Components**:
  - ROI-guided cropping around lesion boxes
  - Clinical metadata fusion
  - Focal Loss with adaptive class weighting
  - MixUp / CutMix
  - Stochastic Weight Averaging (SWA)
  - Test-Time Augmentation (TTA)

---

## 2. Critical Methodological & Leakage Interpretation

1. **Primary Driver of Performance**: In the published ablations, the **ROI-only** model performed very close to **ROI + Metadata**, indicating that the primary gain comes from ROI-guided lesion cropping rather than metadata fusion alone.
2. **Oracle-ROI vs Automatic Detection**: Evaluating with ground-truth LabelMe bounding boxes is an **`ORACLE_ROI — GROUND_TRUTH_ANNOTATIONS_AVAILABLE`** benchmark. It must **never** be presented as automatic end-to-end lesion localization performance, because unseen clinical radiographs do not arrive with LabelMe annotations.
3. **Image-Level Stratification vs Patient Identity**: BTXRD `dataset.xlsx` does **not** contain verified `patient_id` or `study_date` columns. The paper's 5-fold stratification is image-level; BoneGuard AI uses duplicate/perceptual-hash/series grouping (`duplicate_and_series`) and explicitly reports it as group-level separation rather than verified patient-level separation.
4. **Zenodo Weights Scope**: The public Zenodo artifact documents Whole-Image + Metadata weights rather than the best Oracle-ROI model; those weights should not be claimed to reproduce the paper's ROI headline score.
5. **Metadata Shortcut & Leakage Discovery in BTXRD**: Auditing `data/raw/dataset.xlsx` revealed two major shortcut risks:
   - `anatomical_site` (15 bone/joint binary columns) is `0` (`unspecified`) for **100.0% of Normal radiographs** (`1,877/1,877`) and populated for **100.0% of Tumor radiographs** (`1,865/1,865`), making it a deterministic annotation-artifact target leak.
   - `center` (hospitals 1, 2, 3) is heavily skewed by class (`78.4%` from Center 1) and acts as a hospital shortcut.
   - Therefore, BoneGuard AI's primary fusion model uses a strictly **11-dimensional hospital-free, site-leak-free** representation (`age_norm`, `age_missing`, `gender` [3], `anatomical_region` [3], `view_type` [3]) fitted on `train.csv` only.

---

## 3. Adaptation to Local Windows CPU Hardware

| Dimension | Published GPU Paper | BoneGuard AI Local CPU Adaptation |
| :--- | :--- | :--- |
| **Compute** | RTX 4090 (24 GB VRAM), 64 GB RAM | Intel Core i5-6300U (2 cores / 4 threads), 8 GB RAM, CPU-only |
| **Backbones** | EfficientNetV2-S | MobileNetV3-Small (primary) & EfficientNet-B0 (comparison) |
| **Resolution / Batch** | `384 x 384`, batch size `16` | `160 x 160`, batch size `2` (extraction) / `64` (cached head) |
| **Training Strategy** | 70 epochs end-to-end, 5 folds, multi-seed | Disk-cached frozen features + head training + optional last-2-block partial fine-tuning |
| **ROI Modes** | Ground-truth ROI cropping | Strictly separated `REAL_FULL_IMAGE` / `USER_PROVIDED_ROI` vs `ORACLE_ROI — GROUND_TRUTH_ANNOTATIONS_AVAILABLE` |
| **Metadata** | BTXRD metadata fields | Train-fitted 11-dim (`age`, `gender`, `anatomical_region`, `view_type`); no `center`, no `anatomical_site` |
| **Calibration** | TTA + SWA | Validation-only Temperature Scaling (`TemperatureScaler`) |
