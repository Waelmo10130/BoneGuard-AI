# BoneGuard AI — Phase 2, Phase A: Validation Error Analysis

> **Scope & Split Hygiene**: All analyses below were conducted **strictly on the validation split (`n = 561`: 281 Normal, 229 Benign, 51 Malignant)** prior to any Phase 2 model training. The held-out test set (`n = 561`) remains locked. All artifacts are backed up in `outputs/phase1_backup/` and Phase 2 outputs live in `outputs/phase2/` and `outputs/reports/phase2_*`.

---

## 1. Retained Phase 1 Classifiers — Validation Summary & Confusion Matrices

Measured from `outputs/reports/phase2_validation_error_analysis.json` (generated confusion matrices in `outputs/phase2/figures/phase_a/confusion_matrices/`):

| Model ID | Backbone / Mode | Meta | Acc | Bal Acc | Macro F1 | AUROC | PR-AUC | Mal Rec | Mal Prec | Mal FN | Mal FP | Mal->Norm | Brier | Log Loss | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `E1_loss_ce` | MobileNetV3-S (CE) | No | 0.6898 | 0.6099 | 0.6333 | 0.8029 | 0.6833 | 0.4118 | 0.6562 | 30 | 11 | 13 | 0.4398 | 0.7471 | 0.0918 |
| `E1_loss_weighted_ce_sqrt` | MobileNetV3-S (W-CE sqrt) | No | 0.6613 | 0.6370 | 0.6158 | 0.8071 | 0.6733 | 0.5882 | 0.4348 | 21 | 39 | 8 | 0.4479 | 0.7606 | **0.0400** |
| `E1_loss_effective_num` (`E1`) | MobileNetV3-S (Eff-Num) | No | 0.6934 | 0.6605 | 0.6449 | 0.8026 | 0.6862 | 0.5882 | 0.4688 | 21 | 34 | 11 | 0.4406 | 0.7601 | 0.0768 |
| `E1_loss_focal_sqrt` | MobileNetV3-S (Focal g=2) | No | 0.6578 | 0.6321 | 0.5911 | 0.7875 | 0.6572 | 0.6078 | 0.3444 | 20 | 59 | 12 | 0.5021 | 0.8410 | 0.1425 |
| `E2` | MobileNetV3-S + Meta | `11d` | 0.6898 | 0.6589 | 0.6346 | 0.8107 | 0.6655 | 0.5882 | 0.4110 | 21 | 43 | 8 | 0.4413 | 0.7739 | 0.0848 |
| `E4` | EfficientNet-B0 (Img only) | No | **0.7041** | 0.6684 | **0.6497** | 0.8311 | 0.6749 | 0.5882 | 0.4478 | 21 | 37 | 6 | 0.4295 | 0.8046 | 0.0835 |
| `E4_meta` | EfficientNet-B0 + Meta | `11d` | 0.6881 | **0.6925** | 0.6372 | 0.8401 | 0.6914 | **0.7255** | 0.3700 | **14** | 63 | **3** | 0.4396 | 0.7760 | 0.0445 |
| **`E6` (Baseline)** | **EfficientNet-B0 + Meta (T=1.10)** | `11d` | 0.6881 | **0.6925** | 0.6372 | 0.8398 | 0.6918 | **0.7255** | 0.3700 | **14** | 63 | **3** | 0.4405 | 0.7741 | 0.0486 |
| `E5` | MobileNetV3-S Partial FT (3 ep) | No | 0.6417 | 0.5560 | 0.5574 | 0.7890 | 0.6126 | 0.3333 | 0.3469 | 34 | 32 | 16 | 0.4700 | 0.7946 | 0.0618 |
| `E7` (not retained) | 50/50 Ensemble (`E1` + `E4_meta`) | Mix | 0.6934 | 0.6653 | 0.6376 | **0.8549** | **0.7429** | 0.6078 | 0.4079 | 20 | 45 | 8 | **0.4020** | **0.6936** | 0.0496 |
| `E3` *(Oracle ROI)* | MobileNetV3-S (GT ROI) | No | 0.9234 | 0.8674 | 0.8629 | 0.9759 | 0.9056 | 0.7255 | 0.6852 | 14 | 17 | 1 | 0.1245 | 0.2443 | 0.0636 |
| `E3b` *(Oracle ROI)* | MobileNetV3-S (GT ROI + Meta) | `11d` | **0.9430** | **0.8941** | **0.8921** | **0.9857** | **0.9363** | **0.7647** | **0.7500** | **12** | **13** | **1** | **0.1002** | **0.2026** | 0.0593 |

### Per-Class FP / FN Breakdown for Promoted Full-Image Baseline (`E6`)
Validation Confusion Matrix (`row = true`, `col = pred`, `[Normal, Benign, Malignant]`):
```
[[213,  40,  28],
 [ 58, 136,  35],
 [  3,  11,  37]]
```
- **Normal (`n=281`)**: TP=213, FP=61 (58 Benign + 3 Malignant), FN=68 (40 Benign + 28 Malignant) | Precision=0.7774, Recall=0.7580, F1=0.7676, AUROC=0.8396, PR-AUC=0.8346.
- **Benign (`n=229`)**: TP=136, FP=51 (40 Normal + 11 Malignant), FN=93 (58 Normal + 35 Malignant) | Precision=0.7273, Recall=0.5939, F1=0.6538, AUROC=0.7869, PR-AUC=0.7446.
- **Malignant (`n=51`)**: TP=37, FP=63 (28 Normal + 35 Benign), FN=14 (3 Normal + 11 Benign) | Precision=0.3700, Recall=0.7255, F1=0.4901, AUROC=0.8928, PR-AUC=0.4962.

Key observation: `E6` has strong **Malignant ranking** (`AUROC = 0.8928`), yet low Malignant precision (`0.3700`, 63 false positives vs 37 true positives) and misses 14/51 Malignant cases (27.5%). Meanwhile, `E7` achieved higher PR-AUC (`0.7429`) and lower Log Loss (`0.6936`) and Brier (`0.4020`), showing that probability blending across diverse representations substantially improves ranking and calibration even when argmax shifts.

---

## 2. Deep-Dive Error Pattern Analysis (`E6`)

### A. Malignant False Negatives (`14 / 51`)
- **Distribution**: `11` misclassified as Benign, **`3` misclassified as Normal (`Malignant -> Normal`)**.
- **Confidence**: Mean `P(Malignant) = 0.2544`, mean `P(Benign) = 0.4719`, mean `P(Normal) = 0.2737`.
- **Demographics & Clinical**: Younger mean age (`23.64` yrs vs `36.89` yrs for Malignant TPs); `9/14` male; `10` osteosarcoma, `4` other mt.
- **Image & ROI characteristics**:
  - Smaller lesions: mean `roi_area_ratio = 0.0414` (4.1% of image area) vs `0.0512` for Malignant TPs; `13/14` had `roi_area_ratio < 0.08` (`11` in `small 2-8%`, `2` in `tiny <2%`).
  - **Center skew**: `11/14` FNs come from Centers 2 (`6`) and 3 (`5`), even though Centers 2 and 3 together make up only `18/51` validation Malignant cases!
  - **Image-only vs Oracle ROI**: Only `1/14` was correctly classified by `E4` (image-only), whereas **`12/14` were correctly classified by `E3b` (Oracle ROI)**! This directly confirms that **spatial dilution at 160x160 full-image resolution**—not absence of discriminative lesion texture—drives most Malignant false negatives.

### B. Critical `Malignant -> Normal` Errors (`3 / 51`)
All three (`IMG000016.jpeg`, `IMG000027.jpeg`, `IMG001567.jpeg`) are **frontal osteosarcoma** radiographs in male patients (`mean_roi_area_ratio = 0.0441`), all `0/3` caught by `E4` image-only, and **`3/3` caught by `E3b` Oracle ROI**:
1. `IMG000016.jpeg` (age 64, humerus, Center 1): `P(Normal)=0.5014`, `P(Malignant)=0.4312` (borderline; lost by 0.07 margin).
2. `IMG000027.jpeg` (age 12, femur/pelvis, Center 1): `P(Normal)=0.5254`, `P(Malignant)=0.1272`. Grad-CAM fires on the pelvic midline rather than the proximal femur lesion (`cam_energy_inside_gt_box = 0.013`).
3. `IMG001567.jpeg` (age 35, fibula, Center 2): `P(Normal)=0.3917`, `P(Malignant)=0.3168`. Grad-CAM fires on the distal ankle `D` marker / joint rather than the fibular shaft (`cam_energy_inside_gt_box = 0.0023`).

### C. `Normal -> Malignant` False Positives (`28 / 281`)
- **Confidence**: Mean `P(Malignant) = 0.5881` (several very confident errors: `IMG003707` `0.901`, `IMG003640` `0.897`, `IMG003048` `0.820`).
- **Demographics & Region**: Older mean age (`44.36` yrs; `19/28` are age `36+`), predominantly Male (`20/28`), strongly over-represented in **pelvis** (`10/26` Normal pelvis cases became `Normal -> Malignant` = **38.5%** false-positive rate in pelvis!) and frontal views (`20/28`).
- **Comparison**: `E4` (image-only) correctly predicted Normal on `11/28` of these cases (and only had `15` Normal->Malignant FPs total vs `28` in `E6`), while `E3b` (Oracle ROI) correctly predicted `25/28`.

### D. Confidence Distributions & Calibration
Generated plots: `outputs/phase2/figures/phase_a/E6_val_confidence_distributions.png` and `outputs/phase2/figures/phase_a/val_reliability_diagrams.png`.
- Correct predictions (`n=386`): mean max-confidence `0.6984`, median `0.7160`, mean top-2 margin `0.4901`.
- Incorrect predictions (`n=175`): mean max-confidence `0.5922`, median `0.5569`, mean top-2 margin `0.3153`.
- **Malignant OvR Calibration**: Across `P(Malignant) in [0.15, 0.85]`, `E6`, `E4_meta`, and `E4` sit **systematically below the reliability diagonal**—meaning predicted `P(Malignant)` over-estimates true Malignant frequency (caused by `effective_num` loss up-weighting Malignant during training). Temperature scaling (`T=1.10`) leaves `P(Malignant)` nearly unchanged (`ECE 0.0445 -> 0.0486`).

---

## 3. Subgroup & Image-Quality Breakdown (`E6`, `n=561`)

| Dimension | Best Subgroup | Worst Subgroup | Key Observation |
|---|---|---|---|
| **Anatomical Region** | `lower limb` (n=348): Acc 0.724, MalRec 0.789 | `pelvis` (n=43): Acc **0.419**, MalRec 0.500, MalFP=20 (46.5%!) | Pelvis radiographs are wide, complex 2D projections; `E6` triggers massive Malignant FPs (`20/43`) in pelvis. |
| **Imaging View** | `lateral` (n=191): Acc 0.775, MalRec 0.722, Mal->Norm=0 | `oblique` (n=42): Acc **0.571**, MalRec 0.500 | Frontal (`n=328`) holds all 3 `Mal->Norm` errors and 43/63 Malignant FPs. |
| **Age Bin** | `19-35` (n=119): Acc 0.773, MalRec 0.800 | `0-18` (n=176): Acc 0.619, MalRec **0.526** (9/19 FN) | `0-18` has high Benign prevalence (`103/176`); `56+` has high MalRec (`0.846`) alongside 9 `Norm->Mal` FPs. |
| **Gender** | `F` (n=214): Acc 0.757, MalRec 0.792, Mal->Norm=0 | `M` (n=347): Acc 0.646, MalRec 0.667, Mal->Norm=3 | Males have 20/28 `Norm->Mal` FPs and 28/35 `Ben->Mal` FPs. |
| **Image Dimensions** | `>2000px` (n=362): Acc 0.724, MalRec 0.667 | `<=500px` (n=5): Acc 0.200; `1001-2000` (n=134): Acc 0.627 | `portrait (<0.75)` aspect (`0.759` acc, `0.800` MalRec) outperforms `landscape (>1.05)` (`0.632` acc, `0.500` MalRec). |
| **Contrast (`intensity_std`)** | `med_contrast_q2`: Acc 0.717, MalRec 1.000 (9/9) | `low_contrast_q1`: MalRec **0.375** (3/8) | Low-contrast radiographs lose subtle cortical/periosteal cues when downsampled to `160x160` without contrast normalization. |
| **GT ROI Area Ratio** | `medium (8-25%)` (n=30): Acc 0.700, MalRec **0.900** | `tiny (<2%)` (n=137): Acc 0.599, MalRec 0.600; `large (>25%)` (n=13): Acc 0.462 | Tiny lesions (`<2%` area = `<22x22 px` at `160x160`!) lose spatial detail under aggressive `160x160` squashing. |
| **Hospital Center** *(audit only)* | Center 1 (n=440): Acc 0.741, MalRec **0.909** | Center 3 (n=39): Acc **0.462**, MalRec **0.167** (5/6 FN) | Center 2 (`0.512` acc, `0.500` MalRec) and Center 3 (`0.462` acc, `0.167` MalRec) suffer severe domain shift. |

---

## 4. Grad-CAM Findings (`outputs/phase2/gradcam/phase_a_gradcam_grid.png`)

Quantitative overlap between Grad-CAM activation and ground-truth lesion bounding boxes (`cam_energy_inside_gt_box`):
- **`FN_Malignant_to_Normal`** (`IMG000016`, `IMG000027`, `IMG001567`): `0.0193`, `0.0130`, `0.0023` (`cam_peak_inside_gt_box = False` for all 3). Activations lock onto shoulder soft tissue, pelvic midline, and distal `D` marker/ankle instead of the tumor.
- **`FN_Malignant_to_Benign`** (`IMG001472`, `IMG001740`, `IMG001741`): `0.0002`, **`0.0000`**, **`0.0000`** (`cam_peak_inside_gt_box = False` for all 3). On `IMG001740` and `IMG001741`, Grad-CAM focuses strongly on the **`MedPix®` watermark and bottom text strip** rather than the bone lesion.
- **`TP_Malignant`** (`IMG000081`, `IMG000087`): `0.1042` and `0.2100` (`cam_peak_inside_gt_box = True` for `IMG000087`).
- **`FP_Normal_to_Malignant`** (`IMG003707`, `IMG003640`, `IMG003048`): High activation on normal hip/femur cortical edges, rotated radiograph black-triangle borders (`IMG003707`), and pelvic bowel/sacrum soft tissue (`IMG003048`).

*(Disclaimer: Grad-CAM reflects spatial sensitivity of the convolutional feature map and is not diagnostic proof.)*

---

## 5. Image-Only vs. Metadata Ablations & Correlation vs. Causation

### A. Trained Phase 1 Comparisons (Val, `n=561`)
- **MobileNetV3-Small**: Image-only `E1` (`Acc=0.6934`, `MacroF1=0.6449`, `MalRec=0.5882`) vs `+clinical_11d` `E2` (`Acc=0.6898`, `MacroF1=0.6346`, `MalRec=0.5882`). Adding `clinical_11d` did not improve MobileNetV3-Small.
- **EfficientNet-B0**: Image-only `E4` (`Acc=0.7041`, `MacroF1=0.6497`, `MalRec=0.5882`, `MalPrec=0.4478`) vs `+clinical_11d` `E4_meta`/`E6` (`Acc=0.6881`, `MacroF1=0.6372`, `MalRec=0.7255`, `MalPrec=0.3700`). Adding `clinical_11d` raised Malignant Recall (`+0.1373`) and AUROC (`0.8311 -> 0.8401`) at the expense of lower overall Accuracy (`-0.0160`), lower Macro F1 (`-0.0125`), and `+26` Malignant FPs (`37 -> 63`).

### B. Zero-Training Branch Ablation & Feature Dominance on `E6` (Val, `n=561`)
| Ablation Variant | Acc | Bal Acc | Macro F1 | AUROC | Mal Rec | Mal Prec | Mal FN | Mal FP | Mal->Norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E6` Full (Image + `clinical_11d`)** | **0.6881** | **0.6925** | **0.6372** | **0.8398** | **0.7255** | **0.3700** | **14** | 63 | **3** |
| `E6` with metadata neutralized to missing | 0.6381 | 0.6397 | 0.5771 | 0.8155 | 0.6863 | 0.3043 | 16 | 80 | 9 |
| `E6` with image replaced by mean embedding | 0.5900 | 0.4155 | 0.3876 | 0.6599 | 0.0000 | 0.0000 | 51 | 0 | 36 |
| `E6` with image zeroed | 0.5365 | 0.4405 | 0.4369 | 0.6526 | 0.1569 | 0.1860 | 43 | 35 | 16 |

`clinical_11d` group permutation importance on `E6` (10 permutations on val):
1. **`age` (`age_norm`, `age_missing`)**: largest effect — permuting age drops Macro F1 by **`0.0311`**, Balanced Accuracy by **`0.0302`**, AUROC by **`0.0231`**, Malignant Recall by `0.0196`.
2. **`anatomical_region` (3d)**: drops Macro F1 by `0.0099`, Balanced Accuracy by `0.0107`, AUROC by `0.0096`.
3. **`view_type` (3d)**: drops Macro F1 by `0.0051`, Malignant Recall by `0.0235`.
4. **`gender` (3d)**: drops Macro F1 by `0.0055`, AUROC by `0.0012`.

### C. Separating Correlation from Causal Explanation
1. **Image features remain primary, NOT metadata-only**: Replacing image features with the mean embedding collapses `E6` Malignant Recall to `0.0000` (AUROC drops `0.8398 -> 0.6599`). The visual branch drives discrimination.
2. **Age acts as a strong prior shift (correlation, not tumor histology)**: In BTXRD, Benign lesions skew pediatric/young-adult (`0-18`), while `56+` has more Malignant and Normal cases. Because `E6` weights `age` heavily, it misses younger Malignant patients (`0-18` MalRec = `0.526`) while over-calling Malignant in older Normal/pelvis radiographs (`44.4` mean age for `Normal -> Malignant` FPs).
3. **Hospital Center (`center` 2 & 3) drop is acquisition/case-mix correlation**: `E6` never sees `center`, yet performance drops sharply on Center 2/3 (`0.512` / `0.462` acc). Inspection shows Center 2/3 include lower-resolution images, `MedPix®` watermarks/borders, and much higher Benign/Malignant proportions (Center 3 is 72% Benign, 13% Normal) rather than clean Center-1 digital radiographs.
4. **Spatial lesion scale (`roi_area_ratio`) is causal for full-image misses**: Shrinking full radiographs to `160x160` squashes lesions occupying `<4%` of pixels down to `<32x32` pixels (and `<2%` down to `<22x22` pixels), allowing peripheral markers, rotated borders, and watermarks to dominate global average pooling. Cropping to the lesion (`E3b`) recovers `12/14` of `E6`'s Malignant FNs and `3/3` `Malignant -> Normal` errors.

---

## 6. Actionable Phase 2 Hypotheses Derived from Phase A
1. **Phase B (Classification)**: Address `160x160` squashing & contrast variation by testing: (i) aspect-preserving letterbox resize vs squashing, (ii) CLAHE / intensity contrast normalization, (iii) resolution `192` / `224` (CPU-feasible via disk cache + frozen feature cache), (iv) stronger frozen backbones (`densenet121`, `efficientnet_v2_s`, `convnext_tiny`) or partial fine-tuning with conservative augmentation, and (v) controlled loss/weighting (`ce`, `weighted_ce sqrt`, `weighted_ce effective_num`, `focal`) + image/ROI fusion.
2. **Phase C (Decision Optimization)**: `E6` and `E7` already rank Malignant well (`AUROC 0.84–0.89`), so validation-only threshold & two-stage review-mode policies should recover Malignant sensitivity and suppress `Malignant -> Normal` errors explicitly.
3. **Phase D (Automatic Localization)**: Replacing Oracle ROI with an actual trained CPU-feasible detector (`SSDLite MobileNetV3-Large` / compact localization model trained on BTXRD boxes) is the highest-leverage path to closing the `0.69 -> 0.94` gap without label leakage.
4. **Phase E (Segmentation)**: Audit why `PurePyTorchUNet` at `128x128` achieved only `0.093` val tumor Dice—especially empty-mask/foreground imbalance (`tumor_only` pixels are only ~4% of image area), `include_normals=False` vs `True`, loss formulation, and threshold calibration.
