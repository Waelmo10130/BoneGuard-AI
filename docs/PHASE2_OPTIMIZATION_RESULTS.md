# BoneGuard AI — Phase 2 Optimization, Calibration, Fairness & Held-Out Test Results

**Hardware Profile**: Intel Core i5-6300U, 8 GB RAM (`7.89 GiB` usable), CPU-only (`torch_num_threads=2`, `num_workers=0`, RAM warn `80%`, safe stop `85%`).  
**Baseline Preservation**: All Phase 1 checkpoints (`models/best_classifier.pth`, `models/best_segmenter.pth`, `outputs/checkpoints/E1..E7`) and splits (`2,620` train / `561` val / `561` test; `4` quarantined) remain preserved and backed up under `outputs/phase1_backup/`.  
**Test-Set Lock Policy**: `data/splits/test.csv` remained locked throughout Phases A–F and was evaluated **once** in Phase G after all model architectures, metadata subsets, temperatures, and operating thresholds were frozen on `val.csv`.

---

## 1. Phase B — Controlled Classification Experiments (Validation `n=561`)

Source: [`outputs/reports/phase2_model_comparison.csv`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/phase2_model_comparison.csv)

| Experiment ID | Controlled Variable | Bal. Acc | Macro F1 | AUROC | PR-AUC | Mal. Recall | Mal. Prec | Mal. FN | Mal→Norm | Brier | LogLoss | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `P1_E4` | Baseline image-only (`wce/eff`) | 0.6684 | 0.6497 | 0.8311 | 0.6749 | 0.5882 | 0.4478 | 21 | 6 | 0.4295 | 0.8046 | 0.0835 |
| `P1_E4_meta` | Baseline + `clinical_11d` (`wce/eff`) | 0.6925 | 0.6372 | 0.8401 | 0.6914 | 0.7255 | 0.3700 | 14 | 3 | 0.4396 | 0.7760 | 0.0445 |
| `P1_E6` | `E4_meta` + val Temp Scale (`T=1.100`) | 0.6925 | 0.6372 | 0.8398 | 0.6918 | 0.7255 | 0.3700 | 14 | 3 | 0.4405 | 0.7741 | 0.0486 |
| `B1_letterbox_160` | Aspect-ratio letterbox pad + `clinical_11d` | 0.6462 | 0.6368 | 0.8201 | 0.6684 | 0.5490 | 0.4746 | 23 | 10 | 0.4494 | 0.8318 | 0.0808 |
| `B4a_ce_160` | Unweighted CE (`ce/none`) + `clinical_11d` | 0.6394 | 0.6452 | **0.8448** | **0.6957** | 0.4510 | 0.5000 | 28 | 8 | **0.4018** | **0.6868** | 0.0457 |
| `B4b_wce_sqrt_160` | `weighted_ce / sqrt` + `clinical_11d` | 0.6711 | 0.6417 | 0.8421 | 0.6918 | 0.6078 | 0.3974 | 20 | 3 | 0.4203 | 0.7323 | **0.0427** |
| `B4c_wce_eff_160` | Repro `weighted_ce / effective_num` | 0.6925 | 0.6372 | 0.8401 | 0.6914 | 0.7255 | 0.3700 | 14 | 3 | 0.4396 | 0.7760 | 0.0445 |
| `B4d_focal_g15_sqrt_160` | `focal (g=1.5) / sqrt` + `clinical_11d` | 0.6648 | **0.6624** | 0.8407 | 0.6866 | 0.5294 | **0.5094** | 24 | 7 | 0.4158 | 0.7081 | 0.0843 |
| `B4e_focal_g20_eff_160` | `focal (g=2.0) / effective_num` + `clinical_11d` | 0.6853 | 0.6442 | 0.8365 | 0.6735 | 0.6863 | 0.4118 | 16 | 5 | 0.4385 | 0.7497 | 0.0867 |

### Key Findings from Phase B
1. **Letterboxing (`B1_letterbox_160`) hurt Malignant detection**: Padding non-square radiographs at `160x160` shrank small bone lesions even further, dropping Balanced Accuracy (`0.6925 -> 0.6462`) and Malignant Recall (`0.7255 -> 0.5490`, `Mal->Norm` jumped `3 -> 10`).
2. **Unweighted CE (`B4a_ce_160`) exposes why Accuracy cannot drive selection**: Accuracy reached `0.7148` with best AUROC (`0.8448`) and Brier (`0.4018`), yet Malignant Recall collapsed to `0.4510` (`28/51` missed cancers).
3. **Focal Loss (`B4d_focal_g15_sqrt_160`)** achieved the strongest ranking-to-precision trade-off (`Macro F1=0.6624`, `Acc=0.7184`), while under-confident probabilities (`ECE=0.0843`) were readily correctable via temperature scaling (`T=0.7609 -> ECE=0.0399`).
4. **Hardware-stopped Phase B branches**: `160x160_sq_clahe` cached `2,970 / 3,181` images before hitting the `85.0%` host RAM guard (`89.2%` used, `876 MB` available); higher-resolution (`192x192`, `224x224`), `DenseNet-121`, and partial fine-tuning could not execute inside the `85%` RAM ceiling because host desktop processes already occupied `~80–89%` of the 8 GB RAM.

---

## 2. Phase F — Metadata & Fairness Ablation (Validation `n=561`)

All transforms were fit strictly on `train.csv` (`age_mean=35.42`, `age_std=20.86`). `anatomical_site` and `center` remain strictly excluded due to shortcut leakage.

Source: [`outputs/phase2/reports/phase_f_metadata_fairness.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/phase2/reports/phase_f_metadata_fairness.json)

| Experiment ID | Metadata Subset (`dim`) | Accuracy | Bal. Acc | Macro F1 | AUROC | PR-AUC | Mal. Recall | Mal. Prec | Mal. FN | Mal→Norm | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `F1_img_only` | None (`0d`) | 0.7041 | 0.6684 | **0.6497** | 0.8311 | 0.6749 | 0.5882 | **0.4478** | 21 | 6 | 0.0835 |
| `F2_img_age` | `age_norm, age_missing` (`2d`) | 0.6934 | **0.7016** | 0.6415 | **0.8467** | 0.6863 | **0.7451** | 0.3619 | **13** | **3** | 0.0637 |
| `F3_img_demographics` | `age` + `gender` (`5d`) | 0.6934 | 0.7014 | 0.6418 | 0.8394 | **0.6950** | **0.7451** | 0.3654 | **13** | 4 | 0.0567 |
| `F4_img_view` | `view_type` (`3d`) | 0.6096 | 0.6442 | 0.5575 | 0.8100 | 0.6454 | 0.7843 | 0.3008 | 11 | 8 | **0.0431** |
| `F5_img_region` | `anatomical_region` (`3d`) | 0.6168 | 0.6452 | 0.5672 | 0.8131 | 0.6531 | 0.7647 | 0.3171 | 12 | 9 | 0.0520 |
| `F6_img_clinical11d` | Full `clinical_11d` (`11d`) | 0.6898 | 0.6795 | 0.6360 | 0.8432 | 0.6907 | 0.6667 | 0.3736 | 17 | 6 | 0.0538 |

### Metadata & Subgroup Findings
- **Age drives the legitimate clinical metadata gain**: Adding train-fitted `age` alone (`F2_img_age`) boosted AUROC (`0.8311 -> 0.8467`), Balanced Accuracy (`0.6684 -> 0.7016`), and Malignant Recall (`0.5882 -> 0.7451`), whereas adding `view_type` (`F4`) or `anatomical_region` (`F5`) degraded Macro F1 (`0.5575–0.5672`), AUROC (`0.8100–0.8131`), and `Mal->Norm` errors (`8–9`).
- **Pelvis subgroup improvement**: Removing `anatomical_region` and `view_type` (`F3_img_demographics`) raised validation pelvis accuracy from `0.4186` (Phase A `E6`) to `0.6047` and cut pelvis Malignant FPs from `20` to `10`.
- **Remaining disparities (`F3_img_demographics` val)**:
  - Region: `lower limb` Acc=`0.7126` (`MalRec=0.7895`), `upper limb` Acc=`0.6765` (`MalRec=0.6364`), `pelvis` Acc=`0.6047` (`MalRec=0.5000`).
  - Age: `0-18` Acc=`0.6023` (`MalRec=0.5789`), `19-40` Acc=`0.7451` (`MalRec=0.7647`), `41-60` Acc=`0.7636` (`MalRec=1.0000`), `61+` Acc=`0.6418` (`MalRec=0.8889`).
  - Gender: `F` Acc=`0.7664` (`MalRec=0.7917`), `M` Acc=`0.6484` (`MalRec=0.7037`).
  - External-center domain shift (audit only): `Center 1` (`n=440`) Acc=`0.7523`, `MalRec=0.9091` vs `Center 2` (`n=82`) Acc=`0.4390`, `MalRec=0.5833` and `Center 3` (`n=39`) Acc=`0.5641`, `MalRec=0.1667`.
- **Missing-value behavior & inference requirements**: Train/val splits had `0` missing `age` or `gender` rows. At inference, missing `age` falls back to train mean (`age_norm=0.0`, `age_missing=1.0`); unrecognized `gender` maps to `gender_unknown=1.0`; `MetadataEncoder.encode_row(None)` produces `[0.0, 1.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 0, 0]`.

---

## 3. Phase C — Probability Calibration & Operating-Point Selection (Validation-Only)

Source: [`outputs/reports/phase2_calibration_comparison.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/phase2_calibration_comparison.json), [`outputs/phase2/figures/phase_c_operating_points.png`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/phase2/figures/phase_c_operating_points.png).

- **Calibration is NOT assumed beneficial universally**:
  - For `B4d_focal_g15_sqrt_160`, temperature scaling (`T=0.7609`) improved all three calibration metrics on validation (`Brier 0.4158 -> 0.4069`, `LogLoss 0.7081 -> 0.6947`, `ECE 0.0843 -> 0.0399`) -> **Temperature scaling selected**.
  - For `F3_img_demographics` (`T=1.0269`) and `F2_img_age` (`T=1.0838`), temperature scaling slightly worsened val Brier (`0.4486 -> 0.4493`, `0.4322 -> 0.4346`) and ECE (`0.0567 -> 0.0611`, `0.0637 -> 0.0749`) -> **Raw probabilities kept as primary**.
- **Frozen Validation Operating Points**:
  1. **Primary Balanced Model (`F3_img_demographics`, raw, OvR `t_mal=0.50`)**: Val `Acc=0.7112`, `BalAcc=0.7044`, `MacroF1=0.6631`, `MalSens=0.7059`, `MalPrec=0.4286`, `MalFN=15/51`, `MalFP=48`. (Standard argmax kept available: `MalSens=0.7451`, `MacroF1=0.6418`).
  2. **Calibrated Focal Alternative (`B4d_focal_g15_sqrt_160`, `T=0.7609`, OvR `t_mal=0.25`)**: Val `Acc=0.6952`, `BalAcc=0.6924`, `MacroF1=0.6437`, `MalSens=0.7059`, `MalPrec=0.3871`, `ECE=0.0399`.
  3. **High-Sensitivity Screening Policy (`F2_img_age`, raw, OvR `t_mal=0.40`, `t_norm_guard=0.50`) — `EXPERIMENTAL_REVIEW_ORIENTED_MODE` (NOT a medical diagnosis; cannot guarantee zero FNs)**: Val `MalSens=0.8039` (`41/51`, `10` FN), `Mal->Norm=1/51`, `BalAcc=0.7210`, `MacroF1=0.6491`, `MalPrec=0.3628`, `MalFP=72`.

---

## 4. Phase E — Segmentation Audit & Controlled Experiment

Source: [`outputs/reports/phase2_segmentation_audit.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/phase2_segmentation_audit.json), visual grids [`outputs/phase2/segmentation/phase1_baseline_seg_overlays.png`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/phase2/segmentation/phase1_baseline_seg_overlays.png) and [`outputs/phase2/segmentation/phase2_groupnorm_seg_overlays.png`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/phase2/segmentation/phase2_groupnorm_seg_overlays.png).

1. **Mask & Geometric Audit**: `polygons_to_mask` correctly emits binary `{0, 1}` masks with tight `128x128` centroid alignment (`mean=0.184 px`, `p95=0.374 px`). Raw tumor foreground covers only `1.00%` median (`2.19%` mean) of pixels (`1.09%` across all val images). At `128x128`, `23` val tumor masks shrink to `<= 10 px` (`min=2 px`), dropping to `14` at `160x160` and `4` at `224x224`.
2. **Root Causes of Phase 1 `PurePyTorchUNet` Failure (`0.0932` val tumor Dice @ 0.5)**:
   - `18` `BatchNorm2d` layers trained with `batch_size=1` produced extreme running variance drift (`0.0148` to `128.89`).
   - Trained with `include_normals=False` (`0` empty negative masks): on `281` normal val images at threshold `0.5`, **219/281 (`77.9%`) produced false-positive tumor blobs** (`empty_pred_specificity = 0.2206`, `all_samples` Dice = `0.1570` under `both_empty=1.0`, `HD95 = 43.69 px` at `128x128` with `83/280` tumor masks undefined due to empty predictions).
3. **Controlled Phase 2 Experiment (`GroupNormUNet(bc=8)` at `160x160`, `include_normals=True`, `5` epochs, `410.42s`)**:
   - Completed 5 epochs (`0.4 * BCE(pos_weight=25.0) + 0.6 * BatchMicroSoftDiceLoss`) over `3,181` pre-cached `160x160` PNGs/masks.
   - At threshold `0.50`, normal false positives were eliminated (`normal_spec = 1.0000`, `0/281` normal FPs vs `219/281` in Phase 1; `all_samples` Dice `0.5009`), **but tumor foreground collapsed to `0.0000`** (`empty_pred_count = 280/280`).
   - Visual overlay inspection (`phase2_groupnorm_seg_overlays.png`) and threshold sweep (`0.40`: `tumor_only` Dice `0.0836`, IoU `0.0463`, pixel recall `0.9294`, pixel precision `0.0465`, `HD95 = 103.32 px` at `160x160`, `normal_spec = 0.0000`) prove why: a tiny `bc=8` encoder trained from scratch for 5 epochs converged to **limb-vs-air intensity segmentation (`p ≈ 0.46` across bone + soft tissue)** while `BatchMicroSoftDiceLoss` pushed probabilities just below `0.50`.
   - A pretrained-encoder fix (`MobileNetV3SegUNet` with tumor-only Soft-Dice + Focal loss in `src/phase2/phase_e_train_mobilenet_unet.py`) was implemented but halted at startup by the `85%` host RAM guard (`86.0%` used). Phase 1 `models/best_segmenter.pth` remains preserved and **neither model is clinical-grade**.

---

## 5. Phase G — Locked Held-Out Test Evaluation (`data/splits/test.csv`, `n=561`)

Test set class distribution: `Normal=281`, `Benign=229`, `Malignant=51`. Parity check against Phase 1 cached `EfficientNet-B0` val features: `max_abs_diff = 6.32e-06`.  
Source: [`outputs/phase2/reports/phase2_test_evaluation.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/phase2/reports/phase2_test_evaluation.json), [`outputs/reports/phase2_final_audit.json`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/outputs/reports/phase2_final_audit.json).

### 5.1 Primary Held-Out Test Comparison (With 1,000-Bootstrap 95% CIs)

| Model / Frozen Policy | Acc [95% CI] | Bal. Acc [95% CI] | Macro F1 [95% CI] | Macro AUROC [95% CI] | PR-AUC | Mal. Sens [95% CI] | Mal. Prec [95% CI] | Mal. FN | Mal. FP | Mal→Norm | Brier | LogLoss | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Phase 1 `E6` (`T=1.100`, argmax)** | 0.6702 `[.633,.709]` | 0.6453 `[.593,.698]` | 0.6071 `[.560,.651]` | 0.8420 `[.812,.869]` | 0.6972 | 0.6078 `[.469,.736]` | 0.3483 `[.253,.444]` | 20 | 58 | 6 | 0.4264 | 0.7396 | 0.0566 |
| **Phase 2 `F3_img_demographics` (raw, argmax)** | 0.6542 `[.611,.692]` | 0.6830 `[.633,.726]` | 0.6120 `[.565,.654]` | 0.8363 `[.804,.864]` | 0.7019 | **0.7843** `[.667,.891]` | 0.3571 `[.269,.451]` | **11** | 72 | 6 | 0.4569 | 0.7824 | 0.0471 |
| **Phase 2 `F3_img_demographics` (raw, OvR `t=0.50`) [Primary]** | 0.6791 `[.640,.717]` | **0.6868** `[.637,.738]` | 0.6403 `[.595,.683]` | 0.8363 `[.804,.864]` | 0.7019 | 0.7255 `[.604,.854]` | 0.4253 `[.329,.530]` | 14 | 50 | 8 | 0.4569 | 0.7824 | 0.0471 |
| **Phase 2 `B4d_focal` (`T=0.761`, OvR `t=0.25`)** | 0.6845 `[.645,.722]` | 0.6810 `[.630,.730]` | **0.6421** `[.596,.686]` | 0.8391 `[.810,.866]` | 0.6819 | 0.6863 `[.556,.811]` | 0.4268 `[.324,.533]` | 16 | 47 | 6 | **0.4094** | **0.6849** | 0.0663 |
| **Phase 2 `F2_img_age` (raw, argmax)** | 0.6684 `[.628,.704]` | 0.6778 `[.629,.724]` | 0.6203 `[.575,.664]` | 0.8382 `[.806,.865]` | 0.7060 | 0.7255 `[.596,.843]` | 0.3627 `[.274,.456]` | 14 | 65 | 5 | 0.4443 | 0.7687 | 0.0419 |
| **Phase 2 `F2_img_age` (`t=0.40`, `guard=0.50`) [Exp. Review Mode]** | 0.6542 `[.613,.692]` | 0.6854 `[.637,.730]` | 0.6135 `[.569,.655]` | 0.8382 `[.806,.865]` | 0.7060 | **0.7843** `[.667,.891]` | 0.3509 `[.261,.436]` | **11** | 74 | **3** | 0.4443 | 0.7687 | 0.0419 |
| **Phase 2 `LossEnsemble_160` (argmax)** | **0.7023** `[.667,.740]` | 0.6436 `[.594,.697]` | 0.6356 `[.588,.681]` | **0.8473** `[.818,.874]` | 0.7046 | 0.5098 `[.375,.648]` | **0.4407** `[.321,.561]` | 25 | **33** | 9 | **0.4005** | 0.6920 | 0.0477 |
| **Phase 2 `D1_pred_roi_160` (Predicted ROI only, argmax)** | 0.5954 `[.554,.638]` | 0.5957 `[.544,.649]` | 0.5476 `[.501,.593]` | 0.7660 `[.730,.800]` | 0.6256 | 0.6078 `[.478,.742]` | 0.2952 `[.208,.385]` | 20 | 74 | 9 | 0.5187 | 0.8605 | 0.0468 |
| **Phase 2 `D2_dual_full_pred_roi_160` (Dual-Stream, argmax)** | 0.6667 `[.626,.704]` | 0.6491 `[.594,.699]` | 0.6226 `[.570,.667]` | 0.8260 `[.793,.855]` | **0.7088** | 0.6078 `[.471,.729]` | 0.4247 `[.305,.540]` | 20 | 42 | 6 | 0.4410 | 0.7532 | **0.0361** |

### 5.2 Per-Class Test Breakdown & Raw vs Temperature-Scaled Calibration Check

- **`F3_img_demographics` (Primary, raw `OvR t=0.50`)**:
  - `Normal`: Precision `0.7555`, Recall `0.7367`, F1 `0.7459` (`n=281`)
  - `Benign`: Precision `0.6850`, Recall `0.5983`, F1 `0.6387` (`n=229`)
  - `Malignant`: Precision `0.4253` (up `+0.0770` vs `E6` `0.3483`), Recall `0.7255` (up `+0.1177` vs `E6` `0.6078`), F1 `0.5362` (up `+0.0933` vs `E6` `0.4429`)
  - Confusion Matrix: `[[207, 57, 17], [59, 137, 33], [8, 6, 37]]`
- **Raw vs Temperature-Scaled Comparison on `test.csv`**:
  - `P1_E4_meta -> P1_E6 (T=1.100)`: Raw had *better* test Brier (`0.4248` vs `0.4264`), LogLoss (`0.7372` vs `0.7396`), and ECE (`0.0486` vs `0.0566`).
  - `F3_img_demographics (T=1.027)`: Temp-scaling improved test ECE (`0.0471 -> 0.0394`) while Brier/LogLoss remained virtually identical (`0.4569 -> 0.4572`, `0.7824 -> 0.7828`).
  - `F2_img_age (T=1.084)`: Raw had better test ECE (`0.0419` vs `0.0520`) and Brier (`0.4443` vs `0.4451`), confirming the validation decision to retain raw probabilities.
  - `B4d_focal_g15_sqrt_160 (T=0.761)`: Test LogLoss improved cleanly (`0.6849`), achieving the strongest single-model Brier (`0.4094`) and LogLoss (`0.6849`) on test.

---

## 6. Honest Summary of Gains & Remaining Limitations

1. **Real Full-Image Improvements Verified on Held-Out Test**: Removing noisy `view_type` and `anatomical_region` metadata (`F3_img_demographics` @ `t_mal=0.50`) improved **Balanced Accuracy** (`0.6453 -> 0.6868`, `+4.15 pts`), **Macro F1** (`0.6071 -> 0.6403`, `+3.32 pts`), **Malignant Sensitivity** (`0.6078 -> 0.7255`, `14` FNs vs `20`), **Malignant Precision** (`0.3483 -> 0.4253`, `50` FPs vs `58`), and **ECE** (`0.0566 -> 0.0471`).
2. **Experimental High-Sensitivity Mode**: `F2_img_age` (`t_mal=0.40`, `t_norm_guard=0.50`, raw) raised test Malignant Sensitivity to `0.7843` (`11/51` FNs) and halved `Malignant->Normal` errors (`6 -> 3`) while improving Balanced Accuracy (`0.6453 -> 0.6854`), explicitly labeled as an experimental review-oriented mode rather than a medical diagnosis.
3. **Genuine Automatic Localization (`Phase D`)**: `SpatialTumorLocalizer` was trained on `train.csv` and evaluated on held-out `val.csv` (`Malignant R@0.3=0.2353`) and `test.csv` (`Malignant R@0.3=0.3333`) with zero LabelMe access. `D2_dual_full_pred_roi_160` outperformed `E6` on held-out test Macro F1 (`0.6226` vs `0.6071`), Malignant Precision (`0.4247` vs `0.3483`), PR-AUC (`0.7088`), and ECE (`0.0361`).
4. **Hardware-Constrained Work**: Higher-resolution (`192x192`, `224x224`), `DenseNet-121`, partial fine-tuning (`Phase B`), and pretrained `MobileNetV3SegUNet` (`Phase E`) hit the mandatory `85.0%` system RAM safety stop on this 8 GB host (`~80–89%` OS/desktop baseline usage) and are therefore **not claimed as completed or promoted**.
