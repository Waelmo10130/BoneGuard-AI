# BoneGuard AI — Local CPU Training & Evaluation Results

All experiments below were executed **100% locally on CPU** on the target Windows machine (no cloud GPU, no Colab, no simulated results).

---

## 1. Hardware & Execution Environment

| Property | Measured Value |
|---|---|
| Operating System | Windows |
| CPU | Intel Core i5-6300U (`Intel64 Family 6 Model 78 Stepping 3`, 4 logical threads) |
| NVIDIA / CUDA GPU | None (`cuda_available=False`, CPU-only PyTorch `2.15.0+cpu`) |
| System RAM | `7.89 GiB` (`~1.5–2.2 GiB` available under normal Windows load) |
| Thread Configuration | `torch.set_num_threads(2)`, `torch.set_num_interop_threads(1)`, `OMP=2`, `MKL=2`, `OPENBLAS=1` |
| DataLoader Config | `num_workers=0`, `pin_memory=False`, disk-backed `160x160` PNG & `.npz` feature caches |
| RAM Guardrails | Warning at `80.0%` RAM, graceful checkpoint & stop at `85.0%` RAM (`ResourceMonitor`) |
| Peak Observed RAM | `80.0%` (`583.12 MB` RSS) during classification; `82.1%` (`542.92 MB` RSS) at segmentation finish (`0` hard stops) |

---

## 2. Quarantine Enforcement & Data Integrity

Audited via `python -m src.data.quarantine_audit` (`outputs/reports/quarantine_enforcement_report.json`):

- **Status**: `PASS`
- **Raw dataset**: `3,746` images -> **4 conflicting-duplicate images quarantined**:
  `IMG000591.jpeg`, `IMG000707.jpeg`, `IMG003346.jpeg`, `IMG003456.jpeg`
- **Active dataset**: `3,742` images (`train=2,620`, `val=561`, `test=561`)
- **Detection manifest (`data/processed/detection/`)**: `3,742` images and `3,742` labels (`0` quarantined images). Earlier audit reports (`outputs/reports/btxrd_dataset_audit.json`, earlier `evaluation_report.json`) referenced the pre-quarantine `3,746` count.
- **Leakage check**: `0` cross-split group overlaps, `0` SHA-256 duplicates, `0` near-dHash duplicates (`verified_zero_leakage=true`).
- **Patient-ID caveat**: The BTXRD spreadsheet (`dataset.xlsx`) contains **no verified `patient_id` column**; separation is verified at the duplicate / perceptual-hash / contiguous-series group level, **not** verified patient-level separation.

### Metadata Leakage & Shortcut Audit (`clinical_11d`)

Investigation of `outputs/reports/metadata_shortcut_audit.json` and `data/splits/*.csv` confirmed two severe metadata risks:
1. **`anatomical_site` (15 bone/joint indicators)**: Populated as `'unspecified'` (all zeros) for **100.0% of Normal** cases and populated for **100.0% of Tumor** cases, giving a metadata-only model `83.60%` validation accuracy without viewing an X-ray (`100%` Normal separation).
2. **`center` (hospital ID 1/2/3)**: Strong class-prevalence skew (Center 3 has only `18/181` Normal in train).

Therefore, our primary local classifier uses **`clinical_11d`** (`age_norm`, `age_missing`, `gender[3]`, `anatomical_region[3]`, `view_type[3]`), fitted strictly on `train.csv` (`age_mean=35.4214`, `age_std=20.8589`), excluding both `center` and `anatomical_site`.

---

## 3. Classification Experiments (E1–E7, Validation n=561)

Measured from `outputs/reports/classification_comparison.csv` (160x160 resolution, frozen disk-cached features unless noted):

| Exp | Model / Mode | Input Mode | Metadata | Loss / Weight | Acc | Bal Acc | Macro F1 | AUROC | PR-AUC | Mal Rec | Mal FN | Mal->Norm | ECE | Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `E1_loss_ce` | MobileNetV3-Small | `REAL_FULL_IMAGE` | No | CE (`none`) | 0.6898 | 0.6099 | 0.6333 | 0.8029 | 0.6833 | 0.4118 | 30 | 13 | 0.0918 | 24.0 |
| `E1_loss_weighted_ce_sqrt` | MobileNetV3-Small | `REAL_FULL_IMAGE` | No | W-CE (`sqrt`) | 0.6613 | 0.6370 | 0.6158 | 0.8071 | 0.6733 | 0.5882 | 21 | 8 | 0.0400 | 12.8 |
| `E1` / `E1_loss_effective_num` | MobileNetV3-Small | `REAL_FULL_IMAGE` | No | W-CE (`eff_num`) | 0.6934 | 0.6605 | 0.6449 | 0.8026 | 0.6862 | 0.5882 | 21 | 11 | 0.0768 | 25.4 |
| `E1_loss_focal_sqrt` | MobileNetV3-Small | `REAL_FULL_IMAGE` | No | Focal (`gamma=2`) | 0.6578 | 0.6321 | 0.5911 | 0.7875 | 0.6572 | 0.6078 | 20 | 12 | 0.1425 | 10.7 |
| `E2` | MobileNetV3-Small | `REAL_FULL_IMAGE` | `clinical_11d` | W-CE (`eff_num`) | 0.6898 | 0.6589 | 0.6346 | 0.8107 | 0.6655 | 0.5882 | 21 | 8 | 0.0848 | 24.0 |
| `E3` | MobileNetV3-Small | `ORACLE_ROI` | No | W-CE (`eff_num`) | 0.9234 | 0.8674 | 0.8629 | 0.9759 | 0.9056 | 0.7255 | 14 | 1 | 0.0636 | 13.9 |
| `E3b` | MobileNetV3-Small | `ORACLE_ROI` | `clinical_11d` | W-CE (`eff_num`) | **0.9430** | **0.8941** | **0.8921** | **0.9857** | **0.9363** | **0.7647** | **12** | **1** | 0.0593 | 31.9 |
| `E4` | EfficientNet-B0 | `REAL_FULL_IMAGE` | No | W-CE (`eff_num`) | 0.7041 | 0.6684 | 0.6497 | 0.8311 | 0.6749 | 0.5882 | 21 | 6 | 0.0835 | 19.8 |
| `E4_meta` | EfficientNet-B0 | `REAL_FULL_IMAGE` | `clinical_11d` | W-CE (`eff_num`) | 0.6881 | **0.6925** | 0.6372 | 0.8401 | 0.6914 | **0.7255** | **14** | **3** | **0.0445** | 15.0 |
| `E5` | MobileNetV3-Small (partial FT 2 blks, 3 ep) | `REAL_FULL_IMAGE` | No | W-CE (`eff_num`) | 0.6417 | 0.5560 | 0.5574 | 0.7890 | 0.6126 | 0.3333 | 34 | 16 | 0.0618 | 238.1 |
| **`E6` (Promoted)** | **EfficientNet-B0 + Temp (`T=1.100`)** | `REAL_FULL_IMAGE` | `clinical_11d` | W-CE (`eff_num`) | 0.6881 | **0.6925** | 0.6372 | 0.8398 | 0.6918 | **0.7255** | **14** | **3** | 0.0486 | 0.1 |
| `E7` (not retained) | 50/50 Ensemble (`E1` + `E4_meta`) | `REAL_FULL_IMAGE` | Mixed | — | 0.6934 | 0.6653 | 0.6376 | 0.8549 | 0.7429 | 0.6078 | 20 | 8 | 0.0496 | 0.05 |

### Key Validation Takeaways
1. **Effective-Number Weighting** (`E1_loss_effective_num`) achieved the best full-image validation selection score (`0.6548`) among loss ablations and lifted Malignant recall from `0.4118` (unweighted CE) to `0.5882`.
2. **EfficientNet-B0 + `clinical_11d` (`E4_meta`)** was the strongest real full-image candidate (`Bal Acc 0.6925`, `Malignant Sensitivity 0.7255`, `Mal->Norm` reduced to `3`), and validation Temperature Scaling (`E6`, `T=1.100`) improved validation NLL (`0.7760 -> 0.7741`) without changing class predictions.
3. **Partial Fine-Tuning (`E5`)** ran only 3 CPU epochs (`238.1s`) and underperformed frozen cached heads (`Bal Acc 0.5560` vs `0.6605`), so it was not promoted.
4. **Ensemble (`E7`)** improved AUROC (`0.8549`) and PR-AUC (`0.7429`) but lowered Balanced Accuracy (`0.6653`) and Malignant Recall (`0.6078`), so it was not retained (`retained=False`).
5. **Oracle ROI (`E3` & `E3b`)**: Using ground-truth LabelMe lesion crops (+25% margin) / 80% center crops for Normal drove `E3b` to `94.30%` accuracy / `0.9857` AUROC / `0.8921` Macro F1 — confirming the BTXRD literature insight that **lesion localization**, not backbone capacity alone, explains the gap between ~69% whole-image and >90% ROI accuracy. This mode requires ground-truth boxes and is **not** automatic end-to-end detection.

---

## 4. Held-Out Test Set Evaluation (n=561, Evaluated Once)

Measured from `outputs/reports/evaluation_test_final_report.json`:

| Pipeline / Mode | Checkpoint | Acc | Bal Acc | Macro F1 | AUROC Macro | PR-AUC Macro | Mal Sens | Mal FN | Mal->Norm | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| **Classification (`REAL_FULL_IMAGE`)** | `models/best_classifier.pth` (`E6`) | **0.6702** | **0.6453** | **0.6071** | **0.8420** | **0.6972** | **0.6078** (31/51) | **20** | **6** | **0.0566** |
| **Classification (`ORACLE_ROI — GROUND_TRUTH_ANNOTATIONS_AVAILABLE`)** | `outputs/checkpoints/E3b/best_classifier.pth` | **0.9234** | **0.8527** | **0.8540** | **0.9691** | **0.8959** | **0.6667** (34/51) | **17** | **0** | **0.0517** |

Test Confusion Matrix (`REAL_FULL_IMAGE`, `E6`):
`[[221, 37, 23], [70, 124, 35], [6, 14, 31]]`

Test Confusion Matrix (`ORACLE_ROI`, `E3b`):
`[[275, 6, 0], [4, 209, 16], [0, 17, 34]]`

---

## 5. Segmentation & Detection Status

### Segmentation (Trained Locally on CPU)
- **Model**: `PurePyTorchUNet` (`base_channels=8`, `128x128`, `batch_size=1`, `grad_accum=2`, `epochs=3`, `tumor-only` train split `1,305` samples, `824.82s` total train time).
- **Checkpoint**: `models/best_segmenter.pth`
- **Validation (`n=561`)**: All-sample Dice `0.1570`, IoU `0.1398`, HD95 `33.23`; Tumor-only (`n=280`) Dice `0.0932`, IoU `0.0586`; Normal-empty (`n=281`) Dice `0.2206`.
- **Held-Out Test (`n=561`)**: All-sample Dice `0.1623`, IoU `0.1447`, HD95 `31.58`; Tumor-only (`n=277`) Dice `0.1049`, IoU `0.0692`; Normal-empty (`n=284`) Dice `0.2183`.
- **Honest Assessment**: Only 3 CPU epochs with an 8-channel U-Net at 128x128 resolution are feasible without multi-hour runs on i5-6300U; this provides a real working CPU baseline, **not** clinical-grade tumor delineation.

### Detection (NOT TRAINED)
- **Status**: `NOT_TRAINED`
- **Reason**: `ultralytics` is not installed in `.venv` and multi-epoch YOLOv8 training at >=320px on a 2-core CPU is impractical (`outputs/reports/local_cpu_benchmark.json`). All `3,742` quarantine-verified YOLO annotations (`2,322` bounding boxes) remain prepared in `data/processed/detection/`.

---

## 6. CPU Export & Inference Latency (`scripts/export_cpu_model.py`)

- **Source checkpoint**: `models/best_classifier.pth` (`16.94 MB`, `efficientnet_b0`, `160x160`, metadata fusion `True`)
- **Eager PyTorch CPU batch=1 latency**: `63.08 ms`
- **TorchScript CPU export (`outputs/models/best_classifier_cpu.pt`, `17.36 MB`)**: `46.92 ms` (`max_abs_diff=0.0`, `equivalence_passed=True`)
- **ONNX**: Not exported (`onnx` / `onnxruntime` not installed in `.venv`).
