# BoneGuard AI — Local CPU Experiment Plan

## 1. Objectives & Constraints

Execute a sequential, reproducible, memory-safe experimental ladder on Windows CPU (`Intel Core i5-6300U`, `7.89 GiB` RAM, CPU-only PyTorch with `torch.set_num_threads(2)`, `torch.set_num_interop_threads(1)`, `num_workers=0`, `pin_memory=False`) using active leak-free BTXRD splits (`train=2,620`, `val=561`, `test=561`; 4 conflicting duplicates quarantined).

Model selection and hyperparameter tuning use **`val.csv` ONLY**. The held-out **`test.csv`** split remains untouched until final locked evaluation (`scripts/evaluate_all.py --split test --final`).

---

## 2. Controlled Imbalance Loss Comparison (on E1 Baseline)

Using `MobileNetV3-Small` frozen `160x160` features (`576`-dim + `128`-dim MLP head, `seed=42`):

1. `E1_loss_ce`: Standard Cross-Entropy
2. `E1_loss_weighted_ce_sqrt`: Square-root smoothed class-weighted Cross-Entropy
3. `E1_loss_effective_num`: Class-balanced effective-number weighting (`beta=0.999`)
4. `E1_loss_focal_sqrt`: Focal Loss (`gamma=2.0`) with `sqrt` weights

Selection priority: **Balanced Accuracy**, **Macro F1**, and **Malignant Recall** (minimizing malignant false negatives and Malignant-to-Normal errors).

---

## 3. Sequential Experiment Matrix (E1–E7)

| ID | Model / Configuration | Input Mode | Purpose |
|---|---|---|---|
| **E1** | MobileNetV3-Small frozen features + winning loss | `REAL_FULL_IMAGE` (`160x160`) | Primary CPU baseline |
| **E2** | MobileNetV3-Small frozen + `clinical_11d` metadata | `REAL_FULL_IMAGE` (`160x160`) | Measure hospital-free, site-leak-free metadata contribution |
| **E3** | MobileNetV3-Small frozen + Oracle ROI (`25%` margin / `80%` normal center crop) | `ORACLE_ROI — GROUND_TRUTH_ANNOTATIONS_AVAILABLE` | Measure ground-truth lesion localization upper bound |
| **E3b** | MobileNetV3-Small frozen + Oracle ROI + `clinical_11d` metadata | `ORACLE_ROI — GROUND_TRUTH_ANNOTATIONS_AVAILABLE` | Combined Oracle ROI + clean clinical metadata |
| **E4** | EfficientNet-B0 frozen features | `REAL_FULL_IMAGE` (`160x160`) | Backbone comparison |
| **E4_meta** | EfficientNet-B0 frozen + `clinical_11d` metadata | `REAL_FULL_IMAGE` (`160x160`) | Backbone + metadata comparison |
| **E5** | MobileNetV3-Small partial fine-tuning (final 2 backbone blocks + head) | `REAL_FULL_IMAGE` (`160x160`) | Evaluate gentle CPU fine-tuning (`lr=1e-4`, `bs=4`, early stopping) |
| **E6** | Best real full-image model + validation Temperature Scaling | `REAL_FULL_IMAGE` (`160x160`) | Calibrate probabilities (NLL, Brier, ECE) without touching test |
| **E7** | Optional 50/50 ensemble (MobileNetV3-Small + EfficientNet-B0) | `REAL_FULL_IMAGE` (`160x160`) | Retain only if validation Balanced Accuracy / Macro F1 improves |

---

## 4. Segmentation & Detection CPU Plan

- **Segmentation**: `PurePyTorchUNet` (`base_channels=8`, `128x128`, `batch_size=1`, `BCE + Dice` loss, valid tumor masks only `n=1,305` train, early stopping, atomic per-epoch checkpoints). Benchmarked at ~`5.17 min/epoch`; run feasible epoch budget (`3–4` epochs) and evaluate on both tumor-only and all-samples (including empty normal masks).
- **Detection**: Verify `ultralytics` installation and CPU feasibility (`320x320`, `bs=1`, `cache=False`). If `ultralytics` is absent or CPU runtime is prohibitive, preserve all `3,742` detection annotations in `data/processed/detection/`, provide manual ROI support, and honestly report detection as **`NOT TRAINED`**.
