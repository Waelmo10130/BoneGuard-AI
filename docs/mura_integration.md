# BoneGuard AI — Stanford MURA Auxiliary Pretraining Guide

> **Clinical & Dataset Boundary Notice:** Stanford MURA is an auxiliary **binary abnormality** radiograph dataset (`Normal = 0`, `Abnormal = 1`) used strictly for representation pretraining (`src/mura/`). MURA **`Abnormal`** labels must **NEVER** be mapped to BTXRD `Benign` or `Malignant`, and MURA images must **NEVER** be mixed into BTXRD `val.csv` or `test.csv`.

---

## 1. Current Repository Status

- **Local presence**: Audited `data/` (`outputs/reports/btxrd_dataset_audit.json`): **`mura_present: false`** (`0` MURA files are bundled in this repository).
- **Real MURA evaluation metrics**: **`not_measured`** (requires external Stanford AIMI registration and download).
- **Engineering verification**: `src/mura/` (`dataset.py`, `pretrain.py`, `evaluate.py`) and `configs/mura_pretrain.yaml` have been implemented and verified with synthetic `tmp_path` smoke tests (missing-data error + CLI exit code `2`, supervised & SSL pretraining, `--resume`, study-level evaluation, and backbone transfer into `BoneTumorClassifier.load_mura_backbone()`).

---

## 2. Registration, Licensing & Local Placement

Stanford MURA (Musculoskeletal Radiographs) is distributed by Stanford AIMI under a Research Use Agreement and cannot be redistributed in this repository:

1. Register and accept the Stanford AIMI Research Use Agreement at:
   - Dataset portal: [`https://aimi.stanford.edu/datasets/mura-msk-xrays`](https://aimi.stanford.edu/datasets/mura-msk-xrays)
   - Competition & structure docs: [`https://stanfordmlgroup.github.io/competitions/mura/`](https://stanfordmlgroup.github.io/competitions/mura/)
2. Extract `MURA-v1.1` to `data/raw/mura/MURA-v1.1/`:

```text
data/raw/mura/MURA-v1.1/
├── train_image_paths.csv
├── train_labeled_studies.csv
├── valid_image_paths.csv
├── valid_labeled_studies.csv
├── train/
│   ├── XR_ELBOW/
│   ├── XR_FINGER/
│   ├── XR_FOREARM/
│   ├── XR_HAND/
│   ├── XR_HUMERUS/
│   ├── XR_SHOULDER/
│   └── XR_WRIST/
└── valid/
    └── ...
```

If MURA files are missing when running `src.mura` modules, `load_mura_manifest` / `MURADataset` raises `MURADataMissingError` (CLI exit code `2`) and prints these exact registration URLs and expected directory paths.

---

## 3. Binary-Only & Zero-Leakage Protocol

1. **Binary Label Space (`MURA_CLASS_NAMES = ("Normal", "Abnormal")`)**:
   - `0 = Normal` (negative study), `1 = Abnormal` (positive study: fracture, hardware, degenerative change, lesion, etc.).
   - Because MURA "Abnormal" includes non-tumor abnormalities, treating MURA `Abnormal` as BTXRD `Benign` or `Malignant` is scientifically invalid and strictly prohibited.
2. **Strict Dataset Isolation**:
   - `src/mura/` reads exclusively from `data/raw/mura/MURA-v1.1/` and writes checkpoints/reports to `models/mura_*.pth` and `outputs/reports/mura_eval_report.json`.
   - `data/splits/{train,val,test}.csv` (BTXRD) are never touched or augmented with MURA images.
3. **Study-Level Evaluation**:
   - MURA provides multiple views per clinical study (`patient_id` + `study_id`). `aggregate_study_predictions` in [`src/mura/evaluate.py`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/src/mura/evaluate.py) averages per-image probabilities within each study and computes **study-level** AUROC, accuracy, Cohen's kappa, sensitivity, specificity, and confusion matrix.

---

## 4. Supported Pretraining Modes & Backbones

Configured in [`configs/mura_pretrain.yaml`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/configs/mura_pretrain.yaml):

- **Supported Backbones**: `efficientnet_b0`, `efficientnet_v2_s`, `resnet50`, `convnext_tiny`, `densenet121`.
- **Mode 1 — Supervised Binary Pretraining (`--mode supervised`)**: Trains `MURAPretrainModel` with class-weighted `BCEWithLogitsLoss` on MURA `Normal` vs `Abnormal`.
- **Mode 2 — Self-Supervised Contrastive Pretraining (`--mode ssl`)**: SimCLR-style contrastive representation learning using normalized temperature-scaled cross-entropy (`nt_xent_loss`, default `temperature=0.2`, `projection_dim=128`) without needing binary labels during representation learning.
- **Interrupted Training Recovery**: Saves `models/last_mura_pretrained.pth` every epoch and resumes cleanly via `--resume`.
- **Backbone Export Format (`boneguard_mura_backbone_v1`)**: `export_mura_backbone` strips the binary/projection head and saves:
  ```python
  {
      "format": "boneguard_mura_backbone_v1",
      "backbone": "<backbone_name>",
      "feature_dim": <int>,
      "mode": "supervised" | "ssl",
      "backbone_state_dict": <head-free torchvision feature state_dict>,
  }
  ```

---

## 5. CLI Commands (Pretraining -> Study Eval -> BTXRD Transfer)

```bash
# 1a. Supervised auxiliary pretraining on MURA
python -m src.mura.pretrain --config configs/mura_pretrain.yaml --mode supervised --backbone densenet121 --export-backbone models/mura_backbone.pth

# 1b. OR Self-supervised contrastive pretraining on MURA
python -m src.mura.pretrain --config configs/mura_pretrain.yaml --mode ssl --backbone densenet121 --export-backbone models/mura_backbone.pth

# 2. Resume interrupted MURA pretraining
python -m src.mura.pretrain --config configs/mura_pretrain.yaml --resume models/last_mura_pretrained.pth

# 3. Study-level evaluation on MURA valid split
python -m src.mura.evaluate --checkpoint models/mura_pretrained.pth --mura-dir data/raw/mura/MURA-v1.1 --output outputs/reports/mura_eval_report.json

# 4. Transfer exported musculoskeletal backbone into BTXRD 3-class fine-tuning
python -m src.classification.train --config configs/classification.yaml --backbone densenet121 --mura-backbone models/mura_backbone.pth
```

See [`notebooks/03_mura_auxiliary_pretraining.ipynb`](file:///c:/Users/Hassan/Desktop/BoneGuard-AI/notebooks/03_mura_auxiliary_pretraining.ipynb) for an interactive walkthrough.
