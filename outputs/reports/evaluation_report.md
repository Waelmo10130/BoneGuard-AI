# BoneGuard AI Evaluation Report

- **Generated (UTC)**: `2026-11-26T11:31:03.242330+00:00`
- **Supported Modality**: `xray`
- **Clinical Disclaimer**: Grad-CAM visualizes model sensitivity to image regions and is NOT proof of a medically correct diagnosis or tumor boundary. Clinical decisions must be made by qualified medical professionals.

---

## A. Actual Measured Metrics

### 1. Classification (BTXRD Radiographs)
- **Samples Evaluated**: `561`
- **Accuracy**: `0.6702`
- **Macro Precision / Recall / F1**: `0.6003` / `0.6453` / `0.6071`
- **Weighted Precision / Recall / F1**: `0.6936` / `0.6702` / `0.6739`
- **Macro OvR AUROC**: `0.8420`
- **Macro PR-AUC**: `0.6972`
- **Malignant Sensitivity**: `0.6078`
- **Malignant False Negatives (Count / Rate)**: `20` / `0.3922`

| Class | Support | Precision | Sensitivity (Recall) | Specificity | F1 | AUROC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 281 | 0.7441 | 0.7865 | 0.7286 | 0.7647 | 0.8452 | 0.8281 |
| Benign | 229 | 0.7086 | 0.5415 | 0.8464 | 0.6139 | 0.8026 | 0.7658 |
| Malignant | 51 | 0.3483 | 0.6078 | 0.8863 | 0.4429 | 0.8782 | 0.4976 |

### 2. Tumor Detection
- **Status**: `not_measured` — Not trained locally due to CPU/dependency constraints.

### 3. Tumor Segmentation
- **Samples Evaluated**: `561`
- **Dice Mean**: `0.1623`
- **IoU (Jaccard) Mean**: `0.1447`
- **Pixel Precision Mean**: `0.1634`
- **Pixel Recall Mean**: `0.2104`
- **HD95 Mean / Median**: `31.5841` / `N/A`
- **Positive-GT Subset (`n=277`)**: Dice=`0.1049`, IoU=`0.0692`, HD95=`41.7303`

### 4. Dataset Inspection (BTXRD Raw Dataset)
- **Metadata Rows / Images / Annotations**: `3746` / `3746` / `1867`
- **Invalid / Missing / Orphan Images**: `0` / `0` / `0`
- **3-Class Distribution**: Normal=`1879`, Benign=`1525`, Malignant=`342`
- **Duplicates Detected**: `21` exact SHA-256 pairs, `16` near-duplicate pHash pairs

### 5. Leak-Free Splitting (`data/splits/`)
- **Strategy / Seed / Unique Groups**: `duplicate_and_series` / `42` / `1801`
- **Verified Zero Leakage**: `True` (group overlap=`0`, SHA-256 cross-split=`0`, dHash cross-split=`0`)
- **Split Sizes (train / val / test)**: `2620` / `561` / `561`

### 6. Detection Dataset Preparation (`data/processed/detection/`)
- **Class Mode**: `superclass_2` (`{'0': 'Benign', '1': 'Malignant'}`)
- **Exported Images / Tumor Images / Normal Empty**: `3742` / `1865` / `1877`
- **Total Boxes (Benign / Malignant)**: `2322` (`1978` / `344`)
- **Skipped Invalid Images / Boxes**: `0` / `0`

### 7. Hardware & CPU Timing Benchmarks
- **reason**: `None`
- **generated_at_utc**: `2026-11-26T10:38:00.612748+00:00`
- **hardware**: `{"device_type": "cpu", "device_name": "Intel64 Family 6 Model 78 Stepping 3, GenuineIntel", "cuda_available": false, "mps_available": false, "device_count": 0, "cuda_version": null, "total_vram_gb": null, "free_vram_gb": null, "system_ram_total_gb": 7.89, "system_ram_available_gb": 2.05, "cpu_count": 4}`
- **cpu_env**: `{"device": "cpu", "torch_num_threads": 2, "torch_num_interop_threads": 1, "interop_applied": true, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}`
- **memory_start**: `{"ram_total_gb": 7.886, "ram_available_gb": 2.049, "ram_used_percent": 74.0, "process_rss_mb": 366.98}`
- **memory_end**: `{"ram_total_gb": 7.886, "ram_available_gb": 2.208, "ram_used_percent": 72.0, "process_rss_mb": 434.95}`
- **resource_monitor**: `{"warn_ram_percent": 80.0, "stop_ram_percent": 85.0, "min_available_ram_mb": 350.0, "peak_ram_percent": 72.0, "peak_rss_mb": 434.95, "warnings_emitted": 0, "final_snapshot": {"ram_total_gb": 7.886, "ram_available_gb": 2.208, "ram_used_percent": 72.0, "process_rss_mb": 434.95}}`
- **dataset_counts**: `{"train_active": 2620, "val_active": 561, "train_plus_val": 3181, "seg_train_tumor_only": 1305}`
- **benchmarks**: `{"decode_and_resize_160x160": {"samples": 32, "elapsed_sec": 2.605, "ms_per_image": 81.4, "est_one_time_cache_min": 4.32}, "mobilenet_v3_small_frozen_160x160_bs2": {"samples": 32, "elapsed_sec": 0.692, "ms_per_image": 21.63, "est_feature_extract_min": 1.15, "feasible_locally": true}, "mobilenet_v3_small_partial_finetune_160x160_bs2": {"samples": 8, "elapsed_sec": 0.388, "ms_per_image": 48.45, "est_epoch_min_cached": 2.12, "feasible_locally": true}, "efficientnet_b0_frozen_160x160_bs2": {"samples": 32, "elapsed_sec": 1.686, "ms_per_image": 52.67, "est_feature_extract_min": 2.79, "feasible_locally": true}, "segmentation_pure_unet_bc8_128x128_bs1": {"samples": 16, "elapsed_sec": 3.806, "ms_per_image": 237.88, "est_epoch_min_tumor_only": 5.17, "feasible_locally": true}, "detection_yolov8_cpu": {"installed": false, "reason": "No module named 'ultralytics'", "training_feasible": false, "note": "ultralytics is not installed in .venv and CPU YOLOv8 training is prohibitive on 2-core i5-6300U; detection remains NOT TRAINED."}}`

---

## B. Illustrative Examples & Visual Artifacts

> Visualizations and Grad-CAM overlays are illustrative only and are NOT proof of a medically correct diagnosis.

- **class_distribution**: `outputs\figures\class_distribution.png` — Illustrative visual artifact generated from pipeline outputs.
- **detection_gt_verification**: `outputs\figures\detection_gt_verification.png` — Illustrative visual artifact generated from pipeline outputs.
- **image_dimensions_distribution**: `outputs\figures\image_dimensions_distribution.png` — Illustrative visual artifact generated from pipeline outputs.
- **sample_grid**: `outputs\figures\sample_grid.png` — Illustrative visual artifact generated from pipeline outputs.
- **segmentation_comparison**: `outputs\figures\segmentation_comparison.png` — Illustrative visual artifact generated from pipeline outputs.

---

## C. Missing or Unvalidated Capabilities

- **MRI Bone Tumor Analysis** (`not_implemented / unvalidated`): No MRI dataset, preprocessing, or trained model exists in this pipeline. X-ray models must never be run on MRI inputs.
- **CT Bone Tumor Analysis** (`not_implemented / unvalidated`): No CT dataset, volumetric preprocessing, or trained model exists in this pipeline. X-ray models must never be run on CT inputs.
- **Patient-Level Identity Guarantee (BTXRD)** (`dataset_limitation`): BTXRD metadata does not provide true patient IDs; splitting relies on exact/perceptual image hashing plus heuristic contiguous demographic/site grouping.
- **Prospective Clinical & External Multi-Center Validation** (`unvalidated`): Pipeline is a research/engineering decision-support prototype and has not undergone prospective clinical trials or regulatory clearance.
- **Radiograph Tumor Detection Evaluation** (`not_measured`): Not trained locally due to CPU/dependency constraints.
