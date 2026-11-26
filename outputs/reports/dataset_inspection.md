# BoneGuard AI — BTXRD Dataset Inspection Report

## 1. Integrity & Counts
- **Metadata rows (`dataset.xlsx`)**: 3746
- **Images on disk (`data/raw/images/`)**: 3746
- **Annotations on disk (`data/raw/Annotations/`)**: 1867
- **Missing images**: 0
- **Orphan images**: 0
- **Invalid/corrupt images**: 0
- **Image color modes**: {'L': 2895, 'RGB': 851}
- **EXIF orientations**: {'None': 3501, '1': 245}

## 2. Class & Subtype Distribution
- **Normal**: 1879 (50.16%)
- **Benign**: 1525 (40.71%)
- **Malignant**: 342 (9.13%)

### Subtypes (Multi-label flag sums)
- `osteochondroma`: 754
- `multiple osteochondromas`: 263
- `simple bone cyst`: 206
- `giant cell tumor`: 93
- `osteofibroma`: 44
- `synovial osteochondroma`: 51
- `other bt`: 115
- `osteosarcoma`: 297
- `other mt`: 45

## 3. Image Dimensions Summary
- **Width (px)**: {'min': 153.0, 'p05': 533.0, 'median': 1612.0, 'mean': 1629.41, 'p95': 2800.0, 'max': 3594.0}
- **Height (px)**: {'min': 311.0, 'p05': 769.0, 'median': 2256.0, 'mean': 2128.57, 'p95': 3408.0, 'max': 4881.0}
- **Aspect ratio (W/H)**: {'min': 0.22, 'p05': 0.46, 'median': 0.76, 'mean': 0.8, 'p95': 1.28, 'max': 2.86}

## 4. Annotation Statistics
- **Annotated images**: 1867 (all tumor=1)
- **Unannotated images**: 1879 (all normal)
- **Shape types**: {'rectangle': 2324, 'polygon': 2318}
- **Validation warnings**: 0

## 5. Duplicate & Near-Duplicate Report
- **Exact SHA-256 pairs**: 21
- **Near-duplicate dHash pairs (Hamming <= 4)**: 16
- **Full pair table**: `outputs/reports/duplicate_report.csv`

## 6. Patient Identifier Limitation
- No patient_id column exists in dataset.xlsx; multi-view consecutive studies share (center, age, gender, target_3class, anatomical_region).

## 7. Generated Figures
- `outputs/figures/class_distribution.png`
- `outputs/figures/image_dimensions_distribution.png`
- `outputs/figures/sample_grid.png`
