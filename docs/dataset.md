# BoneGuard AI — Dataset Documentation (BTXRD)

## 1. Dataset Source & Citation

BoneGuard AI uses the **BTXRD (Bone Tumor X-Ray Radiograph)** dataset hosted on Figshare:

- **Repository / DOI**: [https://doi.org/10.6084/m9.figshare.27865398](https://doi.org/10.6084/m9.figshare.27865398)
- **Modality**: Plain digital X-ray radiographs (2D projection radiography) of upper limb, lower limb, and pelvis skeletal sites across 3 clinical centers.
- **Scope**: Active scope in BoneGuard AI is **X-ray radiographs only**.

> When using this codebase or dataset, please cite the original BTXRD dataset authors and Figshare DOI (`https://doi.org/10.6084/m9.figshare.27865398`) in accordance with the dataset's license terms.

---

## 2. Local Placement Instructions

Place the raw BTXRD files (read-only) under `data/raw/` using the exact directory layout below:

```text
data/
  └── raw/
      ├── dataset.xlsx          # Metadata & labels spreadsheet (Sheet1)
      ├── images/               # 3,746 radiograph images (.jpeg / .jpg)
      │   ├── IMG000001.jpeg
      │   ├── ...
      │   └── IMG003746.jpg
      └── Annotations/          # 1,867 LabelMe JSON files (matching tumor=1 images)
          ├── IMG000001.json
          ├── ...
          └── ...
```

Notes from `src/data/annotations.py` (`load_metadata_table`):
- The loader searches `data/raw/` for `*.xlsx` first (reading `sheet_name=0`) and falls back to `*.csv` if no `.xlsx` is present.
- Office temporary lockfiles (`~$*`, such as `~$dataset(total).xlsx`) are automatically ignored.
- `data/raw/` is strictly **read-only** across all BoneGuard AI scripts; processed outputs are written only to `data/splits/`, `data/processed/`, and `outputs/`.

---

## 3. Observed Raw Dataset Inventory & Schema

Direct inspection of `data/raw/` verified the following exact inventory:

### 3.1 File Counts & Pairing Integrity
- **`dataset.xlsx`**: `553,439` bytes; `Sheet1` contains **3,746 data rows** + 1 header row (`Sheet2` and `Sheet3` are empty).
- **`images/`**: **3,746 image files** (`3,719` `.jpeg` + `27` `.jpg`), with an exact **1-to-1 match** against `dataset.xlsx["image_id"]` (`0` missing, `0` extra).
- **`Annotations/`**: **1,867 LabelMe `.json` files**, with an exact **1-to-1 match** against all `tumor=1` rows (`0` `imagePath` filename mismatches). All **1,879** `tumor=0` (normal) rows have no JSON annotation file.

### 3.2 Metadata & Target Schema (37 Columns, 0 Nulls)
All 37 columns in `dataset.xlsx` (`image_id` through `oblique`) contain **0 missing values**:

| Column Group | Exact Columns & Observed Values / Counts |
| :--- | :--- |
| **Identifier** | `image_id` (`IMG000001.jpeg` .. `IMG003746.jpg`, 3,746 unique) |
| **Clinical Metadata** | `center` (`1`: 2,938; `2`: 549; `3`: 259), `age` (87 unique values), `gender` (`F`: 1,648; `M`: 2,098) |
| **Radiograph View (3)** | `frontal` (2,181), `lateral` (1,269), `oblique` (296) |
| **Anatomical Region (3)** | `upper limb` (1,124), `lower limb` (2,406), `pelvis` (216) |
| **Anatomical Sites (15)** | `hand` (97), `ulna` (62), `radius` (73), `humerus` (235), `foot` (93), `tibia` (630), `fibula` (259), `femur` (592), `hip bone` (69), `ankle-joint` (4), `knee-joint` (37), `hip-joint` (3), `wrist-joint` (0), `elbow-joint` (5), `shoulder-joint` (12) |
| **Superclass Flags (3)** | `tumor`, `benign`, `malignant` — mutually exclusive at the 3-class level:<br>• **Normal** (`tumor=0, benign=0, malignant=0`): **1,879** (50.16%)<br>• **Benign** (`tumor=1, benign=1, malignant=0`): **1,525** (40.71%)<br>• **Malignant** (`tumor=1, benign=0, malignant=1`): **342** (9.13%) |
| **Tumor Subtypes (9)** | **Benign subtypes (7)**: `osteochondroma` (754), `multiple osteochondromas` (263), `simple bone cyst` (206), `giant cell tumor` (93), `osteofibroma` (44), `synovial osteochondroma` (51), `other bt` (115)<br>**Malignant subtypes (2)**: `osteosarcoma` (297), `other mt` (45) |

> **Multi-label Subtype Edge Case**: `IMG001276.jpeg` has **two** active subtype flags (`osteochondroma=1` and `synovial osteochondroma=1`, `benign=1`). In `src/data/annotations.py`, `all_subtypes` preserves `"osteochondroma;synovial osteochondroma"` while `primary_subtype` selects the first active flag (`osteochondroma`) for single-label stratification.

### 3.3 LabelMe JSON Annotation Structure (`Annotations/`)
- **Top-level keys**: `version`, `flags`, `shapes`, `imagePath`, `imageData`, `imageHeight`, `imageWidth`.
  - `imageData` is `null` in 1,865 files and contains non-null base64 image data in 2 files (`IMG000163.json`, `IMG000164.json`).
- **Shapes across 1,867 JSON files**: **2,324 `rectangle`** shapes and **2,318 `polygon`** shapes (8 files have unequal rectangle vs. polygon counts).
- **Shape label counts** (matching the 9 subtype names):
  - `osteochondroma`: 1,612
  - `multiple osteochondromas`: 1,288
  - `osteosarcoma`: 596
  - `simple bone cyst`: 412
  - `other bt`: 252
  - `giant cell tumor`: 188
  - `synovial osteochondroma`: 110
  - `osteofibroma`: 92
  - `other mt`: 92

---

## 4. Missing Patient ID Limitation & Multi-View Grouping Strategy

### 4.1 Limitation
**`dataset.xlsx` does NOT contain an explicit `patient_id` column.**
However, consecutive `image_id` rows frequently share identical clinical metadata `(center, age, gender)` with complementary radiographic views (`frontal`, `lateral`, `oblique`). For example:
- `IMG000002.jpeg` (`frontal`) and `IMG000003.jpeg` (`lateral`) both have `center=1, age=12, gender=M, tibia=1, osteosarcoma=1`.

Naive random image-level splitting would place different views of the same patient/lesion into both `train` and `test`, inflating validation and test metrics via data leakage. Across the raw table, consecutive `(center, age, gender)` runs form 1,199 contiguous groups (max run size 31).

### 4.2 BoneGuard AI Mitigation (`src/data/splitting.py`)
To minimize study-level leakage without true patient IDs, `assign_leakage_groups()` builds connected components via `UnionFind` combining three signals:
1. **Exact file duplicates**: identical SHA-256 digest.
2. **Perceptual near-duplicates**: 64-bit dHash pairs with Hamming distance `<= 4` (configurable via `--dhash-threshold`).
3. **Consecutive clinical-series grouping** (`group_strategy="duplicate_and_series"`): consecutive `image_id` rows sharing `(center, age, gender, target_3class, anatomical_region)`.

All images belonging to a `group_id` are assigned together to `train` (70%), `val` (15%), or `test` (15%) via `stratified_group_split()`, followed by `verify_zero_leakage()`. Because consecutive clinical signatures are a heuristic rather than a hospital MRN/DICOM `PatientID`, repeat visits by the same patient appearing at non-adjacent `image_id` indices with changed age or different anatomical regions cannot be guaranteed to be linked.

### 4.3 Measured Inspection & Split Statistics (`outputs/reports/dataset_inspection.json`, `data/splits/split_summary.json`)
Running `python -m src.data.inspect_dataset` and `python -m src.data.splitting` produced the following measured dataset & split metrics:
- **Image Integrity & Modes**: `3,746` valid images (`0` invalid, `0` missing, `0` orphan); `2,895` grayscale (`L`, 1-channel) and `851` `RGB` (3-channel); EXIF orientation `None` (`3,501`) / `1` (`245`).
- **Image Dimensions (px)**:
  - Width: min `153`, median `1,612`, mean `1,629.41`, max `3,594`
  - Height: min `311`, median `2,256`, mean `2,128.57`, max `4,881`
  - Aspect ratio (`W/H`): min `0.22`, median `0.76`, mean `0.80`, max `2.86`
- **Age Summary (years)**: min `1.0`, p05 `7.0`, median `34.0`, mean `35.29`, p95 `71.0`, max `88.0`.
- **Annotation Statistics**: `0` validation warnings; rectangles per annotated image median `1.0` (max `10.0`); polygons per annotated image median `1.0` (max `9.0`); relative bounding-box area median `0.01` (mean `0.03`, max `0.30`).
- **Duplicate Audit (`dhash_threshold=4`)**: `21` exact SHA-256 duplicate pairs + `16` near-duplicate dHash pairs (`37` pairs total).
- **Leak-Free Split (`seed=42`, `group_strategy="duplicate_and_series"`, `1,801` unique groups)**:
  - `train`: **2,622** images (`69.99%`, `1,259` groups, `1,306` annotated) — Normal `1,316`, Benign `1,066`, Malignant `240`
  - `val`: **562** images (`15.00%`, `272` groups, `281` annotated) — Normal `281`, Benign `230`, Malignant `51`
  - `test`: **562** images (`15.00%`, `270` groups, `280` annotated) — Normal `282`, Benign `229`, Malignant `51`
  - **Leakage Verification**: `group_overlap_count=0`, `sha256_cross_split_count=0`, `near_dhash_cross_split_count=0`, `verified_zero_leakage=true`.

---

## 5. Licensing, Attribution & Patient-Privacy Rules

- **Attribution**: Cite the BTXRD Figshare dataset (`https://doi.org/10.6084/m9.figshare.27865398`) whenever using data, splits, or derived weights.
- **No redistribution of raw medical data in Git**: `.gitignore` explicitly excludes `data/raw/`, `data/processed/`, `data/splits/`, `models/`, and `outputs/` so raw patient radiographs and metadata are never committed to version control.
- **Privacy & PHI handling**: Although BTXRD radiographs are de-identified for public research release, any downstream clinical/local files must be kept in secure local storage (`data/raw/`) and excluded from logs, error traces, and public repositories. Do not attempt re-identification from age/center/anatomical metadata.
- **Coordinate fidelity**: `load_image_rgb(..., apply_exif=False)` preserves stored pixel coordinates by default so bounding boxes and polygon masks stay aligned with LabelMe annotations.
