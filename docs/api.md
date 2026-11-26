# BoneGuard AI — FastAPI Service Documentation

The BoneGuard AI inference service is implemented in `src/api/` (`schemas.py`, `pipeline.py`, `routes.py`, `main.py`) using **FastAPI** and **Pydantic v2**.

## 1. Starting the Server

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### Environment Variables & Checkpoint Paths
`BoneGuardPipeline` resolves model artifacts from `BONEGUARD_MODELS_DIR` (default `models/`) unless overridden:

| Environment Variable | Pipeline Default (when unset) | Note |
| :--- | :--- | :--- |
| `BONEGUARD_DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` \| `cuda:0` \| `mps` |
| `BONEGUARD_MODELS_DIR` | `models` | Directory containing checkpoints & configs |
| `BONEGUARD_OUTPUTS_DIR` | `outputs` | Root for `predictions/` and `logs/api.log` |
| `BONEGUARD_CLS_WEIGHTS` | `models/best_classifier.pth` | Also reads `classifier_config.json` & `class_mapping.json` |
| `BONEGUARD_DET_WEIGHTS` | `models/best_detector.pt` | Also reads `detection_config.yaml` |
| `BONEGUARD_SEG_WEIGHTS` | `models/best_segmenter.pth` | Also reads `segmentation_config.json` |
| `BONEGUARD_MAX_UPLOAD_MB` | `20` | Maximum upload file size in MiB |
| `BONEGUARD_CORS_ORIGINS` | `*` | Comma-separated CORS origins |

Copy `.env.example` to `.env` to customize any of these defaults for your local environment.

---

## 2. Endpoints Overview

| Method | Path | Purpose | Success Code |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Service liveness, active device, and per-model loaded flags | `200` |
| `GET` | `/models/info` | Detailed model statuses, versions, paths, and modality stubs (`xray`, `mri`, `ct`) | `200` |
| `POST` | `/predict/classification` | 3-class X-ray classification (`Normal`, `Benign`, `Malignant`) | `200` |
| `POST` | `/predict/detection` | YOLOv8 lesion bounding-box detection + annotated PNG path | `200` |
| `POST` | `/predict/segmentation` | U-Net tumor mask segmentation + area/ratio + mask/overlay PNG paths | `200` |
| `POST` | `/predict/full-analysis` | Unified validation + classification + detection + segmentation + Grad-CAM | `200` |

---

## 3. Upload Validation, Modality Guardrails & Error Semantics

Every `POST /predict/*` endpoint accepts `multipart/form-data` with:
- `file` (**required**): Radiograph file. Allowed extensions: `.jpeg`, `.jpg`, `.png`, `.bmp`, `.tif`, `.tiff`. Allowed MIME types: `image/jpeg`, `image/jpg`, `image/png`, `image/bmp`, `image/x-ms-bmp`, `image/tiff`, `image/x-tiff`, `application/octet-stream`.
- `modality` (**optional**, form field or query parameter, default `"xray"`): Only `"xray"` is supported.

### HTTP Error & Unavailable Status Semantics

| Condition | HTTP Status | `status` / `error_code` | Behavior |
| :--- | :--- | :--- | :--- |
| Unsupported file extension, unsupported MIME type, or empty file | `400 Bad Request` | `unsupported_file_type` / `unsupported_mime_type` / `empty_file` | Returns `ErrorResponse` |
| File exceeds `BONEGUARD_MAX_UPLOAD_MB` | `413 Payload Too Large` | `file_too_large` | Returns `ErrorResponse` |
| Non-numeric, non-finite, or out-of-range query/form parameter (`conf_threshold`, `seg_threshold`, `threshold`, `gradcam_alpha`, `export_pdf`) | `422 Unprocessable Entity` | `invalid_query_parameter` | Returns `ErrorResponse` cleanly (never HTTP 500) |
| Corrupt, truncated, or unreadable image bytes | `422 Unprocessable Entity` | `invalid_image` | Returns `ErrorResponse` |
| Non-X-ray modality (`modality=mri`, `modality=ct`, or unknown) | `422 Unprocessable Entity` | `unsupported_modality` | Returns `ErrorResponse`; **X-ray models are never executed on MRI/CT** |
| Requested single-task model checkpoint missing/unloaded | `503 Service Unavailable` | `status: "unavailable"` | Returns task response schema with `warnings` explaining missing checkpoint; **never simulates predictions** |
| `/predict/full-analysis` with **some** models loaded & others missing | `200 OK` | `status: "partial"` | Available tasks return `"ok"`; missing tasks return `"unavailable"` |
| `/predict/full-analysis` with **all 3** models missing | `503 Service Unavailable` | `status: "unavailable"` | All component objects show `"unavailable"`; **never simulates predictions** |
| Unexpected internal server exception | `500 Internal Server Error` | `internal_server_error` | Global `@app.exception_handler(Exception)` returns structured `ErrorResponse` without leaking tracebacks |

### Concurrency & Thread Safety
Prediction routes run blocking PyTorch / Grad-CAM inference off the async event loop via `anyio.to_thread.run_sync`, while `BoneGuardPipeline` synchronizes model access and shared Grad-CAM hook registration with per-component `threading.Lock` guards (`_cls_lock`, `_det_lock`, `_seg_lock`, `_gradcam_lock`, `_pdf_lock`).

---

## 4. Endpoint Contracts & Schemas

### 4.1 `GET /health`
Returns `HealthResponse`:
```json
{
  "status": "ok",
  "service": "BoneGuard AI",
  "version": "0.1.0",
  "device": "cpu",
  "models_loaded": {
    "classification": true,
    "detection": true,
    "segmentation": true
  },
  "supported_modalities": ["xray"],
  "timestamp_utc": "2026-11-25T18:30:00+00:00"
}
```
(`status` is `"degraded"` if none of the three models are loaded.)

### 4.2 `GET /models/info`
Returns `ModelsInfoResponse` containing:
- `models`: `classification`, `detection`, `segmentation` (`status`: `"loaded"` or `"unavailable"`), plus `mri_extension` and `ct_extension` (`status`: `"not_implemented"`, `loaded: false`).
- `modalities`: `xray` (`status: "supported"`, `validated: true`), `mri` (`status: "not_implemented"`, `validated: false`), `ct` (`status: "not_implemented"`, `validated: false`).
- `warnings`: includes `MEDICAL_SAFETY_DISCLAIMER` and any unavailable-model load diagnostics.

### 4.3 `POST /predict/classification`
- **Form/Query fields**: `file` (UploadFile), `modality` (`"xray"`, optional)
- **Response (`ClassificationResponse`)**:
  - `status` (`"ok" | "unavailable" | "unsupported_modality" | "error"`)
  - `modality` (`"xray"`)
  - `predicted_class` (`"Normal" | "Benign" | "Malignant" | null`)
  - `probabilities` (`{"Normal": float, "Benign": float, "Malignant": float}`)
  - `uncertainty` (`UncertaintyInfo | null`): `predictive_entropy`, `normalized_entropy`, `top2_margin`, `needs_review` (plus `max_probability`)
  - `ood` (`OODCheckInfo | null`): `ood_score`, `is_ood_suspected` (flags suspicious color saturation / non-radiograph inputs)
  - `model_version`, `inference_time_ms`, `warnings`

### 4.4 `POST /predict/detection`
- **Form/Query fields**: `file` (UploadFile), `modality` (`"xray"`, optional), `conf_threshold` (`float` in `[0.0, 1.0]`, optional)
- **Response (`DetectionResponse`)**:
  - `status`, `modality`
  - `detections`: list of `DetectionBox` (`xyxy: [x1, y1, x2, y2]` in original image pixel coords, `confidence` in `[0, 1]`, `label`, `class_id`)
  - `num_detections`, `model_version`, `inference_time_ms`
  - `annotated_image_path` (saved under `outputs/predictions/<request_id>/detection_annotated.png`)
  - `warnings`

### 4.5 `POST /predict/segmentation`
- **Form/Query fields**: `file` (UploadFile), `modality` (`"xray"`, optional), `threshold` / `seg_threshold` (`float` in `[0.0, 1.0]`, optional)
- **Response (`SegmentationResponse`)**:
  - `status`, `modality`
  - `mask_path`, `overlay_path` (saved under `outputs/predictions/<request_id>/`)
  - `tumor_area_pixels` (`int`), `tumor_area_ratio` (`float`)
  - `model_version`, `inference_time_ms`, `warnings`

### 4.6 `POST /predict/full-analysis`
- **Form/Query fields**: `file` (UploadFile), `modality` (`"xray"`, optional), `gradcam_alpha` (`float` in `[0.0, 1.0]`, default `0.4`), `export_pdf` (`bool`, default `false`)
- **Response (`FullAnalysisResponse`)**:
  - `request_id`, `status` (`"ok" | "partial" | "unavailable" | "unsupported_modality" | "error"`), `modality`
  - `validation`: `ImageValidationInfo` (`filename`, `content_type`, `width`, `height`, `mode`, `channels`, `file_size_bytes`, `exif_orientation`, `is_valid`, `error`)
  - `classification`: `ClassificationResponse` (includes `uncertainty` and `ood`)
  - `detection`: `DetectionResponse`
  - `segmentation`: `SegmentationResponse`
  - `gradcam`: `GradCAMArtifactInfo` (`status`, `target_class`, `target_layer`, `original_path`, `heatmap_path`, `overlay_path`, `inference_time_ms`, `disclaimer`, `error`)
  - `pdf_report_path` (`str | null`, populated when `export_pdf=true` via `save_pdf_report`)
  - `model_versions`, `execution_times_ms`, `total_inference_time_ms`, `warnings`

---

## 5. Usage Examples

### 5.1 `curl` Examples

**Check health and loaded models:**
```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/models/info
```

**Run classification on an X-ray:**
```bash
curl -X POST http://127.0.0.1:8000/predict/classification \
  -F "file=@data/raw/images/IMG000002.jpeg" \
  -F "modality=xray"
```

**Run detection with custom confidence threshold:**
```bash
curl -X POST http://127.0.0.1:8000/predict/detection \
  -F "file=@data/raw/images/IMG000002.jpeg" \
  -F "modality=xray" \
  -F "conf_threshold=0.30"
```

**Run segmentation with custom threshold:**
```bash
curl -X POST http://127.0.0.1:8000/predict/segmentation \
  -F "file=@data/raw/images/IMG000002.jpeg" \
  -F "modality=xray" \
  -F "threshold=0.50"
```

**Run full multi-model analysis + Grad-CAM + PDF report:**
```bash
curl -X POST http://127.0.0.1:8000/predict/full-analysis \
  -F "file=@data/raw/images/IMG000002.jpeg" \
  -F "modality=xray" \
  -F "gradcam_alpha=0.4" \
  -F "export_pdf=true"
```

**Verify MRI / CT rejection (returns HTTP 422):**
```bash
curl -i -X POST http://127.0.0.1:8000/predict/full-analysis \
  -F "file=@data/raw/images/IMG000002.jpeg" \
  -F "modality=mri"
```

### 5.2 Python (`httpx`) Example

```python
import httpx

url = "http://127.0.0.1:8000/predict/full-analysis"
with open("data/raw/images/IMG000002.jpeg", "rb") as f:
    resp = httpx.post(
        url,
        files={"file": ("IMG000002.jpeg", f, "image/jpeg")},
        data={"modality": "xray", "gradcam_alpha": "0.4"},
        timeout=60.0,
    )

print("HTTP status:", resp.status_code)
print(resp.json())
```
