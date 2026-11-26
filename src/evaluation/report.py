"""Automated evaluation report generator (Markdown + JSON) for BoneGuard AI.

Strictly separates:
(a) actual measured metrics,
(b) illustrative examples and visualizations, and
(c) missing or unvalidated capabilities (including MRI and CT).

Never fabricates or extrapolates missing metrics.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from src.explainability.gradcam import GRADCAM_DISCLAIMER


class MetricBlockSchema(BaseModel):
    """Pydantic schema for a single pipeline evaluation metric block."""

    model_config = ConfigDict(extra="allow")

    status: Literal["measured", "not_measured"]
    reason: Optional[str] = None


class ActualMeasuredMetricsSchema(BaseModel):
    """Pydantic schema validating measured vs not_measured evaluation blocks."""

    model_config = ConfigDict(extra="allow")

    classification: MetricBlockSchema
    detection: MetricBlockSchema
    segmentation: MetricBlockSchema
    dataset_inspection: Optional[MetricBlockSchema] = None
    leak_free_splitting: Optional[MetricBlockSchema] = None
    detection_data_preparation: Optional[MetricBlockSchema] = None
    hardware_and_timing_benchmarks: Optional[MetricBlockSchema] = None


class IllustrativeExamplesSchema(BaseModel):
    """Pydantic schema for illustrative visualization artifacts."""

    model_config = ConfigDict(extra="allow")

    disclaimer: str
    items: List[Dict[str, Any]] = Field(default_factory=list)


class CapabilityGapSchema(BaseModel):
    """Pydantic schema for documented missing or unvalidated capabilities."""

    model_config = ConfigDict(extra="allow")

    capability: str
    status: str
    details: str


class EvaluationReportSchema(BaseModel):
    """Strict Pydantic v2 JSON schema for BoneGuard AI evaluation reports."""

    model_config = ConfigDict(extra="allow")

    report_version: str
    generated_at_utc: str
    project: str
    supported_modality: str
    clinical_disclaimer: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    actual_measured_metrics: ActualMeasuredMetricsSchema
    illustrative_examples: IllustrativeExamplesSchema
    missing_or_unvalidated_capabilities: List[CapabilityGapSchema] = Field(default_factory=list)

DEFAULT_MISSING_OR_UNVALIDATED: List[Dict[str, str]] = [
    {
        "capability": "MRI Bone Tumor Analysis",
        "status": "not_implemented / unvalidated",
        "details": (
            "No MRI dataset, preprocessing, or trained model exists in this pipeline. "
            "X-ray models must never be run on MRI inputs."
        ),
    },
    {
        "capability": "CT Bone Tumor Analysis",
        "status": "not_implemented / unvalidated",
        "details": (
            "No CT dataset, volumetric preprocessing, or trained model exists in this "
            "pipeline. X-ray models must never be run on CT inputs."
        ),
    },
    {
        "capability": "Patient-Level Identity Guarantee (BTXRD)",
        "status": "dataset_limitation",
        "details": (
            "BTXRD metadata does not provide true patient IDs; splitting relies on "
            "exact/perceptual image hashing plus heuristic contiguous demographic/site grouping."
        ),
    },
    {
        "capability": "Prospective Clinical & External Multi-Center Validation",
        "status": "unvalidated",
        "details": (
            "Pipeline is a research/engineering decision-support prototype and has not "
            "undergone prospective clinical trials or regulatory clearance."
        ),
    },
]


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {"data": data}
    except Exception:
        return None


def _discover_existing_figures(figures_dir: Path) -> List[Dict[str, str]]:
    """List generated figure files as illustrative visualization artifacts."""
    if not figures_dir.exists():
        return []
    artifacts: List[Dict[str, str]] = []
    for p in sorted(figures_dir.glob("*.png")):
        artifacts.append(
            {
                "name": p.stem,
                "path": str(p),
                "note": "Illustrative visual artifact generated from pipeline outputs.",
            }
        )
    return artifacts


def _fmt_metric(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def build_evaluation_report(
    classification_metrics: Optional[Dict[str, Any]] = None,
    detection_metrics: Optional[Dict[str, Any]] = None,
    segmentation_metrics: Optional[Dict[str, Any]] = None,
    dataset_summary: Optional[Dict[str, Any]] = None,
    split_summary: Optional[Dict[str, Any]] = None,
    detection_data_summary: Optional[Dict[str, Any]] = None,
    hardware_benchmarks: Optional[Dict[str, Any]] = None,
    illustrative_examples: Optional[Sequence[Dict[str, Any]]] = None,
    additional_gaps: Optional[Sequence[Dict[str, str]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    not_measured_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a structured evaluation report dict separating measured, illustrative, and unvalidated items."""
    default_reason_cls = not_measured_reason or "No classification evaluation metrics supplied."
    default_reason_det = not_measured_reason or "No detection evaluation metrics supplied."
    default_reason_seg = not_measured_reason or "No segmentation evaluation metrics supplied."

    measured: Dict[str, Any] = {
        "classification": (
            {"status": "measured", **classification_metrics}
            if classification_metrics is not None
            else {"status": "not_measured", "reason": default_reason_cls}
        ),
        "detection": (
            {"status": "measured", **detection_metrics}
            if detection_metrics is not None
            else {"status": "not_measured", "reason": default_reason_det}
        ),
        "segmentation": (
            {"status": "measured", **segmentation_metrics}
            if segmentation_metrics is not None
            else {"status": "not_measured", "reason": default_reason_seg}
        ),
    }
    if dataset_summary is not None:
        measured["dataset_inspection"] = {"status": "measured", **dataset_summary}
    if split_summary is not None:
        measured["leak_free_splitting"] = {"status": "measured", **split_summary}
    if detection_data_summary is not None:
        measured["detection_data_preparation"] = {"status": "measured", **detection_data_summary}
    if hardware_benchmarks is not None:
        measured["hardware_and_timing_benchmarks"] = {"status": "measured", **hardware_benchmarks}

    gaps: List[Dict[str, str]] = list(DEFAULT_MISSING_OR_UNVALIDATED)
    if classification_metrics is None:
        gaps.append(
            {
                "capability": "Radiograph 3-Class Classification Evaluation",
                "status": "not_measured",
                "details": default_reason_cls,
            }
        )
    if detection_metrics is None:
        gaps.append(
            {
                "capability": "Radiograph Tumor Detection Evaluation",
                "status": "not_measured",
                "details": default_reason_det,
            }
        )
    if segmentation_metrics is None:
        gaps.append(
            {
                "capability": "Radiograph Tumor Segmentation Evaluation",
                "status": "not_measured",
                "details": default_reason_seg,
            }
        )
    if additional_gaps:
        gaps.extend(additional_gaps)

    return {
        "report_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "BoneGuard AI",
        "supported_modality": "xray",
        "clinical_disclaimer": GRADCAM_DISCLAIMER,
        "metadata": metadata or {},
        "actual_measured_metrics": measured,
        "illustrative_examples": {
            "disclaimer": (
                "Visualizations and Grad-CAM overlays are illustrative only and are NOT "
                "proof of a medically correct diagnosis."
            ),
            "items": list(illustrative_examples) if illustrative_examples else [],
        },
        "missing_or_unvalidated_capabilities": gaps,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a structured BoneGuard AI evaluation report dict into Markdown."""
    lines: List[str] = [
        "# BoneGuard AI Evaluation Report",
        "",
        f"- **Generated (UTC)**: `{report.get('generated_at_utc', 'N/A')}`",
        f"- **Supported Modality**: `{report.get('supported_modality', 'xray')}`",
        f"- **Clinical Disclaimer**: {report.get('clinical_disclaimer', GRADCAM_DISCLAIMER)}",
        "",
        "---",
        "",
        "## A. Actual Measured Metrics",
        "",
    ]

    measured = report.get("actual_measured_metrics", {})

    # Classification
    cls_m = measured.get("classification", {})
    lines.append("### 1. Classification (BTXRD Radiographs)")
    if cls_m.get("status") != "measured":
        lines.append(f"- **Status**: `{cls_m.get('status', 'not_measured')}` — {cls_m.get('reason', 'N/A')}")
    else:
        lines.extend(
            [
                f"- **Samples Evaluated**: `{cls_m.get('num_samples', 'N/A')}`",
                f"- **Accuracy**: `{_fmt_metric(cls_m.get('accuracy'))}`",
                f"- **Macro Precision / Recall / F1**: `{_fmt_metric(cls_m.get('macro_precision'))}` / "
                f"`{_fmt_metric(cls_m.get('macro_recall'))}` / `{_fmt_metric(cls_m.get('macro_f1'))}`",
                f"- **Weighted Precision / Recall / F1**: `{_fmt_metric(cls_m.get('weighted_precision'))}` / "
                f"`{_fmt_metric(cls_m.get('weighted_recall'))}` / `{_fmt_metric(cls_m.get('weighted_f1'))}`",
                f"- **Macro OvR AUROC**: `{_fmt_metric(cls_m.get('auroc_macro_ovr'))}`",
                f"- **Macro PR-AUC**: `{_fmt_metric(cls_m.get('pr_auc_macro'))}`",
                f"- **Malignant Sensitivity**: `{_fmt_metric(cls_m.get('malignant_sensitivity'))}`",
                f"- **Malignant False Negatives (Count / Rate)**: "
                f"`{cls_m.get('malignant_false_negatives', 'N/A')}` / "
                f"`{_fmt_metric(cls_m.get('malignant_false_negative_rate'))}`",
            ]
        )
        per_class = cls_m.get("per_class") or {}
        if per_class:
            lines.extend(
                [
                    "",
                    "| Class | Support | Precision | Sensitivity (Recall) | Specificity | F1 | AUROC | PR-AUC |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for cname, info in per_class.items():
                lines.append(
                    f"| {cname} | {info.get('support', 0)} | "
                    f"{_fmt_metric(info.get('precision'))} | "
                    f"{_fmt_metric(info.get('sensitivity'))} | "
                    f"{_fmt_metric(info.get('specificity'))} | "
                    f"{_fmt_metric(info.get('f1'))} | "
                    f"{_fmt_metric(info.get('auroc'))} | "
                    f"{_fmt_metric(info.get('pr_auc'))} |"
                )
    lines.append("")

    # Detection
    det_m = measured.get("detection", {})
    lines.append("### 2. Tumor Detection")
    if det_m.get("status") != "measured":
        lines.append(f"- **Status**: `{det_m.get('status', 'not_measured')}` — {det_m.get('reason', 'N/A')}")
    else:
        for k, v in det_m.items():
            if k == "status":
                continue
            lines.append(f"- **{k}**: `{_fmt_metric(v) if isinstance(v, float) else v}`")
    lines.append("")

    # Segmentation
    seg_m = measured.get("segmentation", {})
    lines.append("### 3. Tumor Segmentation")
    if seg_m.get("status") != "measured":
        lines.append(f"- **Status**: `{seg_m.get('status', 'not_measured')}` — {seg_m.get('reason', 'N/A')}")
    else:
        lines.extend(
            [
                f"- **Samples Evaluated**: `{seg_m.get('num_samples', 'N/A')}`",
                f"- **Dice Mean**: `{_fmt_metric(seg_m.get('dice_mean'))}`",
                f"- **IoU (Jaccard) Mean**: `{_fmt_metric(seg_m.get('iou_mean'))}`",
                f"- **Pixel Precision Mean**: `{_fmt_metric(seg_m.get('pixel_precision_mean'))}`",
                f"- **Pixel Recall Mean**: `{_fmt_metric(seg_m.get('pixel_recall_mean'))}`",
                f"- **HD95 Mean / Median**: `{_fmt_metric(seg_m.get('hd95_mean'))}` / `{_fmt_metric(seg_m.get('hd95_median'))}`",
            ]
        )
        pos_m = seg_m.get("positive_gt_metrics")
        if isinstance(pos_m, dict):
            lines.append(
                f"- **Positive-GT Subset (`n={pos_m.get('num_samples')}`)**: "
                f"Dice=`{_fmt_metric(pos_m.get('dice_mean'))}`, "
                f"IoU=`{_fmt_metric(pos_m.get('iou_mean'))}`, "
                f"HD95=`{_fmt_metric(pos_m.get('hd95_mean'))}`"
            )
    lines.append("")

    # Dataset Inspection
    ds_m = measured.get("dataset_inspection")
    if isinstance(ds_m, dict):
        cls_dist = ds_m.get("class_3_distribution", {})
        dup_sum = ds_m.get("duplicate_summary", {})
        lines.extend(
            [
                "### 4. Dataset Inspection (BTXRD Raw Dataset)",
                f"- **Metadata Rows / Images / Annotations**: `{ds_m.get('total_metadata_rows', 'N/A')}` / "
                f"`{ds_m.get('total_images_on_disk', 'N/A')}` / `{ds_m.get('total_annotations_on_disk', 'N/A')}`",
                f"- **Invalid / Missing / Orphan Images**: `{ds_m.get('invalid_images_count', 'N/A')}` / "
                f"`{len(ds_m.get('missing_images', []))}` / `{len(ds_m.get('orphan_images', []))}`",
                f"- **3-Class Distribution**: Normal=`{cls_dist.get('Normal', 'N/A')}`, "
                f"Benign=`{cls_dist.get('Benign', 'N/A')}`, Malignant=`{cls_dist.get('Malignant', 'N/A')}`",
                f"- **Duplicates Detected**: `{dup_sum.get('exact_sha256_pairs', 'N/A')}` exact SHA-256 pairs, "
                f"`{dup_sum.get('near_dhash_pairs', 'N/A')}` near-duplicate pHash pairs",
                "",
            ]
        )

    # Leak-Free Splitting
    sp_m = measured.get("leak_free_splitting")
    if isinstance(sp_m, dict):
        lv = sp_m.get("leakage_verification", {})
        splits = sp_m.get("splits", {})
        lines.extend(
            [
                "### 5. Leak-Free Splitting (`data/splits/`)",
                f"- **Strategy / Seed / Unique Groups**: `{sp_m.get('group_strategy', 'N/A')}` / "
                f"`{sp_m.get('seed', 'N/A')}` / `{sp_m.get('unique_groups', 'N/A')}`",
                f"- **Verified Zero Leakage**: `{lv.get('verified_zero_leakage', 'N/A')}` "
                f"(group overlap=`{lv.get('group_overlap_count', 'N/A')}`, "
                f"SHA-256 cross-split=`{lv.get('sha256_cross_split_count', 'N/A')}`, "
                f"dHash cross-split=`{lv.get('near_dhash_cross_split_count', 'N/A')}`)",
                f"- **Split Sizes (train / val / test)**: "
                f"`{splits.get('train', {}).get('count', 'N/A')}` / "
                f"`{splits.get('val', {}).get('count', 'N/A')}` / "
                f"`{splits.get('test', {}).get('count', 'N/A')}`",
                "",
            ]
        )

    # Detection Data Prep
    dd_m = measured.get("detection_data_preparation")
    if isinstance(dd_m, dict):
        tot = dd_m.get("totals", {})
        bpc = tot.get("boxes_per_class", {})
        lines.extend(
            [
                "### 6. Detection Dataset Preparation (`data/processed/detection/`)",
                f"- **Class Mode**: `{dd_m.get('class_mode', 'N/A')}` (`{dd_m.get('class_names', {})}`)",
                f"- **Exported Images / Tumor Images / Normal Empty**: "
                f"`{tot.get('exported_images', 'N/A')}` / "
                f"`{tot.get('tumor_images_with_boxes', 'N/A')}` / "
                f"`{tot.get('empty_normal_labels', 'N/A')}`",
                f"- **Total Boxes (Benign / Malignant)**: `{tot.get('total_boxes', 'N/A')}` "
                f"(`{bpc.get('Benign', 'N/A')}` / `{bpc.get('Malignant', 'N/A')}`)",
                f"- **Skipped Invalid Images / Boxes**: `{tot.get('skipped_invalid_images', 'N/A')}` / "
                f"`{tot.get('skipped_invalid_boxes', 'N/A')}`",
                "",
            ]
        )

    # Hardware & CPU Timing Benchmarks
    hw_m = measured.get("hardware_and_timing_benchmarks")
    if isinstance(hw_m, dict):
        lines.append("### 7. Hardware & CPU Timing Benchmarks")
        for k, v in hw_m.items():
            if k == "status":
                continue
            if isinstance(v, dict):
                lines.append(f"- **{k}**: `{json.dumps(v, ensure_ascii=False)}`")
            else:
                lines.append(f"- **{k}**: `{v}`")
        lines.append("")

    # Section B: Illustrative Examples
    lines.extend(["---", "", "## B. Illustrative Examples & Visual Artifacts", ""])
    illus = report.get("illustrative_examples", {})
    lines.append(f"> {illus.get('disclaimer', GRADCAM_DISCLAIMER)}")
    lines.append("")
    items = illus.get("items") or []
    if not items:
        lines.append("- No illustrative figure artifacts recorded yet.")
    else:
        for item in items:
            name = item.get("name", "artifact")
            path = item.get("path", "")
            note = item.get("note", "")
            lines.append(f"- **{name}**: `{path}` — {note}")
    lines.append("")

    # Section C: Missing or Unvalidated Capabilities
    lines.extend(["---", "", "## C. Missing or Unvalidated Capabilities", ""])
    for gap in report.get("missing_or_unvalidated_capabilities", []):
        lines.append(
            f"- **{gap.get('capability', 'Unknown')}** (`{gap.get('status', 'unvalidated')}`): "
            f"{gap.get('details', '')}"
        )
    lines.append("")
    return "\n".join(lines)


def _load_rgb_for_pdf(path_like: Any) -> Optional[np.ndarray]:
    """Load an existing image file as RGB uint8 array for PDF embedding."""
    if not path_like:
        return None
    p = Path(str(path_like))
    if not p.exists() or not p.is_file():
        return None
    try:
        with Image.open(p) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def _wrap_lines(text: str, width: int = 92) -> List[str]:
    wrapped: List[str] = []
    for raw in str(text).splitlines():
        if not raw.strip():
            wrapped.append("")
        else:
            wrapped.extend(textwrap.wrap(raw, width=width, break_long_words=True))
    return wrapped


def _render_evaluation_pdf(
    report: Dict[str, Any],
    pdf: PdfPages,
    title: Optional[str] = None,
) -> None:
    """Render an evaluation report dictionary into multi-page PDF."""
    validated = EvaluationReportSchema.model_validate(report).model_dump()
    measured = validated.get("actual_measured_metrics", {})

    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
    try:
        ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
        ax.axis("off")

        y = 0.98
        ax.text(
            0.0,
            y,
            title or "BoneGuard AI — Evaluation Report",
            fontsize=16,
            fontweight="bold",
            color="#112244",
            va="top",
        )
        y -= 0.035
        ax.text(
            0.0,
            y,
            f"Generated (UTC): {validated.get('generated_at_utc', 'N/A')}  |  "
            f"Supported Modality: {validated.get('supported_modality', 'xray')}",
            fontsize=8.5,
            color="#444444",
            va="top",
        )
        y -= 0.03

        # Clinical disclaimer box
        disc_lines = _wrap_lines(validated.get("clinical_disclaimer", GRADCAM_DISCLAIMER), width=96)
        ax.text(
            0.01,
            y,
            "CLINICAL DISCLAIMER:\n" + "\n".join(disc_lines),
            fontsize=8.0,
            color="#7a1c1c",
            va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff2f2", edgecolor="#cc6666", linewidth=0.8),
        )
        y -= 0.075

        def _draw_section(heading: str, rows: List[str]) -> None:
            nonlocal y
            if y < 0.12:
                return
            ax.text(0.0, y, heading, fontsize=11, fontweight="bold", color="#1a365d", va="top")
            y -= 0.024
            for row in rows:
                for line in _wrap_lines(row, width=96):
                    if y < 0.06:
                        return
                    ax.text(0.015, y, line, fontsize=8.3, color="#222222", va="top", family="monospace")
                    y -= 0.018
            y -= 0.012

        # Classification
        cls_m = measured.get("classification", {})
        if cls_m.get("status") == "measured":
            cls_rows = [
                f"Status: measured | Samples: {cls_m.get('num_samples', 'N/A')} | Accuracy: {_fmt_metric(cls_m.get('accuracy'))}",
                f"Macro P/R/F1: {_fmt_metric(cls_m.get('macro_precision'))} / {_fmt_metric(cls_m.get('macro_recall'))} / {_fmt_metric(cls_m.get('macro_f1'))}",
                f"Macro OvR AUROC: {_fmt_metric(cls_m.get('auroc_macro_ovr'))} | Macro PR-AUC: {_fmt_metric(cls_m.get('pr_auc_macro'))}",
                f"Malignant Sens: {_fmt_metric(cls_m.get('malignant_sensitivity'))} | FN: {cls_m.get('malignant_false_negatives', 'N/A')} | FP: {cls_m.get('malignant_false_positives', 'N/A')}",
            ]
        else:
            cls_rows = [f"Status: {cls_m.get('status', 'not_measured')} — {cls_m.get('reason', 'N/A')}"]
        _draw_section("A1. Classification (BTXRD Radiographs)", cls_rows)

        # Detection
        det_m = measured.get("detection", {})
        if det_m.get("status") == "measured":
            det_rows = [f"{k}: {_fmt_metric(v) if isinstance(v, float) else v}" for k, v in det_m.items() if k != "status"][:6]
        else:
            det_rows = [f"Status: {det_m.get('status', 'not_measured')} — {det_m.get('reason', 'N/A')}"]
        _draw_section("A2. Tumor Detection", det_rows)

        # Segmentation
        seg_m = measured.get("segmentation", {})
        if seg_m.get("status") == "measured":
            seg_rows = [
                f"Status: measured | Samples: {seg_m.get('num_samples', 'N/A')} | Dice: {_fmt_metric(seg_m.get('dice_mean'))} | IoU: {_fmt_metric(seg_m.get('iou_mean'))}",
                f"Pixel P/R: {_fmt_metric(seg_m.get('pixel_precision_mean'))} / {_fmt_metric(seg_m.get('pixel_recall_mean'))} | HD95 Mean: {_fmt_metric(seg_m.get('hd95_mean'))}",
            ]
        else:
            seg_rows = [f"Status: {seg_m.get('status', 'not_measured')} — {seg_m.get('reason', 'N/A')}"]
        _draw_section("A3. Tumor Segmentation", seg_rows)

        # Dataset & Split summaries
        ds_m = measured.get("dataset_inspection")
        if isinstance(ds_m, dict):
            cls_dist = ds_m.get("class_3_distribution", {})
            ds_rows = [
                f"Rows/Images/JSONs: {ds_m.get('total_metadata_rows', 'N/A')}/{ds_m.get('total_images_on_disk', 'N/A')}/{ds_m.get('total_annotations_on_disk', 'N/A')} (invalid={ds_m.get('invalid_images_count', 'N/A')})",
                f"Classes: Normal={cls_dist.get('Normal', 'N/A')}, Benign={cls_dist.get('Benign', 'N/A')}, Malignant={cls_dist.get('Malignant', 'N/A')}",
            ]
            _draw_section("A4. Dataset Inspection", ds_rows)

        sp_m = measured.get("leak_free_splitting")
        if isinstance(sp_m, dict):
            splits = sp_m.get("splits", {})
            lv = sp_m.get("leakage_verification", {})
            sp_rows = [
                f"Strategy={sp_m.get('group_strategy', 'N/A')} | Groups={sp_m.get('unique_groups', 'N/A')} | ZeroLeakage={lv.get('verified_zero_leakage', 'N/A')}",
                f"Train/Val/Test: {splits.get('train', {}).get('count', 'N/A')} / {splits.get('val', {}).get('count', 'N/A')} / {splits.get('test', {}).get('count', 'N/A')}",
            ]
            _draw_section("A5. Leak-Free Splitting", sp_rows)

        # Section C: Missing/Unvalidated
        gap_rows = [
            f"- {g.get('capability', 'Unknown')} [{g.get('status', 'unvalidated')}]: {g.get('details', '')}"
            for g in validated.get("missing_or_unvalidated_capabilities", [])
        ]
        _draw_section("C. Missing or Unvalidated Capabilities", gap_rows)

        pdf.savefig(fig)
    finally:
        plt.close(fig)

    # Page 2: Illustrative figures if present on disk
    illus_items = validated.get("illustrative_examples", {}).get("items") or []
    loaded_figs = []
    for item in illus_items[:4]:
        rgb = _load_rgb_for_pdf(item.get("path"))
        if rgb is not None:
            loaded_figs.append((str(item.get("name", "figure")), rgb))

    if loaded_figs:
        fig2, axes = plt.subplots(2, 2, figsize=(8.27, 11.69), dpi=150)
        try:
            axes_flat = axes.ravel()
            for idx, ax in enumerate(axes_flat):
                if idx < len(loaded_figs):
                    name, rgb = loaded_figs[idx]
                    ax.imshow(rgb)
                    ax.set_title(name, fontsize=9.5, fontweight="bold")
                ax.axis("off")
            fig2.suptitle("B. Illustrative Visual Artifacts (Non-Diagnostic)", fontsize=12, fontweight="bold")
            fig2.tight_layout(rect=(0, 0.02, 1, 0.96))
            pdf.savefig(fig2)
        finally:
            plt.close(fig2)


def _render_full_analysis_pdf(
    analysis: Dict[str, Any],
    pdf: PdfPages,
    title: Optional[str] = None,
) -> None:
    """Render a single-patient full-analysis pipeline response into a clinical-prototype PDF."""
    cls_block = analysis.get("classification") if isinstance(analysis.get("classification"), dict) else {}
    det_block = analysis.get("detection") if isinstance(analysis.get("detection"), dict) else {}
    seg_block = analysis.get("segmentation") if isinstance(analysis.get("segmentation"), dict) else {}
    cam_block = analysis.get("gradcam") if isinstance(analysis.get("gradcam"), dict) else {}
    val_block = analysis.get("image_validation") if isinstance(analysis.get("image_validation"), dict) else {}

    # Support either FullAnalysisResponse nested structure or flat classification/analysis dict
    pred_class = cls_block.get("predicted_class") or analysis.get("predicted_class") or "N/A"
    probs = cls_block.get("probabilities") or analysis.get("probabilities") or {}
    cls_status = cls_block.get("status") or analysis.get("status") or "unknown"
    cls_ver = cls_block.get("model_version") or analysis.get("model_version") or "N/A"

    uncertainty = cls_block.get("uncertainty") or analysis.get("uncertainty") or {}
    ood = cls_block.get("ood") or analysis.get("ood") or {}
    warnings = list(analysis.get("warnings") or [])
    for blk in (cls_block, det_block, seg_block):
        for w in blk.get("warnings") or []:
            if w not in warnings:
                warnings.append(w)

    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
    try:
        ax = fig.add_axes([0.06, 0.42, 0.88, 0.53])
        ax.axis("off")

        y = 0.98
        ax.text(
            0.0,
            y,
            title or "BoneGuard AI — Radiograph Analysis Report",
            fontsize=16,
            fontweight="bold",
            color="#112244",
            va="top",
        )
        y -= 0.055
        req_id = analysis.get("request_id", "N/A")
        fname = analysis.get("filename") or val_block.get("filename") or "uploaded_radiograph"
        modality = analysis.get("modality", "xray")
        overall_status = analysis.get("status", cls_status)
        ax.text(
            0.0,
            y,
            f"Request ID: {req_id}  |  File: {fname}  |  Modality: {modality}  |  Status: {overall_status}",
            fontsize=8.5,
            color="#333333",
            va="top",
        )
        y -= 0.045

        if val_block:
            dims = f"{val_block.get('width', '?')}x{val_block.get('height', '?')} ({val_block.get('mode', '?')})"
            ax.text(0.0, y, f"Image Validation: valid={val_block.get('is_valid', True)} | Dimensions={dims}", fontsize=8.5, va="top")
            y -= 0.045

        # Disclaimer banner
        disc_lines = _wrap_lines(
            cam_block.get("disclaimer") or analysis.get("disclaimer") or GRADCAM_DISCLAIMER,
            width=94,
        )
        ax.text(
            0.01,
            y,
            "SAFETY & EXPLAINABILITY DISCLAIMER:\n" + "\n".join(disc_lines),
            fontsize=8.0,
            color="#7a1c1c",
            va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff2f2", edgecolor="#cc6666", linewidth=0.8),
        )
        y -= 0.135

        # Summary lines
        lines = [
            f"Classification [{cls_status}] (model={cls_ver}): Predicted = {pred_class}",
        ]
        if uncertainty:
            lines.append(
                f"Uncertainty: needs_review={uncertainty.get('needs_review', 'N/A')}, "
                f"entropy={_fmt_metric(uncertainty.get('predictive_entropy'))}, "
                f"norm_entropy={_fmt_metric(uncertainty.get('normalized_entropy'))}, "
                f"top2_margin={_fmt_metric(uncertainty.get('top2_margin'))}"
            )
        if ood:
            lines.append(
                f"OOD Check: is_ood_suspected={ood.get('is_ood_suspected', 'N/A')}, "
                f"ood_score={_fmt_metric(ood.get('ood_score'))}"
            )
        if det_block:
            lines.append(
                f"Detection [{det_block.get('status', 'N/A')}] (model={det_block.get('model_version', 'N/A')}): "
                f"num_detections={det_block.get('num_detections', 0)}"
            )
        if seg_block:
            lines.append(
                f"Segmentation [{seg_block.get('status', 'N/A')}] (model={seg_block.get('model_version', 'N/A')}): "
                f"area_px={seg_block.get('tumor_area_pixels', 0)}, ratio={_fmt_metric(seg_block.get('tumor_area_ratio'))}"
            )
        if warnings:
            lines.append("Warnings: " + "; ".join(str(w) for w in warnings[:4]))

        for ln in lines:
            for wln in _wrap_lines(ln, width=94):
                if y < 0.02:
                    break
                ax.text(0.0, y, wln, fontsize=8.5, color="#1a202c", va="top", family="monospace")
                y -= 0.036

        # Probability bar chart in lower half of Page 1
        ax_bar = fig.add_axes([0.18, 0.08, 0.72, 0.27])
        if probs:
            labels = list(probs.keys())
            vals = [float(probs[k]) for k in labels]
            colors = ["#2b6cb0" if lbl != pred_class else "#c53030" for lbl in labels]
            ax_bar.barh(labels, vals, color=colors)
            ax_bar.set_xlim(0.0, 1.05)
            ax_bar.set_xlabel("Predicted Softmax Probability")
            ax_bar.set_title("Class Probability Distribution", fontsize=10.5, fontweight="bold")
            for idx, v in enumerate(vals):
                ax_bar.text(min(1.01, v + 0.02), idx, f"{v:.3f}", va="center", fontsize=8.5)
            ax_bar.grid(axis="x", linestyle="--", alpha=0.4)
        else:
            ax_bar.text(0.5, 0.5, "No classification probabilities available", ha="center", va="center")
            ax_bar.axis("off")

        pdf.savefig(fig)
    finally:
        plt.close(fig)

    # Page 2: Visual overlays (Grad-CAM, Segmentation, Detection)
    visual_candidates = [
        ("Original Radiograph", cam_block.get("original_path")),
        ("Grad-CAM Heatmap", cam_block.get("heatmap_path")),
        ("Grad-CAM Overlay (Non-Diagnostic)", cam_block.get("overlay_path")),
        ("Segmentation Overlay", seg_block.get("overlay_path") or seg_block.get("mask_path")),
        ("Detection Overlay", det_block.get("annotated_image_path")),
    ]
    loaded_panels = []
    for label, p in visual_candidates:
        rgb = _load_rgb_for_pdf(p)
        if rgb is not None:
            loaded_panels.append((label, rgb))

    if loaded_panels:
        n_panels = len(loaded_panels)
        cols = 2
        rows = max(1, (n_panels + 1) // 2)
        fig2, axes = plt.subplots(rows, cols, figsize=(8.27, 11.69), dpi=150)
        try:
            axes_flat = np.atleast_1d(axes).ravel()
            for idx, ax2 in enumerate(axes_flat):
                if idx < n_panels:
                    lbl, rgb = loaded_panels[idx]
                    ax2.imshow(rgb)
                    ax2.set_title(lbl, fontsize=9.5, fontweight="bold")
                ax2.axis("off")
            fig2.suptitle("Visual Explainability & Localization Artifacts", fontsize=12, fontweight="bold")
            fig2.text(
                0.5,
                0.015,
                GRADCAM_DISCLAIMER,
                ha="center",
                va="bottom",
                fontsize=7.5,
                style="italic",
                color="#444444",
            )
            fig2.tight_layout(rect=(0, 0.04, 1, 0.95))
            pdf.savefig(fig2)
        finally:
            plt.close(fig2)


def save_pdf_report(
    data: Dict[str, Any],
    output_path: Union[str, Path],
    report_type: str = "auto",
    title: Optional[str] = None,
) -> str:
    """Generate a PDF report from either an evaluation report dict or a single-patient analysis dict.

    Args:
        data: Evaluation report dict (matching ``EvaluationReportSchema``) or
            single-patient ``FullAnalysisResponse`` / pipeline result dict.
        output_path: Destination ``.pdf`` file path (parent directories created automatically).
        report_type: ``"auto"``, ``"evaluation"``, or ``"full_analysis"``.
        title: Optional PDF report title override.

    Returns:
        String path to the written PDF file.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_type = report_type.lower().strip()
    if resolved_type == "auto":
        resolved_type = "evaluation" if "actual_measured_metrics" in data else "full_analysis"

    with PdfPages(out_path) as pdf:
        if resolved_type == "evaluation":
            _render_evaluation_pdf(data, pdf=pdf, title=title)
        elif resolved_type == "full_analysis":
            _render_full_analysis_pdf(data, pdf=pdf, title=title)
        else:
            raise ValueError(
                f"Unsupported report_type={report_type!r}. Expected 'auto', 'evaluation', or 'full_analysis'."
            )

    return str(out_path)


def save_evaluation_report(
    report: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/reports",
    basename: str = "evaluation_report",
    save_pdf: bool = False,
) -> Dict[str, str]:
    """Validate report schema via Pydantic and write JSON, Markdown, and optional PDF."""
    validated = EvaluationReportSchema.model_validate(report).model_dump()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{basename}.json"
    md_path = out_dir / f"{basename}.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(validated, f, indent=2, ensure_ascii=False)

    md_text = render_markdown_report(validated)
    with md_path.open("w", encoding="utf-8") as f:
        f.write(md_text)

    result = {"json_path": str(json_path), "markdown_path": str(md_path)}
    if save_pdf:
        pdf_path = out_dir / f"{basename}.pdf"
        result["pdf_path"] = save_pdf_report(validated, pdf_path, report_type="evaluation")
    return result


def generate_report_from_artifacts(
    reports_dir: Union[str, Path] = "outputs/reports",
    figures_dir: Union[str, Path] = "outputs/figures",
    output_dir: Union[str, Path] = "outputs/reports",
    basename: str = "evaluation_summary",
    splits_dir: Union[str, Path] = "data/splits",
    hardware_benchmarks: Optional[Dict[str, Any]] = None,
    not_measured_reason: Optional[str] = None,
    save_pdf: bool = False,
) -> Dict[str, str]:
    """Assemble and save a unified evaluation report from existing metric artifacts on disk."""
    rep_dir = Path(reports_dir)
    fig_dir = Path(figures_dir)
    spl_dir = Path(splits_dir)

    cls_data = _load_json_if_exists(rep_dir / "classification_metrics.json")
    if cls_data is None:
        raw_eval = _load_json_if_exists(rep_dir / "evaluation_report.json")
        if raw_eval is not None:
            if "actual_measured_metrics" in raw_eval:
                maybe_cls = raw_eval["actual_measured_metrics"].get("classification")
                if isinstance(maybe_cls, dict) and maybe_cls.get("status") == "measured":
                    cls_data = maybe_cls
            elif "accuracy" in raw_eval or "macro_f1" in raw_eval:
                cls_data = raw_eval

    det_data = _load_json_if_exists(rep_dir / "detection_metrics.json")
    seg_data = _load_json_if_exists(rep_dir / "segmentation_metrics.json")
    ds_data = _load_json_if_exists(rep_dir / "dataset_inspection.json")
    split_data = _load_json_if_exists(spl_dir / "split_summary.json")
    det_prep_data = _load_json_if_exists(rep_dir / "detection_data_summary.json")
    figures = _discover_existing_figures(fig_dir)

    report = build_evaluation_report(
        classification_metrics=cls_data,
        detection_metrics=det_data,
        segmentation_metrics=seg_data,
        dataset_summary=ds_data,
        split_summary=split_data,
        detection_data_summary=det_prep_data,
        hardware_benchmarks=hardware_benchmarks,
        illustrative_examples=figures,
        not_measured_reason=not_measured_reason,
    )
    return save_evaluation_report(report, output_dir=output_dir, basename=basename, save_pdf=save_pdf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BoneGuard AI evaluation report.")
    parser.add_argument("--reports-dir", default="outputs/reports", help="Directory containing metric JSONs.")
    parser.add_argument("--figures-dir", default="outputs/figures", help="Directory containing generated plots.")
    parser.add_argument("--output-dir", default="outputs/reports", help="Output directory for report files.")
    parser.add_argument("--basename", default="evaluation_summary", help="Output filename stem.")
    parser.add_argument("--pdf", action="store_true", help="Also generate a PDF report alongside JSON and Markdown.")
    args = parser.parse_args()

    paths = generate_report_from_artifacts(
        reports_dir=args.reports_dir,
        figures_dir=args.figures_dir,
        output_dir=args.output_dir,
        basename=args.basename,
        save_pdf=bool(args.pdf),
    )
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
