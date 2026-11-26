"""Evaluation metrics, diagnostic plots, and automated reporting for BoneGuard AI."""

from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_hd95,
    compute_segmentation_dataset_metrics,
    compute_segmentation_metrics,
    extract_mask_boundary,
)
from src.evaluation.plots import (
    plot_accuracy_f1_curves,
    plot_confusion_matrix,
    plot_detection_grid,
    plot_gradcam_grid,
    plot_loss_curves,
    plot_pr_curves,
    plot_roc_curves,
    plot_segmentation_grid,
    plot_training_curves,
)
from src.evaluation.report import (
    DEFAULT_MISSING_OR_UNVALIDATED,
    EvaluationReportSchema,
    build_evaluation_report,
    generate_report_from_artifacts,
    render_markdown_report,
    save_evaluation_report,
    save_pdf_report,
)

__all__ = [
    "DEFAULT_MISSING_OR_UNVALIDATED",
    "EvaluationReportSchema",
    "build_evaluation_report",
    "compute_classification_metrics",
    "compute_hd95",
    "compute_segmentation_dataset_metrics",
    "compute_segmentation_metrics",
    "extract_mask_boundary",
    "generate_report_from_artifacts",
    "plot_accuracy_f1_curves",
    "plot_confusion_matrix",
    "plot_detection_grid",
    "plot_gradcam_grid",
    "plot_loss_curves",
    "plot_pr_curves",
    "plot_roc_curves",
    "plot_segmentation_grid",
    "plot_training_curves",
    "render_markdown_report",
    "save_evaluation_report",
    "save_pdf_report",
]
