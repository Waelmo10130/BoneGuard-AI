"""Tumor segmentation package for BoneGuard AI."""

from src.segmentation.dataset import (
    BTXRDSegmentationDataset,
    SegmentationDatasetStats,
    build_seg_eval_transform,
    build_seg_train_transform,
    create_segmentation_dataloaders,
    resize_image_and_mask,
    resize_mask,
)
from src.segmentation.model import PurePyTorchUNet, build_segmentation_model
from src.segmentation.predict import (
    SegmentationPredictor,
    create_mask_overlay,
    extract_mask_contours,
    map_prob_mask_to_original,
)
from src.segmentation.train import (
    CombinedSegmentationLoss,
    SoftDiceLoss,
    compute_hd95,
    compute_sample_segmentation_metrics,
    evaluate_segmentation,
    save_comparison_grid,
    train_segmentation,
)

__all__ = [
    "BTXRDSegmentationDataset",
    "CombinedSegmentationLoss",
    "PurePyTorchUNet",
    "SegmentationDatasetStats",
    "SegmentationPredictor",
    "SoftDiceLoss",
    "build_seg_eval_transform",
    "build_seg_train_transform",
    "build_segmentation_model",
    "compute_hd95",
    "compute_sample_segmentation_metrics",
    "create_mask_overlay",
    "create_segmentation_dataloaders",
    "evaluate_segmentation",
    "extract_mask_contours",
    "map_prob_mask_to_original",
    "resize_image_and_mask",
    "resize_mask",
    "save_comparison_grid",
    "train_segmentation",
]
