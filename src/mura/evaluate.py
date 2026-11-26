"""Study-level and image-level evaluation for Stanford MURA binary pretraining."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.mura.dataset import MURA_CLASS_NAMES, MURADataset, load_mura_manifest


def aggregate_study_predictions(
    image_probs: Sequence[float],
    study_ids: Sequence[str],
    study_labels: Sequence[int],
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Aggregate image-level Abnormal probabilities by study_id (Stanford MURA protocol)."""
    probs_by_study: Dict[str, List[float]] = defaultdict(list)
    label_by_study: Dict[str, int] = {}

    for prob, sid, lbl in zip(image_probs, study_ids, study_labels):
        probs_by_study[str(sid)].append(float(prob))
        label_by_study[str(sid)] = int(lbl)

    ordered_studies = sorted(probs_by_study.keys())
    y_true_study = np.array([label_by_study[s] for s in ordered_studies], dtype=np.int64)
    y_prob_study = np.array(
        [float(np.mean(probs_by_study[s])) for s in ordered_studies], dtype=np.float64
    )
    y_pred_study = (y_prob_study >= threshold).astype(np.int64)

    study_acc = float(accuracy_score(y_true_study, y_pred_study)) if len(y_true_study) else 0.0
    if len(np.unique(y_true_study)) > 1:
        study_auroc: Optional[float] = float(roc_auc_score(y_true_study, y_prob_study))
        study_kappa: Optional[float] = float(cohen_kappa_score(y_true_study, y_pred_study))
    else:
        study_auroc = None
        study_kappa = None

    cm = confusion_matrix(y_true_study, y_pred_study, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # Image-level metrics
    y_true_img = np.asarray(study_labels, dtype=np.int64)
    y_prob_img = np.asarray(image_probs, dtype=np.float64)
    y_pred_img = (y_prob_img >= threshold).astype(np.int64)
    img_acc = float(accuracy_score(y_true_img, y_pred_img)) if len(y_true_img) else 0.0
    img_auroc = (
        float(roc_auc_score(y_true_img, y_prob_img))
        if len(np.unique(y_true_img)) > 1
        else None
    )

    return {
        "num_images": int(len(y_true_img)),
        "num_studies": int(len(ordered_studies)),
        "threshold": float(threshold),
        "class_names": list(MURA_CLASS_NAMES),
        "study_level": {
            "accuracy": round(study_acc, 6),
            "auroc": round(study_auroc, 6) if study_auroc is not None else None,
            "cohen_kappa": round(study_kappa, 6) if study_kappa is not None else None,
            "sensitivity": round(sensitivity, 6),
            "specificity": round(specificity, 6),
            "confusion_matrix": cm.tolist(),
        },
        "image_level": {
            "accuracy": round(img_acc, 6),
            "auroc": round(img_auroc, 6) if img_auroc is not None else None,
        },
    }


@torch.no_grad()
def evaluate_mura_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Run validation inference on a MURA DataLoader returning study & image metrics."""
    model.eval()
    probs: List[float] = []
    study_ids: List[str] = []
    labels: List[int] = []

    for batch in loader:
        images, y, meta = batch
        images = images.to(device, non_blocking=True)
        logits = model(images).squeeze(-1)
        p = torch.sigmoid(logits).detach().cpu().numpy().tolist()
        if isinstance(p, float):
            p = [p]
        probs.extend(float(v) for v in p)
        labels.extend(int(v) for v in y.tolist())
        study_ids.extend(str(s) for s in meta["study_id"])

    return aggregate_study_predictions(probs, study_ids, labels, threshold=threshold)


def main() -> None:
    from src.mura.pretrain import MURAPretrainModel
    from src.utils.device import get_device

    parser = argparse.ArgumentParser(description="Evaluate MURA pretrained binary model.")
    parser.add_argument("--checkpoint", default="models/mura_pretrained.pth")
    parser.add_argument("--mura-dir", default="data/raw/mura/MURA-v1.1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default="outputs/reports/mura_eval_report.json")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    backbone_name = ckpt.get("backbone", "efficientnet_b0")
    image_size: Tuple[int, int] = tuple(ckpt.get("image_size", [384, 384]))  # type: ignore[assignment]

    model = MURAPretrainModel(
        backbone_name=backbone_name,
        pretrained=False,
        dropout=float(ckpt.get("dropout", 0.3)),
        projection_dim=int(ckpt.get("projection_dim", 128)),
    )
    model.load_state_dict(ckpt["model_state_dict"])

    device = get_device("auto")
    model.to(device)

    valid_df = load_mura_manifest(args.mura_dir, split="valid", verify_files=True)
    ds = MURADataset(
        valid_df,
        mode="supervised",
        image_size=image_size,
        return_metadata=True,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    metrics = evaluate_mura_model(model, loader, device=device, threshold=args.threshold)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
