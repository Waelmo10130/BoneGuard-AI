"""Controlled synthetic-logits tests for classification evaluation metrics.

Verifies mathematically (against hand-calculated ground truth) that
``compute_classification_metrics``:
1. Computes Accuracy, Macro F1, Malignant Recall/Sensitivity, and FN counts
   identically to exact analytical values for ``[Normal=0, Benign=1, Malignant=2]``.
2. Computes OvR ROC-AUC and PR-AUC from continuous ``softmax(logits)``
   probabilities rather than hard ``argmax`` predictions (proving two logit
   matrices with identical ``argmax`` produce different ROC-AUC and PR-AUC).
3. Produces the confusion matrix with exact ``row=true, col=pred`` ordering
   ``[Normal, Benign, Malignant]`` (verified on asymmetric off-diagonal errors).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.annotations import CLASS_3_NAMES
from src.evaluation.metrics import compute_classification_metrics


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def test_controlled_logits_exact_metrics_and_probabilistic_auc() -> None:
    """Two logit matrices with identical argmax yield identical CM/F1/Acc but distinct ROC/PR-AUC."""
    class_names = list(CLASS_3_NAMES)  # ["Normal", "Benign", "Malignant"]
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)

    # Both logits_a and logits_b produce identical argmax = [0, 1, 1, 0, 2, 1]:
    #   Normal    (0): [0, 1] -> row 0 = [1, 1, 0]
    #   Benign    (1): [1, 0] -> row 1 = [1, 1, 0]
    #   Malignant (2): [2, 1] -> row 2 = [0, 1, 1]
    logits_a = np.array(
        [
            [4.0, 0.0, 0.0],   # true=0, argmax=0 (high p0)
            [0.5, 1.0, -2.0],  # true=0, argmax=1 (substantial p0)
            [0.0, 4.0, 0.0],   # true=1, argmax=1 (high p1)
            [1.0, 0.6, -2.0],  # true=1, argmax=0 (substantial p1)
            [0.0, 0.0, 4.0],   # true=2, argmax=2 (high p2)
            [-2.0, 1.0, 0.8],  # true=2, argmax=1 (high p2, ranks 2nd among all samples)
        ],
        dtype=np.float64,
    )

    logits_b = np.array(
        [
            [1.0, 0.0, 0.9],   # true=0, argmax=0 (weak p0, high p2 false alarm)
            [-5.0, 3.0, 2.5],  # true=0, argmax=1 (near-zero p0)
            [0.9, 1.0, 0.0],   # true=1, argmax=1 (weak p1)
            [3.0, -5.0, 2.5],  # true=1, argmax=0 (near-zero p1)
            [0.9, 0.0, 1.0],   # true=2, argmax=2 (weak p2)
            [2.5, 3.0, -5.0],  # true=2, argmax=1 (near-zero p2)
        ],
        dtype=np.float64,
    )

    probs_a = _softmax(logits_a)
    probs_b = _softmax(logits_b)
    # Cross-check against PyTorch softmax used in src/classification/evaluate.py
    assert np.allclose(probs_a, torch.softmax(torch.from_numpy(logits_a), dim=1).numpy())
    assert np.allclose(probs_b, torch.softmax(torch.from_numpy(logits_b), dim=1).numpy())

    pred_a = np.argmax(probs_a, axis=1)
    pred_b = np.argmax(probs_b, axis=1)
    expected_pred = np.array([0, 1, 1, 0, 2, 1], dtype=np.int64)
    assert np.array_equal(pred_a, expected_pred)
    assert np.array_equal(pred_b, expected_pred)

    # Pass y_pred=None so compute_classification_metrics derives argmax from y_prob
    metrics_a = compute_classification_metrics(
        y_true=y_true,
        y_pred=None,
        y_prob=probs_a,
        class_names=class_names,
        malignant_class="Malignant",
    )
    metrics_b = compute_classification_metrics(
        y_true=y_true,
        y_pred=None,
        y_prob=probs_b,
        class_names=class_names,
        malignant_class="Malignant",
    )

    expected_cm = [
        [1, 1, 0],
        [1, 1, 0],
        [0, 1, 1],
    ]
    # Exact hand-calculated thresholded metrics:
    #   Normal:    TP=1, FP=1, FN=1, TN=3 -> P=1/2, R=1/2, Spec=3/4, F1=1/2
    #   Benign:    TP=1, FP=2, FN=1, TN=2 -> P=1/3, R=1/2, Spec=2/4, F1=2/5
    #   Malignant: TP=1, FP=0, FN=1, TN=4 -> P=1.0, R=1/2, Spec=4/4, F1=2/3
    #   Accuracy = 3/6 = 0.5
    #   Macro Precision = (1/2 + 1/3 + 1) / 3 = 11/18
    #   Macro Recall    = (1/2 + 1/2 + 1/2) / 3 = 0.5
    #   Macro F1        = (1/2 + 2/5 + 2/3) / 3 = 47/90
    for m in (metrics_a, metrics_b):
        assert m["confusion_matrix"] == expected_cm
        assert m["accuracy"] == pytest.approx(0.5, abs=1e-12)
        assert m["macro_precision"] == pytest.approx(11.0 / 18.0, abs=1e-12)
        assert m["macro_recall"] == pytest.approx(0.5, abs=1e-12)
        assert m["macro_f1"] == pytest.approx(47.0 / 90.0, abs=1e-12)
        assert m["malignant_sensitivity"] == pytest.approx(0.5, abs=1e-12)
        assert m["malignant_false_negatives"] == 1
        assert m["malignant_false_negative_rate"] == pytest.approx(0.5, abs=1e-12)
        assert m["per_class"]["Normal"]["f1"] == pytest.approx(0.5, abs=1e-12)
        assert m["per_class"]["Benign"]["f1"] == pytest.approx(0.4, abs=1e-12)
        assert m["per_class"]["Malignant"]["f1"] == pytest.approx(2.0 / 3.0, abs=1e-12)
        assert m["per_class"]["Normal"]["specificity"] == pytest.approx(0.75, abs=1e-12)
        assert m["per_class"]["Benign"]["specificity"] == pytest.approx(0.5, abs=1e-12)
        assert m["per_class"]["Malignant"]["specificity"] == pytest.approx(1.0, abs=1e-12)

    # Verify ROC-AUC and PR-AUC are computed from continuous probabilities, NOT argmax
    expected_roc_a = float(
        roc_auc_score(y_true, probs_a, labels=[0, 1, 2], multi_class="ovr", average="macro")
    )
    expected_roc_b = float(
        roc_auc_score(y_true, probs_b, labels=[0, 1, 2], multi_class="ovr", average="macro")
    )
    expected_pr_a = float(
        np.mean([average_precision_score((y_true == c).astype(int), probs_a[:, c]) for c in range(3)])
    )
    expected_pr_b = float(
        np.mean([average_precision_score((y_true == c).astype(int), probs_b[:, c]) for c in range(3)])
    )

    hard_onehot = np.eye(3, dtype=np.float64)[expected_pred]
    hard_roc = float(
        roc_auc_score(y_true, hard_onehot, labels=[0, 1, 2], multi_class="ovr", average="macro")
    )

    assert metrics_a["auroc_macro_ovr"] == pytest.approx(expected_roc_a, abs=1e-12)
    assert metrics_b["auroc_macro_ovr"] == pytest.approx(expected_roc_b, abs=1e-12)
    assert metrics_a["pr_auc_macro"] == pytest.approx(expected_pr_a, abs=1e-12)
    assert metrics_b["pr_auc_macro"] == pytest.approx(expected_pr_b, abs=1e-12)

    # Prove identical argmax matrices produce strictly different ROC-AUC and PR-AUC
    assert metrics_a["auroc_macro_ovr"] > metrics_b["auroc_macro_ovr"]
    assert metrics_a["pr_auc_macro"] > metrics_b["pr_auc_macro"]
    assert metrics_a["auroc_macro_ovr"] != pytest.approx(hard_roc, abs=1e-4)
    assert metrics_b["auroc_macro_ovr"] != pytest.approx(hard_roc, abs=1e-4)


def test_controlled_confusion_matrix_asymmetric_row_col_ordering() -> None:
    """Verify exact row=true, col=pred ordering [Normal, Benign, Malignant] on asymmetric counts."""
    class_names = list(CLASS_3_NAMES)
    # Support: Normal=3, Benign=2, Malignant=4
    y_true = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    # Predictions:
    #   Normal (3):    2 predicted Normal, 1 predicted Malignant  -> row 0 = [2, 0, 1]
    #   Benign (2):    2 predicted Benign                       -> row 1 = [0, 2, 0]
    #   Malignant (4): 1 predicted Normal, 2 Benign, 1 Malig    -> row 2 = [1, 2, 1]
    y_pred = np.array([0, 0, 2, 1, 1, 0, 1, 1, 2], dtype=np.int64)

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=None,
        class_names=class_names,
        malignant_class="Malignant",
    )

    # Deliberately non-symmetric CM so row/col transposition fails
    expected_cm = [
        [2, 0, 1],
        [0, 2, 0],
        [1, 2, 1],
    ]
    assert metrics["confusion_matrix"] == expected_cm
    assert metrics["accuracy"] == pytest.approx(5.0 / 9.0, abs=1e-12)

    # Malignant (index 2): TP=1, FN=3 (1 Normal + 2 Benign), FP=1 (1 Normal), TN=4
    assert metrics["malignant_sensitivity"] == pytest.approx(1.0 / 4.0, abs=1e-12)
    assert metrics["malignant_false_negatives"] == 3
    assert metrics["malignant_false_negative_rate"] == pytest.approx(0.75, abs=1e-12)
    assert metrics["malignant_metrics"]["false_positives"] == 1
    assert metrics["malignant_metrics"]["precision"] == pytest.approx(0.5, abs=1e-12)
    assert metrics["per_class"]["Benign"]["recall"] == pytest.approx(1.0, abs=1e-12)
    assert metrics["per_class"]["Benign"]["precision"] == pytest.approx(0.5, abs=1e-12)
