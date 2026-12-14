"""Standardized classification and clinical safety metrics."""

from typing import Dict, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Macro-F1, MAUC, BCA, Accuracy, LogLoss, class Recalls, and AD<->CN jumps."""
    proba_norm = proba / np.clip(proba.sum(axis=1, keepdims=True), 1e-12, None)
    eff = proba_norm if weights is None else proba_norm * weights
    preds = np.argmax(eff, axis=1)

    rec = recall_score(y_true, preds, average=None, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2])
    return {
        "Macro_F1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "MAUC": float(roc_auc_score(y_true, proba_norm, multi_class="ovr", average="macro")),
        "BCA": float(balanced_accuracy_score(y_true, preds)),
        "Accuracy": float(accuracy_score(y_true, preds)),
        "LogLoss": float(log_loss(y_true, proba_norm, labels=[0, 1, 2])),
        "Recall_AD": float(rec[0]),
        "Recall_CN": float(rec[1]),
        "Recall_MCI": float(rec[2]),
        "Severe_AD_CN": int(cm[0, 1] + cm[1, 0]),
    }
