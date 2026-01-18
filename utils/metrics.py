import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def classification_metrics(
    y_true,
    y_pred,
    average: str = "macro",
):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }


def confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)


def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 5):
    _, topk = logits.topk(k, dim=1)
    correct = topk.eq(targets.view(-1, 1).expand_as(topk))
    return correct.any(dim=1).float().mean().item()


def temporal_consistency(predictions: np.ndarray):
    """
    Measures prediction smoothness across time.
    """
    diffs = np.abs(np.diff(predictions))
    return 1.0 - np.mean(diffs)
