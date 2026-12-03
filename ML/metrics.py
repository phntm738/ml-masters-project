from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import f1_score, roc_auc_score


class MetricsResult(TypedDict):
    macro_auroc: float | None
    macro_f1: float
    micro_f1: float
    per_class_auroc: list[float] | None


def calculate_metrics(
    y_true: NDArray[np.int_],
    y_pred: NDArray[np.int_] | None = None,
    y_score: NDArray[np.floating] | None = None,
    threshold: float = 0.5,
) -> MetricsResult:
    """
    Compute Macro AUROC, Macro F1 and Micro F1 for multi-label classification.

    Parameters
    ----------
    y_true : NDArray[np.int_], shape (n_samples, n_classes)
        Ground-truth binary labels (0/1).  # Y_expected
    y_pred : NDArray[np.int_], shape (n_samples, n_classes), optional
        Hard predictions (0/1). Used for F1. If None, derived from y_score.
    y_score : NDArray[np.floating], shape (n_samples, n_classes), optional
        Probabilities / scores. Required for AUROC.
    threshold : float, default 0.5
        Threshold applied to y_score when y_pred is not provided.

    Returns
    -------
    MetricsResult
        Keys: macro_auroc, macro_f1, micro_f1, per_class_auroc.
        macro_auroc / per_class_auroc are None if y_score is not given.
    """
    y_true = np.asarray(y_true, dtype=int)

    # Resolve hard predictions
    if y_pred is None:
        if y_score is None:
            raise ValueError("Provide y_pred and/or y_score")
        y_pred = (np.asarray(y_score) >= threshold).astype(int)
    else:
        y_pred = np.asarray(y_pred, dtype=int)

    result: MetricsResult = {
        "macro_auroc": None,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "per_class_auroc": None,
    }

    if y_score is not None:
        y_score = np.asarray(y_score, dtype=float)
        per_class: list[float] = []
        for k in range(y_true.shape[1]):
            if len(np.unique(y_true[:, k])) < 2:
                per_class.append(float("nan"))
            else:
                per_class.append(float(roc_auc_score(y_true[:, k], y_score[:, k])))
        result["per_class_auroc"] = per_class
        result["macro_auroc"] = float(np.nanmean(per_class))

    return result
