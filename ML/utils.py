from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import TypedDict

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import f1_score, roc_auc_score
from wfdb import Record, rdrecord


class MetricsResult(TypedDict):
    macro_auroc: float | None
    macro_f1: float
    micro_f1: float
    per_class_auroc: list[float] | None


def evaluate_multilabel(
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


RECORD_DIR = "records"


def load_record(ecg_id: int, record_dir: str = RECORD_DIR) -> Record:
    subfolder = f"{(ecg_id // 1000) * 1000:05d}"
    record_name = f"{ecg_id:05d}_lr"
    return rdrecord(record_name=f"{record_dir}/{subfolder}/{record_name}")


MODELS_DIR = "models"


def save_model(model, filename: str) -> None:
    dir_path = Path(MODELS_DIR)
    dir_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, f"{dir_path}/{filename}.joblib")


def load_model(filename: str):
    model = joblib.load(f"{MODELS_DIR}/{filename}.joblib")
    return model


def _load_records(
    df: pd.DataFrame,
    record_dir: str,
    signal_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load all rows of df into (signals, targets) arrays, skipping failures."""

    signals, targets = [], []
    for _, row in df.iterrows():
        ecg_id = int(row["ecg_id"])
        try:
            rec = load_record(ecg_id=ecg_id, record_dir=record_dir)
            sig = getattr(rec, signal_key)
            if sig is None:
                print(f"Warning: no {signal_key} for ecg_id={ecg_id}")
                continue
            signals.append(sig.astype(np.float32))
            targets.append(np.asarray(row["target"], dtype=int))
        except Exception as e:
            print(f"Warning: failed to load ecg_id={ecg_id}: {e}")
            continue

    if not signals:
        return np.empty((0,)), np.empty((0,), dtype=int)
    return np.stack(signals), np.stack(targets)


def _load_records_chunked(
    df: pd.DataFrame,
    chunk_size: int,
    record_dir: str,
    signal_key: str,
) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
    n = len(df)
    for start in range(0, n, chunk_size):
        yield _load_records(df.iloc[start : start + chunk_size], record_dir, signal_key)


def load_records_and_targets(
    df: pd.DataFrame,
    chunk_size: int | None = None,
    record_dir: str = RECORD_DIR,
    signal_key: str = "p_signal",
) -> (
    tuple[np.ndarray, np.ndarray] | Generator[tuple[np.ndarray, np.ndarray], None, None]
):
    """
    Load PTB-XL records from a DataFrame.

    - chunk_size > 0  -> returns a generator yielding (signals, targets) chunks.
    - chunk_size is None -> returns a single (signals, targets) tuple directly.

    Targets are always returned as np.ndarray with shape (n, 5) and dtype int.
    """
    if chunk_size is None:
        return _load_records(df, record_dir, signal_key)

    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")

    return _load_records_chunked(df, chunk_size, record_dir, signal_key)
