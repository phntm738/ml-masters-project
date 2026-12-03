from collections.abc import Generator
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from wfdb import Record, rdrecord
from xgboost import XGBClassifier, XGBModel

MODELS_DIR = "models"
DATA_DIR = "data"
RECORD_DIR = "records"


def save_model(model, filename: str) -> None:
    dir_path = Path(MODELS_DIR)
    dir_path.mkdir(parents=True, exist_ok=True)

    if isinstance(model, XGBModel):
        model.save_model(f"{dir_path}/{filename}.json")
    else:
        joblib.dump(model, f"{dir_path}/{filename}.joblib")


def load_model(filename: str):
    path = Path(MODELS_DIR) / filename

    joblib_path = path.with_suffix(".joblib")
    json_path = path.with_suffix(".json")

    if joblib_path.exists():
        return joblib.load(joblib_path)

    if json_path.exists():
        model = XGBClassifier()
        model.load_model(str(json_path))
        return model

    raise FileNotFoundError(f"No model found for {filename}")


def save_data(filename: str, x: np.ndarray, y: np.ndarray) -> None:
    dir_path = Path(DATA_DIR)
    dir_path.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        f"{dir_path}/{filename}.npz",
        x=x,
        y=y,
    )


def load_data(filename: str) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(f"{DATA_DIR}/{filename}.npz")
    return d["x"], d["y"]


def load_record(ecg_id: int, record_dir: str = RECORD_DIR) -> Record:
    subfolder = f"{(ecg_id // 1000) * 1000:05d}"
    record_name = f"{ecg_id:05d}_lr"
    return rdrecord(record_name=f"{record_dir}/{subfolder}/{record_name}")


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
