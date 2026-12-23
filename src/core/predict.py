"""Inference for the four models evaluated in ML/result.ipynb."""

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from starlette.concurrency import run_in_threadpool

from core.ecg_features import (
    LEADS,
    TARGET_ORDER,
    dwt_transform,
    extract_features,
    rf_features,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "ML" / "models"
DEFAULT_MODEL = "logreg_stats_v1"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str


MODEL_SPECS = (
    ModelSpec(
        "logreg_stats_v1", "Логистическая регрессия: 180 статистических признаков"
    ),
    ModelSpec("dwt_random_forest", "Random Forest: 240 DWT-признаков"),
    ModelSpec("g_boost_5_wrapped_ext", "XGBoost: 300 DWT-признаков"),
    ModelSpec("baseline", "Контрольная модель на частотах меток"),
)
SUPPORTED_NAMES = {s.name for s in MODEL_SPECS}


class ModelUnavailableError(RuntimeError):
    pass


def resolve_model_path(model_path: str) -> Path:
    path = Path(model_path)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if path.parent != MODEL_DIR.resolve() or path.stem not in SUPPORTED_NAMES:
        raise ModelUnavailableError("Модель не входит в поддерживаемый реестр")
    if path.suffix != ".joblib" or not path.is_file():
        raise ModelUnavailableError("Файл модели недоступен")
    return path


@lru_cache(maxsize=4)
def _load_model(path: str, modified_ns: int):
    # Legacy trusted artifacts refer to modules at ML/ as top-level modules.
    ml_path = str(ROOT / "ML")
    if ml_path not in sys.path:
        sys.path.insert(0, ml_path)
    return joblib.load(path)


def _predict(data, model_path: str) -> list[int]:
    signal = np.asarray(data, dtype=np.float64)
    if signal.shape != (1000, 12) or not np.isfinite(signal).all():
        raise ValueError("Ожидается конечный числовой массив (1000, 12)")
    try:
        path = resolve_model_path(model_path)
        model = _load_model(str(path), path.stat().st_mtime_ns)
        if path.stem == "logreg_stats_v1":
            if (
                model["target_order"] != TARGET_ORDER
                or model["leads"] != LEADS
                or model["sampling_rate"] != 100
                or model["signal_shape"] != [1000, 12]
                or model["signal_units"] != "mV"
            ):
                raise ValueError("Несовместимые метаданные модели")
            features = extract_features(signal, 100)
            if list(features) != model["feature_names"]:
                raise ValueError("Несовместимый порядок признаков")
            X = pd.DataFrame([features])
            result = (model["pipeline"].predict_proba(X) >= model["threshold"]).astype(
                int
            )
        elif path.stem == "dwt_random_forest":
            X = rf_features(signal)
            result = model.predict(X)
        elif path.stem == "g_boost_5_wrapped_ext":
            X = dwt_transform(signal.astype(np.float32)[None, ...])
            result = model.predict(X)
        else:
            # Preserve the baseline's saved sampling/majority behavior.
            X = signal.astype(np.float32)[None, ...]
            result = model.predict(X)
        if not np.isfinite(np.asarray(X)).all():
            raise ValueError("Некорректные признаки")
        result = np.asarray(result)
        if result.shape != (1, 5) or not np.isin(result, [0, 1]).all():
            raise ValueError("Некорректный результат модели")
        return [int(value) for value in result[0]]
    except ModelUnavailableError:
        raise
    except Exception as error:
        raise ModelUnavailableError("Не удалось выполнить предсказание") from error


async def model_predict(data, model_path: str) -> list[int]:
    # CPU-bound synchronous ML must not block the async event loop.
    return await run_in_threadpool(_predict, data, model_path)
