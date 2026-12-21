"""Общий вызов из локального и командного маршрутов, без базы данных."""

from fastapi import HTTPException, UploadFile

from core.predict import (
    DEFAULT_MODEL,
    SUPPORTED_NAMES,
    ModelUnavailableError,
    model_predict,
)
from services.ecg_csv import read_ecg_csv


async def classify_csv(file: UploadFile, model_name: str = DEFAULT_MODEL) -> list[int]:
    if model_name not in SUPPORTED_NAMES:
        await file.close()
        raise HTTPException(404, "Неизвестная модель")
    signal = await read_ecg_csv(file)
    try:
        return await model_predict(signal, f"ML/models/{model_name}.joblib")
    except ModelUnavailableError as exc:
        raise HTTPException(503, "Модель недоступна") from exc
