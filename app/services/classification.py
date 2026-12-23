"""Общий вызов из локального и командного маршрутов, без базы данных."""

from fastapi import HTTPException, UploadFile
from services.ecg_csv import read_ecg_csv

from core.predict import (
    ModelUnavailableError,
    model_predict,
)


async def classify_csv(file: UploadFile, model_path: str) -> list[int]:
    """if model_name not in SUPPORTED_NAMES:
    await file.close()
    raise HTTPException(404, "Неизвестная модель")"""
    signal = await read_ecg_csv(file)
    try:
        return await model_predict(signal, model_path)
    except ModelUnavailableError as exc:
        raise HTTPException(503, "Модель недоступна") from exc
