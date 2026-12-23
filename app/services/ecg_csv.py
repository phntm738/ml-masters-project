"""Strict CSV contract: header + 1000 rows, 12 leads, mV, 100 Hz."""

import csv
import io
from pathlib import Path

import numpy as np
from fastapi import HTTPException, UploadFile

from core.ecg_features import LEADS

MAX_CSV_BYTES = 2 * 1024 * 1024


def parse_ecg_csv(content: bytes) -> np.ndarray:
    if not content:
        raise ValueError("CSV-файл пуст")
    if len(content) > MAX_CSV_BYTES:
        raise ValueError("CSV превышает 2 МиБ")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Ожидается UTF-8") from error
    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except csv.Error as error:
        raise ValueError("Некорректный CSV") from error
    if not rows or rows[0] != LEADS:
        raise ValueError("Заголовок должен быть: " + ",".join(LEADS))
    if len(rows) != 1001 or any(len(row) != 12 for row in rows[1:]):
        raise ValueError("Ожидается 1000 строк данных по 12 значений")
    try:
        signal = np.asarray(rows[1:], dtype=np.float64)
    except ValueError as error:
        raise ValueError(
            "Все значения должны быть числами; десятичный знак — точка"
        ) from error
    if not np.isfinite(signal).all():
        raise ValueError("Пропуски, NaN и Inf недопустимы")
    return signal


async def read_ecg_csv(file: UploadFile) -> np.ndarray:
    try:
        if Path(file.filename or "").suffix.lower() != ".csv":
            raise HTTPException(422, "Ожидается файл с расширением .csv")
        content = await file.read(MAX_CSV_BYTES + 1)
        if len(content) > MAX_CSV_BYTES:
            raise HTTPException(413, "Максимальный размер файла — 2 МиБ")
        try:
            return parse_ecg_csv(content)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
    finally:
        await file.close()
