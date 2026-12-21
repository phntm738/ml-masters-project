from typing import Annotated, Literal

from auth import get_user
from database.models import User
from fastapi import APIRouter, Depends, File, Query, UploadFile
from models.responses import ModelDataItem
from pydantic import Field
from services.classification import classify_csv

from core.predict import DEFAULT_MODEL, MODEL_DIR, MODEL_SPECS

router = APIRouter(tags=["Service"])
Result5 = Annotated[list[Literal[0, 1]], Field(min_length=5, max_length=5)]


@router.get("/list-models", summary="Список моделей с локальными файлами")
def list_models() -> list[ModelDataItem]:
    return [
        ModelDataItem(name=spec.name, description=spec.description)
        for spec in MODEL_SPECS
        if (MODEL_DIR / f"{spec.name}.joblib").is_file()
    ]


@router.post(
    "/predict",
    response_model=Result5,
    summary="Классификация одной ЭКГ из CSV",
    description=(
        "CSV UTF-8: заголовок I,II,III,AVR,AVL,AVF,V1,V2,V3,V4,V5,V6; "
        "1000 строк, 100 Гц, мВ. Ответ: [NORM, MI, STTC, CD, HYP]. "
        "Единицы и частоту пользователь гарантирует при подготовке CSV."
    ),
    responses={
        401: {"description": "Нужна авторизация"},
        404: {"description": "Неизвестная модель"},
        413: {"description": "Файл превышает 2 МиБ"},
        422: {"description": "Некорректный запрос или CSV"},
        503: {"description": "Модель недоступна"},
    },
)
async def predict(
    file: Annotated[UploadFile, File(description="Одна ЭКГ, файл .csv")],
    model_name: Annotated[
        str, Query(alias="modelname", min_length=1, max_length=100)
    ] = DEFAULT_MODEL,
    tag: Annotated[str | None, Query(max_length=50)] = None,
    user: User = Depends(get_user),
) -> list[int]:
    result = await classify_csv(file, model_name)
    # Здесь команда может сохранить user.id, model_name, result и tag.
    return result
