from typing import Annotated, Literal

from auth import get_user
from database import get_session
from database.models import Model, ModelRequest, User
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from models.responses import ModelDataItem
from pydantic import Field
from services.classification import classify_csv
from services.models import get_model_by_name, get_supported_model_names
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.predict import DEFAULT_MODEL

router = APIRouter(tags=["Service"])
Result5 = Annotated[list[Literal[0, 1]], Field(min_length=5, max_length=5)]


@router.get("/list-models", summary="Список моделей с локальными файлами")
async def list_models(
    db_session: AsyncSession = Depends(get_session),
) -> list[ModelDataItem]:
    stmt = select(Model)
    result = await db_session.execute(stmt)
    models = result.scalars().all()

    return [
        ModelDataItem(
            name=m.name,
            description=m.description,
        )
        for m in models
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
    db_session: AsyncSession = Depends(get_session),
) -> list[int]:
    if model_name not in await get_supported_model_names():
        raise HTTPException(
            status_code=404, detail=f"Unsupported model: {model_name}"
        )  # TODO: change text

    model = await get_model_by_name(db_session, model_name)
    if model is None:
        raise HTTPException(
            status_code=404, detail=f"Model '{model_name}' not found"
        )  # TODO: change text

    result = await classify_csv(file, model.filepath)

    db_session.add(
        ModelRequest(
            user_id=user.id,
            model_id=model.id,
            result=result,
            tag=tag,
        )
    )
    return result
