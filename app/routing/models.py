from typing import Annotated

from auth import get_user
from database import get_session
from database.models import User
from fastapi import APIRouter, Depends, Query
from models.responses import ModelDataItem
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

# from core.predict import model_predict

router = APIRouter(
    tags=["Service"],
)

# TODO: add descriptions for routes


@router.get(
    "/list-models",
    response_model=list[ModelDataItem],
)
async def list_models(
    db_session: AsyncSession = Depends(get_session),
) -> list[ModelDataItem]:
    pass  # TODO: get all models from db


Result5 = Annotated[list[int], Field(min_length=5, max_length=5)]


@router.post(
    "/predict",
    response_model=Result5,
)
async def predict(
    # TODO: add csv file as body param and possibly set default for modelname
    model_name: str = Query(..., title="Model name"),
    tag: Annotated[str | None, Query(..., max_length=50)] = None,
    user: User = Depends(get_user),
    db_session: AsyncSession = Depends(get_session),
) -> Result5:
    # TODO: parse data from file, extract model_filepath from db by model_name
    # prediction = await model_predict(data, model_path)
    # TODO: add prediction result to history with tag
    # return prediction
    pass
