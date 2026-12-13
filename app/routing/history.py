from datetime import datetime
from typing import Annotated

from auth import get_user
from database import get_session
from database.models import User
from fastapi import APIRouter, Depends, Query
from models.responses import HistoryItem
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(
    tags=["Service"],
)

# TODO: add route descriptions


@router.get(
    "/history",
    response_model=list[HistoryItem],
)
async def get_history(
    dt_from: Annotated[datetime | None, Query(..., title="Timestamp from")] = None,
    dt_to: Annotated[datetime | None, Query(..., title="Timestamp to")] = None,
    pagesize: int = Query(10, title="Page size"),
    page: int = Query(1, title="Page number"),
    user: User = Depends(get_user),
    db_session: AsyncSession = Depends(get_session),
) -> list[HistoryItem]:
    pass  # TODO: get ModelRequests from db and apply paging.
    # If dt_from or dt_to are None, ignore them while filtering


@router.delete("/history", response_model=str)
async def delete_history(
    dt_from: Annotated[datetime | None, Query(..., title="Timestamp from")] = None,
    dt_to: Annotated[datetime | None, Query(..., title="Timestamp to")] = None,
    user: User = Depends(get_user),
    db_session: AsyncSession = Depends(get_session),
) -> str:
    # TODO: delete specified records
    return "ok"
