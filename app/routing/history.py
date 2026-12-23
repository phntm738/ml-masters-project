from datetime import UTC, datetime
from typing import Annotated

from auth import get_user
from database import get_session
from database.models import ModelRequest, User
from fastapi import APIRouter, Depends, Query
from models.responses import HistoryItem
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(tags=["Service"])


@router.get(
    "/history",
    response_model=list[HistoryItem],
    summary="Get prediction history",
)
async def get_history(
    dt_from: Annotated[datetime | None, Query(title="Timestamp from")] = None,
    dt_to: Annotated[datetime | None, Query(title="Timestamp to")] = None,
    pagesize: int = Query(10, ge=1, title="Page size"),
    page: int = Query(1, ge=1, title="Page number"),
    user: User = Depends(get_user),
    db_session: AsyncSession = Depends(get_session),
) -> list[HistoryItem]:
    query = select(ModelRequest).where(ModelRequest.user_id == user.id)

    if dt_from is not None:
        dt_from = dt_from.replace(tzinfo=dt_from.tzinfo or UTC)
        query = query.where(ModelRequest.timestamp >= dt_from)

    if dt_to is not None:
        dt_to = dt_to.replace(tzinfo=dt_to.tzinfo or UTC)
        query = query.where(ModelRequest.timestamp <= dt_to)

    query = (
        query.order_by(ModelRequest.timestamp.desc(), ModelRequest.id.desc())
        .offset((page - 1) * pagesize)
        .limit(pagesize)
    )

    records = (await db_session.scalars(query)).all()

    return [
        HistoryItem(
            model_name=record.model.name,
            timestamp=record.timestamp,
            result=record.result,
            tag=record.tag,
        )
        for record in records
    ]


@router.delete(
    "/history",
    response_model=str,
    summary="Delete prediction history",
)
async def delete_history(
    dt_from: Annotated[datetime | None, Query(title="Timestamp from")] = None,
    dt_to: Annotated[datetime | None, Query(title="Timestamp to")] = None,
    user: User = Depends(get_user),
    db_session: AsyncSession = Depends(get_session),
) -> str:
    query = delete(ModelRequest).where(ModelRequest.user_id == user.id)

    if dt_from is not None:
        dt_from = dt_from.replace(tzinfo=dt_from.tzinfo or UTC)
        query = query.where(ModelRequest.timestamp >= dt_from)

    if dt_to is not None:
        dt_to = dt_to.replace(tzinfo=dt_to.tzinfo or UTC)
        query = query.where(ModelRequest.timestamp <= dt_to)

    await db_session.execute(query)

    return "ok"
