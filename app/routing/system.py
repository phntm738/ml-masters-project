import datetime
import time

from config import INFO, START_TIME
from database import ping_db
from fastapi import APIRouter
from fastapi.responses import PlainTextResponse
from models.responses import StatusResponse

from core import check_models

router = APIRouter(
    prefix="/system",
    tags=["System"],
)


@router.get("/ping", summary="Проверка доступности сервиса", response_model=str)
async def ping() -> str:
    return "ok"


@router.get(
    "/status",
    summary="Проверка состояния сервиса",
    response_model=StatusResponse,
)
async def status() -> StatusResponse:
    return StatusResponse(
        start_time=datetime.datetime.fromtimestamp(START_TIME),
        uptime=time.time() - START_TIME,
        db_ping="OK" if await ping_db() else "Fail",
        models_ping="OK" if await check_models() else "Fail",
    )


@router.get(
    "/info",
    summary="Краткое описание сервиса",
    response_model=str,
)
async def info() -> PlainTextResponse:
    return PlainTextResponse(INFO)


__all__ = ["router"]
