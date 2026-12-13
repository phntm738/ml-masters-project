from fastapi import APIRouter

router = APIRouter(
    prefix="/system",
    tags=["System"],
)


@router.get("/ping", response_model=str)
async def ping() -> str:
    return "ok"


@router.get(
    "/status",
    # TODO: specify response model
)
async def status():
    raise NotImplementedError()


__all__ = ["router"]
