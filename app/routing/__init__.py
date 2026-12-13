from fastapi import APIRouter

from routing.system import router as system_router

router = APIRouter()

router.include_router(system_router)


__all__ = ["router"]
