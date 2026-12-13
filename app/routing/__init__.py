from fastapi import APIRouter

from routing.auth import router as auth_router
from routing.history import router as history_router
from routing.models import router as model_router
from routing.system import router as system_router

router = APIRouter()

router.include_router(auth_router)
router.include_router(model_router)
router.include_router(history_router)
router.include_router(system_router)


__all__ = ["router"]
