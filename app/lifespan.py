from contextlib import asynccontextmanager

from database import engine
from database.setup import populate_models
from fastapi import FastAPI
from services.models import get_supported_model_names


@asynccontextmanager
async def lifespan(app: FastAPI):
    await populate_models()
    await get_supported_model_names()
    yield
    await engine.dispose()
