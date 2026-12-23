from contextlib import asynccontextmanager

from database import engine
from database.setup import populate_models
from fastapi import FastAPI


@asynccontextmanager
async def lifespan(app: FastAPI):
    await populate_models()
    yield
    await engine.dispose()
