from database import SessionLocal
from database.models import Model
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession


async def get_model_by_name(session: AsyncSession, name: str) -> Model | None:
    stmt = select(Model).where(Model.name == name)
    return (await session.execute(stmt)).scalar_one_or_none()


_model_names: list[str] = []


async def get_supported_model_names() -> list[str]:
    global _model_names
    if not _model_names:
        async with SessionLocal() as session:
            result = await session.execute(select(Model.name))
            _model_names = list(result.scalars().all())
    return _model_names


def invalidate_model_cache() -> None:
    global _model_names
    _model_names = []
