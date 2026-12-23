import json
from collections.abc import AsyncGenerator

from config import DB_POOL_SIZE, DB_URL, DEBUG
from database.models import Model
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

engine: AsyncEngine = create_async_engine(
    DB_URL,
    echo=DEBUG,
    pool_pre_ping=True,
    pool_size=DB_POOL_SIZE,
)


SessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with SessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def ping_db() -> bool:
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


async def populate_models() -> None:
    async with SessionLocal() as session:
        try:
            with open("data/model_data_init.json", encoding="utf-8") as f:
                data = json.load(f)

            by_name = {item["name"]: item for item in data}

            existing_result = await session.execute(
                select(Model).where(Model.name.in_(by_name.keys()))
            )
            existing_by_name = {m.name: m for m in existing_result.scalars()}

            for name, item in by_name.items():
                model = existing_by_name.get(name)
                if model is None:
                    session.add(
                        Model(
                            name=name,
                            description=item["description"],
                            filepath=item["filepath"],
                        )
                    )
                else:
                    model.description = item["description"]
                    model.filepath = item["filepath"]

            await session.commit()
        except Exception:
            await session.rollback()
        finally:
            await session.close()
