import time

from auth.password_manager import PasswordManager
from auth.token_manager import TokenManager
from database import get_session
from database.models import User
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from models.requests import PasswordChangeData, UserData, UserRegisterData
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import lazyload

security = HTTPBearer()


async def _get_user_by_id(
    session: AsyncSession, user_id: int, lazy_load: bool = False
) -> User | None:
    stmt = select(User).where(User.id == user_id)
    if lazy_load:
        stmt = stmt.options(lazyload(User.requests))

    return (await session.execute(stmt)).scalar_one_or_none()


async def _get_user_by_username(
    session: AsyncSession, username: str, lazy_load: bool = False
) -> User | None:
    stmt = select(User).where(User.username == username)
    if lazy_load:
        stmt = stmt.options(lazyload(User.requests))

    result = await session.execute(stmt)
    return result.scalar_one_or_none()


def _create_user_token(user_id: int) -> str:
    issue_time = int(time.time())

    data = {"uid": user_id, "iat": issue_time, "exp": issue_time + 86400}
    return TokenManager.encode_token(data)


async def _create_user(session: AsyncSession, user_data: UserRegisterData) -> User:
    user_data = user_data.model_dump()

    password: str = user_data.pop("password")
    user_data.pop("password_confirm", None)
    user_data["password_hash"] = PasswordManager.hash_password(password)

    user = User(**user_data)

    session.add(user)
    await session.flush()
    await session.refresh(user)

    return user


async def login_user(user_data: UserData, db_session: AsyncSession) -> str:
    user = await _get_user_by_username(db_session, user_data.username, lazy_load=True)
    if user is None:
        raise HTTPException(status_code=401, detail="Incorrect username or password")

    if not PasswordManager.verify_password(user_data.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Incorrect username or password")

    return _create_user_token(user.id)


async def create_user(user_data: UserRegisterData, db_session: AsyncSession) -> str:
    if user_data.password != user_data.password_confirm:
        raise HTTPException(status_code=400, detail="Password mismatch")

    user = await _get_user_by_username(db_session, user_data.username, lazy_load=True)
    if user is not None:
        raise HTTPException(status_code=400, detail="Username taken")

    try:
        user = await _create_user(db_session, user_data)
    except IntegrityError:
        raise HTTPException(status_code=400, detail="Username taken") from None

    return _create_user_token(user.id)


async def change_password(
    user: User, password_data: PasswordChangeData, db_session: AsyncSession
) -> None:
    if not PasswordManager.verify_password(
        password_data.old_password, user.password_hash
    ):
        raise HTTPException(status_code=400, detail="Incorrect old password")

    if password_data.new_password != password_data.new_password_confirm:
        raise HTTPException(status_code=400, detail="Password mismatch")

    user.password_hash = PasswordManager.hash_password(password_data.new_password)
    await db_session.flush()


async def get_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db_session: AsyncSession = Depends(get_session),
) -> User:
    token_data = TokenManager.decode_token(credentials.credentials)

    user = await _get_user_by_id(db_session, token_data["uid"])
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid token")

    return user
