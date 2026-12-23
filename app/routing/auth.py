from auth import change_password, create_user, get_user, login_user
from database import get_session
from database.models import User
from fastapi import APIRouter, Depends, status
from models.requests import PasswordChangeData, UserData, UserRegisterData
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(
    prefix="/auth",
    tags=["Auth"],
)


@router.post(
    "/login",
    summary="Авторизация пользователя",
    description="Авторизует пользователя, возвращает JWT token",
    response_model=str,
)
async def login(
    user_data: UserData, db_session: AsyncSession = Depends(get_session)
) -> str:
    token = await login_user(user_data, db_session)
    return token


@router.post(
    "/register",
    summary="Создание пользователя",
    description="Создает пользователя, возвращает JWT token",
    response_model=str,
    status_code=status.HTTP_201_CREATED,
)
async def register(
    user_data: UserRegisterData, db_session: AsyncSession = Depends(get_session)
) -> str:
    token = await create_user(user_data, db_session)
    return token


@router.post(
    "/change-password",
    summary="Смена пароля пользователя",
    response_model=str,
)
async def change_user_password(
    password_data: PasswordChangeData,
    user: User = Depends(get_user),
    db_session: AsyncSession = Depends(get_session),
) -> str:
    await change_password(user, password_data, db_session)
    return "ok"
