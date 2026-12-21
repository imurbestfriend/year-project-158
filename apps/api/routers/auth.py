from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.security import OAuth2PasswordRequestForm

from apps.api.dependencies import DB
from apps.api.schemas import Account, Credentials, Token
from apps.api.services import auth

router = APIRouter(prefix="/auth", tags=["Авторизация"])


@router.post("/register", status_code=201, responses={400: {"description": "Имя занято"}})
def register(db: DB, data: Credentials) -> Account:
    """Создать пользователя."""
    return Account(username=auth.register(db, data).username)


@router.post("/token", responses={401: {"description": "Неверный логин или пароль"}})
def token(db: DB, form: Annotated[OAuth2PasswordRequestForm, Depends()]) -> Token:
    """Получить JWT на 30 минут."""
    return auth.login(db, form.username, form.password)
