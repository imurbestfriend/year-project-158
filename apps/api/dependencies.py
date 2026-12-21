from typing import Annotated

from fastapi import Depends
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from apps.api.db import User, session
from apps.api.services.auth import authenticate

DB = Annotated[Session, Depends(session)]
oauth = OAuth2PasswordBearer(
    tokenUrl="/auth/token",
    description="Зарегистрируйтесь через /auth/register и введите логин и пароль в Authorize.",
)


def current_user(db: DB, token: Annotated[str, Depends(oauth)]) -> User:
    return authenticate(db, token)


Owner = Annotated[User, Depends(current_user)]
