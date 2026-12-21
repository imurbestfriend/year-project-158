from datetime import datetime, timedelta, timezone
from functools import lru_cache

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import HTTPException
from pydantic import Field, SecretStr
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from apps.api.db import DatabaseSettings, User
from apps.api.schemas import Credentials, Token


class Settings(DatabaseSettings):
    jwt_secret: SecretStr = Field(min_length=32)


@lru_cache
def settings() -> Settings:
    return Settings()


hasher = PasswordHasher()


def unauthorized() -> HTTPException:
    return HTTPException(401, "Требуется авторизация", headers={"WWW-Authenticate": "Bearer"})


def register(db: Session, data: Credentials) -> User:
    user = User(username=data.username, password_hash=hasher.hash(data.password.get_secret_value()))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(400, "Имя занято") from None
    return user


def login(db: Session, username: str, password: str) -> Token:
    user = db.scalar(select(User).where(User.username == username))
    if user is None:
        raise unauthorized()
    try:
        hasher.verify(user.password_hash, password)
    except VerifyMismatchError:
        raise unauthorized() from None
    expires = datetime.now(timezone.utc) + timedelta(minutes=30)
    return Token(
        access_token=jwt.encode(
            {"sub": str(user.id), "exp": expires},
            settings().jwt_secret.get_secret_value(),
            algorithm="HS256",
        )
    )


def authenticate(db: Session, token: str) -> User:
    try:
        claims = jwt.decode(
            token,
            settings().jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            options={"require": ["exp", "sub"]},
        )
        user = db.get(User, int(claims["sub"]))
    except (jwt.InvalidTokenError, ValueError):
        raise unauthorized() from None
    if user is None:
        raise unauthorized()
    return user
