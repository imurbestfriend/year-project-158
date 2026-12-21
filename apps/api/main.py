from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from apps.api.db import Experiment, engine
from apps.api.dependencies import DB
from apps.api.routers import auth, experiments
from apps.api.schemas import Health, Info
from apps.api.services.auth import settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings()
    yield
    engine().dispose()


app = FastAPI(title="SAE Steering", description=Info().purpose, lifespan=lifespan)
app.include_router(auth.router)
app.include_router(experiments.router)


@app.get("/info")
def info() -> Info:
    """Описание исследования и модели."""
    return Info()


@app.get("/health", responses={503: {"description": "База недоступна"}})
def health(db: DB) -> Health:
    """Проверить доступ к таблице экспериментов."""
    try:
        db.execute(select(Experiment.id).limit(1))
    except SQLAlchemyError:
        raise HTTPException(503, "База недоступна") from None
    return Health()
