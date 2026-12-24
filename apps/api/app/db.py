from collections.abc import Iterator
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import JSON, Engine, Float, ForeignKey, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str


@lru_cache
def engine() -> Engine:
    return create_engine(DatabaseSettings().database_url, pool_pre_ping=True)


def session() -> Iterator[Session]:
    with Session(engine()) as db:
        yield db


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str]


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    owner_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    method: Mapped[str]
    dataset_version: Mapped[str]
    seed: Mapped[int]
    n_train: Mapped[int]
    variant: Mapped[str]
    alpha: Mapped[float | None] = mapped_column(Float)
    feature: Mapped[int | None]
    status: Mapped[str]
    metrics: Mapped[list["Metric"]] = relationship(
        cascade="all, delete-orphan", order_by="Metric.name"
    )


class Metric(Base):
    __tablename__ = "metrics"
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True
    )
    name: Mapped[str] = mapped_column(primary_key=True)
    value: Mapped[float]


class LabRecord(Base):
    __tablename__ = "lab_runs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), unique=True)
    experiment_id: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict[str, object]] = mapped_column(JSON)
