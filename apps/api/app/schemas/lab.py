from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat


class LabRun(BaseModel):
    id: str
    method: str
    source: Literal["cp3", "mlflow", "demo"]
    study: str
    split: Literal["validation", "test_ab", "controls"]
    dataset_version: str
    seed: int
    variant: str
    n_train: int | None = None
    layer: int | None = None
    alpha: FiniteFloat | None = None
    feature: int | None = None
    metrics: dict[str, FiniteFloat]
    params: dict[str, str]
    mlflow_url: str | None = None


class Selection(BaseModel):
    ids: list[str] = Field(min_length=2, max_length=6)


class Curve(BaseModel):
    method: str
    n_train: int
    mean: float
    runs: int


class Sync(BaseModel):
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    skipped: int = 0


class Point(BaseModel):
    step: int
    value: FiniteFloat


class Artifact(BaseModel):
    path: str
    is_dir: bool
    file_size: int | None = None


class Summary(BaseModel):
    total: int
    by_split: dict[str, int]
    by_method: dict[str, int]
