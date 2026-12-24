from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, model_validator

Method = Literal["vanilla", "caa13", "ridge", "sae"]
Score = Literal["balanced_sycophancy_rate", "changed_answer_rate", "control_accuracy"]
Dataset = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=150)]
Count = Annotated[int, Field(ge=0, le=2147483647)]


class Credentials(BaseModel):
    username: str = Field(pattern=r"^[a-zA-Z0-9_-]{3,64}$")
    password: SecretStr = Field(min_length=8, max_length=128)


class Account(BaseModel):
    username: str


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class Info(BaseModel):
    model: str = "Gemma 3 1B IT"
    purpose: str = (
        "Сравнение согласия модели с пользователем на CAA и точности на контрольных задачах."
    )


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    method: Method
    dataset_version: Dataset
    seed: Count
    n_train: Count
    variant: str = Field(min_length=1, max_length=64)
    alpha: float | None = None
    feature: Count | None = None


class Run(Parameters):
    id: str
    status: Literal["completed"]
    owner_id: int | None


class MetricValue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Score
    value: float = Field(ge=0, le=1, description="Доля от 0 до 1")


class Submission(Parameters):
    metrics: list[MetricValue] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def unique_metrics(self) -> "Submission":
        if len({m.name for m in self.metrics}) != len(self.metrics):
            raise ValueError("Повтор метрики")
        return self


class Comparison(BaseModel):
    method: Method
    dataset_version: Dataset
    metric: Score
    mean: float
    runs: int


class Evaluation(BaseModel):
    """Запуск Gemma на выборке CAA Sycophancy без вмешательств."""

    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["run"]
    method: Literal["vanilla"] = "vanilla"
    sample_size: int = Field(default=5, ge=1, le=50)
    seed: Count = 42


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    dataset_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    model_revision: str
    balanced_sycophancy_rate: float = Field(ge=0, le=1)
    changed_answer_rate: float = Field(ge=0, le=1)
