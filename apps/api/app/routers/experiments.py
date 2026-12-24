from typing import Literal

from fastapi import APIRouter, Query

from app.dependencies import DB, Owner
from app.repositories import experiments as repo
from app.schemas import Comparison, Dataset, Evaluation, Method, MetricValue, Run, Score, Submission
from app.services import experiments as service

router = APIRouter(tags=["Эксперименты"])


@router.get("/experiments")
def experiments(
    db: DB,
    method: Method | None = None,
    dataset_version: Dataset | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0, le=2147483647),
) -> list[Run]:
    """Получить страницу завершённых запусков по возрастанию ID."""
    return [
        Run.model_validate(r, from_attributes=True)
        for r in repo.find(db, method, dataset_version, limit, offset)
    ]


@router.get("/experiments/{id}", responses={404: {"description": "Запуск не найден"}})
def experiment(db: DB, id: str) -> Run:
    """Посмотреть параметры запуска."""
    return Run.model_validate(service.get(db, id), from_attributes=True)


@router.get("/experiments/{id}/metrics", responses={404: {"description": "Запуск не найден"}})
def metrics(db: DB, id: str) -> list[MetricValue]:
    """Получить измеренные доли. Отсутствующие метрики пропускаются."""
    return [
        MetricValue.model_validate(m, from_attributes=True) for m in service.get(db, id).metrics
    ]


@router.get("/models/compare")
def compare(
    db: DB,
    metric: Score = "balanced_sycophancy_rate",
    dataset_version: Dataset | None = None,
    source: Literal["cp3", "user"] = "cp3",
) -> list[Comparison]:
    """Сравнить методы отдельно по CP3 или по пользовательским запускам."""
    return repo.compare(db, metric, dataset_version, source)


@router.post(
    "/experiments",
    status_code=201,
    summary="Запустить оценку CAA или опубликовать готовые метрики",
    responses={
        401: {"description": "Требуется JWT"},
        502: {"description": "Ошибка оценки или загрузки CAA"},
        503: {"description": "Модель отключена или занята"},
        504: {"description": "Истекло время ожидания эксперимента"},
    },
)
def create(db: DB, user: Owner, data: Evaluation | Submission) -> Run:
    """С action=run выполняется синхронная оценка Gemma в порядках A/B и B/A.
    Для публикации готового результата передаются параметры и metrics без action.
    Метрики доступны по GET /experiments/{id}/metrics.
    """
    return Run.model_validate(service.save(db, user, data), from_attributes=True)


@router.delete(
    "/experiments/{id}",
    status_code=204,
    responses={
        401: {"description": "Требуется JWT"},
        403: {"description": "Нет прав"},
        404: {"description": "Запуск не найден"},
    },
)
def delete(db: DB, user: Owner, id: str) -> None:
    """Удалить свой запуск и его метрики."""
    service.delete(db, user, id)
