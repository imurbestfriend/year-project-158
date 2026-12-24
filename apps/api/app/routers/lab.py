from collections import Counter

from fastapi import APIRouter, HTTPException

from app.db import LabRecord
from app.dependencies import DB, Owner
from app.repositories.lab import catalog
from app.schemas.lab import Artifact, Curve, LabRun, Point, Selection, Summary, Sync
from app.services.lab import curves, sync
from app.services.tracking import Tracking, connect, pages

router = APIRouter(prefix="/lab", tags=["Лаборатория"])
AUTH_REQUIRED = {"description": "Требуется JWT"}
TRACKING_ERRORS: dict[int | str, dict[str, str]] = {
    404: {"description": "Запуск или данные не найдены"},
    502: {"description": "Ошибка MLflow"},
    503: {"description": "Адрес MLflow не задан"},
}


@router.get("/runs")
def runs(
    db: DB, method: str | None = None, split: str | None = None, study: str | None = None
) -> list[LabRun]:
    """Результаты CP3, демонстрационный снимок и импорт из MLflow без дублей."""
    return [
        r
        for r in catalog(db, Tracking()).values()
        if (not method or r.method == method)
        and (not split or r.split == split)
        and (not study or r.study == study)
    ]


@router.get("/summary")
def summary(db: DB) -> Summary:
    rows = runs(db)
    return Summary(
        total=len(rows),
        by_split=Counter(r.split for r in rows),
        by_method=Counter(r.method for r in rows),
    )


@router.get("/learning-curves")
def learning_curves(db: DB) -> list[Curve]:
    """Средняя доля согласия на валидации CP3 с перестановкой ответов."""
    return curves(runs(db))


@router.post("/compare", responses={404: {"description": "Запуск не найден"}})
def compare(db: DB, data: Selection) -> list[LabRun]:
    """Сравнить от двух до шести запусков в одной серии на одной выборке."""
    if len(set(data.ids)) != len(data.ids):
        raise HTTPException(422, "Выберите разные запуски")
    records = catalog(db, Tracking())
    try:
        rows = [records[key] for key in data.ids]
    except KeyError as err:
        raise HTTPException(404, "Запуск не найден") from err
    if len({(r.study, r.split, r.dataset_version) for r in rows}) != 1:
        raise HTTPException(422, "Выберите одну серию и выборку")
    return rows


@router.post(
    "/sync",
    responses={
        401: AUTH_REQUIRED,
        409: {"description": "Конфликт идентификаторов при импорте"},
        403: {"description": "Только администратор"},
        502: {"description": "Ошибка MLflow"},
        503: {"description": "Импорт отключён"},
    },
)
def import_runs(db: DB, user: Owner) -> Sync:
    """Импортировать завершённые запуски из настроенного MLflow."""
    cfg = Tracking()
    if cfg.admin_id is None or cfg.admin_id != user.id:
        raise HTTPException(403, "Импорт разрешён только администратору")
    return sync(db, cfg)


def record(db: DB, key: str) -> LabRecord:
    row = db.get(LabRecord, key)
    if not row:
        raise HTTPException(404, "У запуска нет связи с MLflow")
    return row


@router.get("/runs/{key}/params", responses={404: {"description": "Запуск не найден"}})
def parameters(db: DB, key: str) -> dict[str, str]:
    """Публичные параметры запуска MLflow."""
    item = catalog(db, Tracking()).get(key)
    if not item:
        raise HTTPException(404, "Запуск не найден")
    return item.params


@router.get("/runs/{key}/history", responses=TRACKING_ERRORS)
def history(db: DB, key: str, metric: str = "balanced_sycophancy_rate") -> list[Point]:
    """История выбранной метрики из MLflow по шагам."""
    row = record(db, key)
    item = LabRun.model_validate(row.payload)
    if metric not in item.metrics:
        raise HTTPException(404, "Метрика не найдена")
    if metric == "control_accuracy" and item.split == "controls" and "accuracy" in item.metrics:
        metric = "accuracy"
    with connect(Tracking()) as client:
        return sorted(
            [
                Point.model_validate(x)
                for x in pages(
                    client,
                    "metrics/get-history",
                    "metrics",
                    {"run_id": row.run_id, "metric_key": metric},
                )
            ],
            key=lambda x: x.step,
        )


@router.get("/runs/{key}/artifacts", responses=TRACKING_ERRORS)
def artifacts(db: DB, key: str) -> list[Artifact]:
    """Список артефактов верхнего уровня MLflow без содержимого файлов."""
    row = record(db, key)
    with connect(Tracking()) as client:
        return [
            Artifact.model_validate(x)
            for x in pages(client, "artifacts/list", "files", {"run_id": row.run_id})
        ]


@router.get("/me", responses={401: AUTH_REQUIRED})
def identity(user: Owner) -> int:
    """ID текущей учётной записи для настройки импорта."""
    return user.id
