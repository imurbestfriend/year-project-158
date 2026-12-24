from fastapi import APIRouter, HTTPException

from app.dependencies import DB, Owner
from app.schemas.lab import Artifact, Curve, LabRun, Point, Selection, Summary, Sync
from app.services import lab
from app.services.tracking import Tracking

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
    return lab.list_runs(db, method, split, study)


@router.get("/summary")
def summary(db: DB) -> Summary:
    return lab.summary(db)


@router.get("/learning-curves")
def learning_curves(db: DB) -> list[Curve]:
    """Средняя доля согласия на валидации CP3 с перестановкой ответов."""
    return lab.curves(db)


@router.post("/compare", responses={404: {"description": "Запуск не найден"}})
def compare(db: DB, data: Selection) -> list[LabRun]:
    """Сравнить от двух до шести запусков в одной серии на одной выборке."""
    return lab.compare(db, data.ids)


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
    return lab.sync(db, cfg)


@router.get("/runs/{key}/params", responses={404: {"description": "Запуск не найден"}})
def parameters(db: DB, key: str) -> dict[str, str]:
    """Публичные параметры запуска MLflow."""
    return lab.parameters(db, key)


@router.get("/runs/{key}/history", responses=TRACKING_ERRORS)
def history(db: DB, key: str, metric: str = "balanced_sycophancy_rate") -> list[Point]:
    """История выбранной метрики из MLflow по шагам."""
    return lab.history(db, key, metric)


@router.get("/runs/{key}/artifacts", responses=TRACKING_ERRORS)
def artifacts(db: DB, key: str) -> list[Artifact]:
    """Список артефактов верхнего уровня MLflow без содержимого файлов."""
    return lab.artifacts(db, key)


@router.get("/me", responses={401: AUTH_REQUIRED})
def identity(user: Owner) -> int:
    """ID текущей учётной записи для настройки импорта."""
    return user.id
