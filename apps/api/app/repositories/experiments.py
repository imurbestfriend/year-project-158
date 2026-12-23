from collections.abc import Sequence
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import Experiment, Metric
from app.schemas import Comparison, Method, Score


def find(
    db: Session, method: Method | None, dataset_version: str | None, limit: int, offset: int
) -> Sequence[Experiment]:
    query = select(Experiment)
    if method:
        query = query.where(Experiment.method == method)
    if dataset_version:
        query = query.where(Experiment.dataset_version == dataset_version)
    return db.scalars(query.order_by(Experiment.id).offset(offset).limit(limit)).all()


def compare(
    db: Session, metric: Score, dataset_version: str | None, source: Literal["cp3", "user"]
) -> list[Comparison]:
    groups = (Experiment.dataset_version, Experiment.method)
    query = (
        select(*groups, func.avg(Metric.value), func.count())
        .join(Metric)
        .where(
            Metric.name == metric,
            Experiment.owner_id.is_(None) if source == "cp3" else Experiment.owner_id.is_not(None),
        )
    )
    if dataset_version:
        query = query.where(Experiment.dataset_version == dataset_version)
    rows = db.execute(query.group_by(*groups).order_by(*groups))
    return [
        Comparison(dataset_version=version, method=method, metric=metric, mean=mean, runs=count)
        for version, method, mean, count in rows
    ]
