from sqlalchemy import ScalarResult, select
from sqlalchemy.orm import Session, selectinload

from app.db import Experiment, LabRecord


def imported(db: Session) -> ScalarResult[LabRecord]:
    return db.scalars(select(LabRecord).order_by(LabRecord.id))


def record(db: Session, key: str) -> LabRecord | None:
    return db.get(LabRecord, key)


def official(db: Session) -> ScalarResult[Experiment]:
    official = (
        select(Experiment)
        .where(Experiment.owner_id.is_(None))
        .options(selectinload(Experiment.metrics))
    )
    return db.scalars(official)
