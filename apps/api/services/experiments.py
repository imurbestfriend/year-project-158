from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy.orm import Session

from apps.api.db import Experiment, Metric, User
from apps.api.schemas import Submission


def get(db: Session, id: str) -> Experiment:
    run = db.get(Experiment, id)
    if run is None:
        raise HTTPException(404, "Эксперимент не найден")
    return run


def save(db: Session, user: User, data: Submission) -> Experiment:
    run = Experiment(
        id=str(uuid4()),
        owner_id=user.id,
        status="completed",
        **data.model_dump(exclude={"metrics"}),
        metrics=[Metric(**m.model_dump()) for m in data.metrics],
    )
    db.add(run)
    db.commit()
    return run


def delete(db: Session, user: User, id: str) -> None:
    run = get(db, id)
    if run.owner_id != user.id:
        raise HTTPException(403, "Удалять можно только свои эксперименты")
    db.delete(run)
    db.commit()
