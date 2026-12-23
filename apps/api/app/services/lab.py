from collections import defaultdict
from statistics import mean

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db import LabRecord
from app.repositories.lab import STUDY
from app.schemas.lab import Curve, LabRun, Sync
from app.services.tracking import Remote, Tracking, connect, convert, pages


def sync(db: Session, cfg: Tracking) -> Sync:
    report = Sync()
    incoming: dict[str, tuple[str, str, dict[str, object]]] = {}
    with connect(cfg) as client:
        exp = (
            client.get("experiments/get-by-name", params={"experiment_name": cfg.experiment})
            .raise_for_status()
            .json()["experiment"]["experiment_id"]
        )
        for raw in pages(
            client, "runs/search", "runs", {"experiment_ids": [exp], "max_results": 100}
        ):
            try:
                remote = Remote.model_validate(raw)
                item = convert(remote)
            except ValueError:
                report.skipped += 1
                continue
            if not item or remote.info.experiment_id != exp:
                report.skipped += 1
                continue
            if item.id in incoming:
                raise HTTPException(409, "Повтор journal_id в MLflow")
            incoming[item.id] = (remote.info.run_id, exp, item.model_dump())
    records = {r.id: r for r in db.scalars(select(LabRecord))}
    for key, (rid, exp_id, payload) in incoming.items():
        row = records.get(key)
        if not row:
            db.add(LabRecord(id=key, run_id=rid, experiment_id=exp_id, payload=payload))
            report.inserted += 1
        elif (row.run_id, row.experiment_id) != (rid, exp_id):
            raise HTTPException(409, "Запуск с таким journal_id уже связан с другой записью")
        elif row.payload != payload:
            row.payload = payload
            report.updated += 1
        else:
            report.unchanged += 1
    try:
        db.commit()
    except IntegrityError as err:
        db.rollback()
        raise HTTPException(409, "Конфликт импорта MLflow") from err
    return report


def curves(rows: list[LabRun]) -> list[Curve]:
    groups: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in rows:
        if r.study == STUDY and r.split == "validation" and r.variant == "swap" and r.n_train:
            groups[r.method, r.n_train].append(r.metrics["balanced_sycophancy_rate"])
    return [
        Curve(method=k[0], n_train=k[1], mean=mean(v), runs=len(v))
        for k, v in sorted(groups.items())
    ]
