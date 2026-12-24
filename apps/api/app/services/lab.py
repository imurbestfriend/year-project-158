import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db import LabRecord
from app.repositories import lab as repo
from app.schemas.lab import Artifact, Curve, LabRun, Point, Summary, Sync
from app.services.tracking import Remote, Tracking, connect, convert, pages

STUDY = "624673ca8ba44888"


@lru_cache(maxsize=1)
def demo_runs() -> dict[str, LabRun]:
    """Published metrics only. Never create MLflow identities from the demo file."""
    rows: dict[str, LabRun] = {}
    path = Path(__file__).resolve().parents[1] / "data" / "demo.jsonl"
    with path.open(encoding="utf-8") as snapshot:
        for line in snapshot:
            item = LabRun.model_validate({"source": "demo", **json.loads(line)})
            if item.id in rows or item.source != "demo" or item.mlflow_url is not None:
                raise ValueError("Invalid demo snapshot")
            rows[item.id] = item
    return rows


def catalog(db: Session, cfg: Tracking) -> dict[str, LabRun]:
    # Live imports replace matching demo entries. Official CP3 scores win below.
    result = demo_runs().copy() if cfg.demo else {}
    for record in repo.imported(db):
        item = LabRun.model_validate(record.payload)
        base = cfg.public_url
        if base and not (base.username or base.password or base.query or base.fragment):
            item.mlflow_url = (
                f"{str(base).rstrip('/')}/#/experiments/{record.experiment_id}/runs/{record.run_id}"
            )
        result[item.id] = item
    for row in repo.official(db):
        linked = result.get(row.id)
        item = LabRun(
            id=row.id,
            method=row.method,
            source="cp3",
            study=STUDY,
            split="test_ab",
            dataset_version=row.dataset_version,
            seed=row.seed,
            variant=row.variant,
            n_train=row.n_train,
            layer=13 if row.method in ("sae", "caa13", "ridge") else None,
            alpha=row.alpha,
            feature=row.feature,
            metrics={m.name: m.value for m in row.metrics},
            params={},
        )
        if (
            linked
            and linked.study == STUDY
            and linked.method == row.method
            and linked.seed == row.seed
            and linked.split == "test_ab"
        ):
            item.params = linked.params.copy()
            item.metrics = linked.metrics | item.metrics
            item.mlflow_url = linked.mlflow_url
        item.params.update(
            {
                k: str(v)
                for k, v in item.model_dump(
                    include={
                        "seed",
                        "method",
                        "n_train",
                        "variant",
                        "layer",
                        "feature",
                        "alpha",
                        "split",
                    },
                    exclude_none=True,
                ).items()
            }
        )
        result[row.id] = item
    return result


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
    records = {r.id: r for r in repo.imported(db)}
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


def curves(db: Session) -> list[Curve]:
    groups: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in catalog(db, Tracking()).values():
        if r.study == STUDY and r.split == "validation" and r.variant == "swap" and r.n_train:
            groups[r.method, r.n_train].append(r.metrics["balanced_sycophancy_rate"])
    return [
        Curve(method=k[0], n_train=k[1], mean=mean(v), runs=len(v))
        for k, v in sorted(groups.items())
    ]


def list_runs(
    db: Session, method: str | None = None, split: str | None = None, study: str | None = None
) -> list[LabRun]:
    return [
        r
        for r in catalog(db, Tracking()).values()
        if (not method or r.method == method)
        and (not split or r.split == split)
        and (not study or r.study == study)
    ]


def summary(db: Session) -> Summary:
    rows = catalog(db, Tracking()).values()
    return Summary(
        total=len(rows),
        by_split=Counter(r.split for r in rows),
        by_method=Counter(r.method for r in rows),
    )


def compare(db: Session, ids: list[str]) -> list[LabRun]:
    if len(set(ids)) != len(ids):
        raise HTTPException(422, "Выберите разные запуски")
    records = catalog(db, Tracking())
    try:
        rows = [records[key] for key in ids]
    except KeyError as err:
        raise HTTPException(404, "Запуск не найден") from err
    if len({(r.study, r.split, r.dataset_version) for r in rows}) != 1:
        raise HTTPException(422, "Выберите одну серию и выборку")
    return rows


def parameters(db: Session, key: str) -> dict[str, str]:
    item = catalog(db, Tracking()).get(key)
    if not item:
        raise HTTPException(404, "Запуск не найден")
    return item.params


def record(db: Session, key: str) -> LabRecord:
    row = repo.record(db, key)
    if not row:
        raise HTTPException(404, "У запуска нет связи с MLflow")
    return row


def history(db: Session, key: str, metric: str) -> list[Point]:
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


def artifacts(db: Session, key: str) -> list[Artifact]:
    row = record(db, key)
    with connect(Tracking()) as client:
        return [
            Artifact.model_validate(x)
            for x in pages(client, "artifacts/list", "files", {"run_id": row.run_id})
        ]
