from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db import Experiment, LabRecord
from app.schemas.lab import LabRun
from app.services.tracking import Tracking

STUDY = "624673ca8ba44888"


def catalog(db: Session, cfg: Tracking) -> dict[str, LabRun]:
    result = {}
    for record in db.scalars(select(LabRecord).order_by(LabRecord.id)):
        item = LabRun.model_validate(record.payload)
        base = cfg.public_url
        if base and not (base.username or base.password or base.query or base.fragment):
            item.mlflow_url = (
                f"{str(base).rstrip('/')}/#/experiments/{record.experiment_id}/runs/{record.run_id}"
            )
        result[item.id] = item
    official = (
        select(Experiment)
        .where(Experiment.owner_id.is_(None))
        .options(selectinload(Experiment.metrics))
    )
    for row in db.scalars(official):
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
            item.params = linked.params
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
