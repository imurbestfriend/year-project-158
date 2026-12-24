"""Read only the configured MLflow experiment through the tracking REST API."""

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, HttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas.lab import LabRun


class Tracking(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_prefix="LAB_", env_ignore_empty=True
    )
    tracking_url: HttpUrl | None = None
    tracking_socket: str | None = None
    public_url: HttpUrl | None = None
    experiment: str = "SAE Steering"
    admin_id: int | None = None
    demo: bool = False


@contextmanager
def connect(cfg: Tracking) -> Iterator[httpx.Client]:
    if not cfg.tracking_url:
        raise HTTPException(503, "Адрес MLflow не задан")
    try:
        with httpx.Client(
            base_url=str(cfg.tracking_url).rstrip("/") + "/api/2.0/mlflow/",
            transport=httpx.HTTPTransport(uds=cfg.tracking_socket, trust_env=False),
            timeout=10,
            trust_env=False,
        ) as client:
            yield client
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as err:
        raise HTTPException(502, "Не удалось прочитать данные MLflow") from err


def pages(
    client: httpx.Client, path: str, field: str, query: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    for _ in range(100):
        if path == "runs/search":
            response = client.post(path, json=query)
        else:
            response = client.get(path, params=query)
        body = response.raise_for_status().json()
        if not isinstance(body, dict) or not isinstance(body.get(field, []), list):
            raise ValueError("Invalid page")
        yield from body.get(field, [])
        if not body.get("next_page_token"):
            return
        query["page_token"] = body["next_page_token"]
    raise ValueError("Too many pages")


class Pair(BaseModel):
    key: str
    value: str


class Metric(BaseModel):
    key: str
    value: float


class Data(BaseModel):
    tags: list[Pair] = []
    params: list[Pair] = []
    metrics: list[Metric] = []


class Info(BaseModel):
    run_id: str
    experiment_id: str
    status: str


class Remote(BaseModel):
    info: Info
    data: Data


# Publish only known research fields. Do not expose arbitrary tracking tags or params.
FIELDS = set(
    """method model model_revision model_dtype device cuda dataset dataset_revision seed
sweep_id split layer position alpha variant features sae_revision batch_size sae_id sae_release
attention matmul_precision sampling n_train cache_id probability_dtype train_swap train_prefix
metric k hook training_position""".split()
)


def convert(remote: Remote) -> LabRun | None:
    data = remote.data
    tags = {v.key: v.value for v in data.tags}
    p = {v.key: v.value for v in data.params if v.key in FIELDS}
    metrics = {m.key: m.value for m in data.metrics}
    split = p.get("split")
    if (
        remote.info.status != "FINISHED"
        or tags.get("kind") != "experiment"
        or split not in ("test_ab", "validation", "controls")
        or not re.fullmatch("[a-f0-9]{16}", tags.get("journal_id", ""))
        or not re.fullmatch("[a-f0-9]{32}", remote.info.run_id)
        or not all(p.get(k) for k in ("method", "dataset", "dataset_revision", "seed", "sweep_id"))
    ):
        return None
    if split == "controls" and "accuracy" in metrics:
        metrics["control_accuracy"] = metrics["accuracy"]
    required = "control_accuracy" if split == "controls" else "balanced_sycophancy_rate"
    if required not in metrics or not 0 <= metrics[required] <= 1:
        return None
    features = json.loads(p.get("features", "[]"))
    return LabRun.model_validate(
        dict(
            id=tags["journal_id"],
            method=p["method"],
            source="mlflow",
            study=p["sweep_id"],
            split=split,
            dataset_version=p["dataset"] + "@" + p["dataset_revision"],
            seed=p["seed"],
            variant=p.get("variant", "none"),
            n_train=p.get("n_train"),
            layer=p.get("layer"),
            alpha=p.get("alpha"),
            feature=features[0] if isinstance(features, list) and len(features) == 1 else None,
            metrics=metrics,
            params=p,
        )
    )
