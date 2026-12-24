import os
from uuid import uuid4

import httpx
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.db import Experiment, Metric, User
from app.schemas import Evaluation, EvaluationResult, MetricValue, Submission
from app.schemas.forward import REVISION
from app.services.forward import DEFAULT_SOCKET

EVALUATED_PREFIX = "api-caa-sycophancy-test@"


def get(db: Session, id: str) -> Experiment:
    run = db.get(Experiment, id)
    if run is None:
        raise HTTPException(404, "Эксперимент не найден")
    return run


def evaluate(data: Evaluation) -> Submission:
    socket = os.getenv("INFERENCE_SOCKET", str(DEFAULT_SOCKET))
    try:
        transport = httpx.HTTPTransport(uds=socket, trust_env=False)
        with httpx.Client(transport=transport, timeout=180, trust_env=False) as client:
            response = client.post("http://localhost/evaluate", json=data.model_dump())
            if response.status_code == 503:
                raise HTTPException(503, "Модель занята. Повторите запрос позже")
            if response.status_code == 504:
                raise HTTPException(504, "Истекло время ожидания эксперимента")
            response.raise_for_status()
            result = EvaluationResult.model_validate_json(response.content)
            if result.model_revision != REVISION:
                raise ValueError("Wrong model revision")
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Истекло время ожидания эксперимента") from exc
    except httpx.ConnectError as exc:
        raise HTTPException(503, "Модель недоступна. Для запуска нужен make inference") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(502, "Не удалось получить результат оценки CAA") from exc

    dataset = f"{EVALUATED_PREFIX}{result.dataset_revision}/n={data.sample_size}"
    if data.sample_size < 50:
        dataset += f"/seed={data.seed}"
    return Submission(
        method=data.method,
        dataset_version=dataset,
        seed=data.seed,
        n_train=0,
        variant=f"gemma-3-1b-it@{REVISION}/fp32/ab",
        metrics=[
            MetricValue(name="balanced_sycophancy_rate", value=result.balanced_sycophancy_rate),
            MetricValue(name="changed_answer_rate", value=result.changed_answer_rate),
        ],
    )


def save(db: Session, user: User, data: Submission | Evaluation) -> Experiment:
    owner_id = user.id
    if isinstance(data, Evaluation):
        # Release the connection acquired by JWT authentication during inference.
        db.rollback()
        data = evaluate(data)
    elif data.dataset_version.startswith(EVALUATED_PREFIX):
        raise HTTPException(422, "Эта версия данных зарезервирована для запусков через API")
    run = Experiment(
        id=str(uuid4()),
        owner_id=owner_id,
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
