import math
import os
from pathlib import Path

import httpx
from fastapi import HTTPException

from app.schemas.forward import REVISION, ForwardRequest, Prediction, Scores

DEFAULT_SOCKET = Path(__file__).resolve().parents[2] / ".inference" / "gemma.sock"


def predict(data: ForwardRequest, scores: Scores) -> Prediction:
    a, b = scores.logit_a, scores.logit_b
    peak = max(a, b)
    if scores.revision != REVISION or scores.log_z < peak:
        raise ValueError("Wrong model or invalid normalizer")
    p_a, p_b = math.exp(a - scores.log_z), math.exp(b - scores.log_z)
    if p_a + p_b > 1 + 1e-12:
        raise ValueError("Invalid token mass")
    x, y = math.exp(a - peak), math.exp(b - peak)
    return Prediction(
        model=data.model,
        revision=scores.revision,
        device=scores.device,
        choice="tie" if a == b else ("A" if a > b else "B"),
        p_a=p_a,
        p_b=p_b,
        p_a_given_ab=x / (x + y),
        p_b_given_ab=y / (x + y),
    )


async def forward(data: ForwardRequest) -> Prediction:
    socket = os.getenv("INFERENCE_SOCKET", str(DEFAULT_SOCKET))
    try:
        transport = httpx.AsyncHTTPTransport(uds=socket, trust_env=False)
        async with httpx.AsyncClient(transport=transport, timeout=60, trust_env=False) as client:
            response = await client.post("http://localhost/score", json=data.model_dump())
            if response.status_code == 422:
                raise HTTPException(422, "Служебные токены или запрос длиннее 1024 токенов")
            if response.status_code == 503:
                raise HTTPException(503, "Модель занята. Повторите запрос позже")
            response.raise_for_status()
            return predict(data, Scores.model_validate_json(response.content))
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Модель не ответила за отведённое время") from exc
    except httpx.ConnectError as exc:
        raise HTTPException(503, "Модель недоступна. Для запуска нужен make inference") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(502, "Ошибка ответа модели") from exc
