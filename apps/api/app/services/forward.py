import logging
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from fastapi import HTTPException

from app.schemas.forward import ForwardRequest, ForwardResponse, Steering

if TYPE_CHECKING:
    from sae_steering.models.generation import Generator

logger = logging.getLogger(__name__)
_lock = Lock()


@lru_cache(maxsize=1)
def load_generator(directory: Path) -> "Generator":
    from sae_steering.models.generation import Generator

    return Generator(directory)


def predict(data: ForwardRequest) -> ForwardResponse:
    directory = os.getenv("FORWARD_DIR")
    if not directory:
        raise HTTPException(503, "Генерация отключена. Запустите API с compose.forward.yml.")
    # A forward hook is shared by all requests using this model, including vanilla.
    if not _lock.acquire(blocking=False):
        raise HTTPException(503, "Модель занята. Повторите запрос позже.")
    try:
        generator = load_generator(Path(directory))
        steering = None
        if data.mode == "sae":
            steering = Steering(
                layer=generator.layer, feature=generator.feature, alpha=generator.alpha
            )
        text = generator.generate(data.prompt, data.max_new_tokens, steer=steering is not None)
        return ForwardResponse(
            mode=data.mode, max_new_tokens=data.max_new_tokens, steering=steering, text=text
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.error("Ошибка генерации Gemma (%s)", type(exc).__name__)
        raise HTTPException(503, "Проверьте зависимости и файлы весов Gemma и SAE.") from exc
    finally:
        _lock.release()
