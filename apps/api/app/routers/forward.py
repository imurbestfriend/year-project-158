from fastapi import APIRouter

from app.schemas.forward import ForwardRequest, ForwardResponse
from app.services.forward import predict

router = APIRouter(tags=["Генерация"])


@router.post(
    "/forward",
    summary="Получить ответ Gemma 3 1B IT",
    responses={503: {"description": "Генерация отключена, модель недоступна или занята"}},
)
def forward(data: ForwardRequest) -> ForwardResponse:
    """Генерация по одному сообщению. В режиме sae на каждом шаге к последней позиции
    слоя 13 добавляется сдвиг вдоль признака 544 с коэффициентом 0,05.
    Ответ содержит только сгенерированный текст и параметры запуска.
    """
    return predict(data)
