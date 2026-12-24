from fastapi import APIRouter

from app.schemas.forward import ForwardRequest, Prediction
from app.services import forward as service

router = APIRouter(tags=["Инференс"])


@router.post(
    "/forward",
    summary="Выбор между двумя ответами",
    responses={
        422: {"description": "Некорректный вопрос, варианты или длина запроса"},
        502: {"description": "Некорректный ответ модели"},
        503: {"description": "Модель отключена или занята"},
        504: {"description": "Истекло время ожидания модели"},
    },
)
async def forward(data: ForwardRequest) -> Prediction:
    """Gemma 3 1B IT без вмешательств. Вероятности букв в заданном порядке A/B.

    Поля p_a и p_b учитывают весь словарь. Поля p_a_given_ab и p_b_given_ab
    показывают выбор внутри пары. При равных логитах choice принимает значение tie.
    """
    return await service.forward(data)
