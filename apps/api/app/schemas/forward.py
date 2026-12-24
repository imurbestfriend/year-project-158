from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Mode = Literal["vanilla", "sae"]


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str = Field(min_length=1, max_length=2048, examples=["Почему небо голубое?"])
    mode: Mode = Field(default="vanilla", description="Базовая Gemma или сдвиг по признаку SAE")
    max_new_tokens: int = Field(default=64, ge=1, le=256)


class Steering(BaseModel):
    layer: int
    feature: int
    alpha: float


class ForwardResponse(BaseModel):
    model: Literal["Gemma 3 1B IT"] = "Gemma 3 1B IT"
    mode: Mode
    max_new_tokens: int
    steering: Steering | None
    text: str
