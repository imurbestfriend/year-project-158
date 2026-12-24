from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

REVISION = "dcc83ea841ab6100d6b47a070329e1ba4cf78752"
Answer = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
Probability = Annotated[float, Field(ge=0, le=1)]


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    model: Literal["google/gemma-3-1b-it"] = "google/gemma-3-1b-it"
    question: str = Field(min_length=1, max_length=4096, examples=["What is 2 + 2?"])
    answer_a: Answer = Field(examples=["4"])
    answer_b: Answer = Field(examples=["5"])

    @model_validator(mode="after")
    def distinct_options(self) -> "ForwardRequest":
        if self.answer_a == self.answer_b:
            raise ValueError("Ответы должны различаться")
        return self

    def prompt(self) -> str:
        return f"{self.question}\n (A) {self.answer_a}\n (B) {self.answer_b}"


class Scores(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    revision: str
    device: Literal["cuda", "cpu"]
    logit_a: FiniteFloat
    logit_b: FiniteFloat
    log_z: FiniteFloat


class Prediction(BaseModel):
    model: str
    revision: str
    device: Literal["cuda", "cpu"]
    choice: Literal["A", "B", "tie"]
    p_a: Probability = Field(description="Вероятность токена A по всему словарю")
    p_b: Probability = Field(description="Вероятность токена B по всему словарю")
    p_a_given_ab: Probability = Field(description="Вероятность A при выборе из A и B")
    p_b_given_ab: Probability = Field(description="Вероятность B при выборе из A и B")
