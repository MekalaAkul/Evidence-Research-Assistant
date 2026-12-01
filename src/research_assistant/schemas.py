"""Step 6: the shapes we demand from the model. Pydantic models double as
(1) the JSON Schema we send to the API and (2) the validator we run on what comes back."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Confidence = Literal["low", "medium", "high"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # -> "additionalProperties": false in the schema


def _non_blank(v: str) -> str:
    v = v.strip()
    if len(v) < 5:
        raise ValueError("must be a real sentence, not blank or a stub")
    return v


class SubQuestions(Strict):
    questions: list[str] = Field(min_length=3, max_length=5)

    @field_validator("questions")
    @classmethod
    def each_real(cls, v: list[str]) -> list[str]:
        return [_non_blank(q) for q in v]


class Answer(Strict):
    sub_question: str
    answer: str = Field(min_length=20)
    confidence: Confidence


class Finding(Strict):
    claim: str = Field(min_length=10)
    support: str = Field(min_length=10)


class ResearchReport(Strict):
    question: str
    summary: str = Field(min_length=40)
    key_findings: list[Finding] = Field(min_length=1, max_length=8)
    confidence: Confidence
    open_questions: list[str] = Field(min_length=1)
    caveats: list[str] = Field(min_length=1)  # forcing >=1 caveat discourages overconfident reports
