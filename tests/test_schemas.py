import pytest
from pydantic import ValidationError

from research_assistant.schemas import Answer, ResearchReport, SubQuestions
from helpers import GOOD_REPORT, GOOD_SQ


def q(n):
    return {"questions": [f"Question number {i}?" for i in range(n)]}


@pytest.mark.parametrize("n", [3, 4, 5])
def test_subquestions_accepts_3_to_5(n):
    assert len(SubQuestions.model_validate(q(n)).questions) == n


@pytest.mark.parametrize("n", [0, 2, 6])
def test_subquestions_rejects_other_counts(n):
    with pytest.raises(ValidationError):
        SubQuestions.model_validate(q(n))


@pytest.mark.parametrize("bad", ["", "   ", "x", "a?"])
def test_subquestions_rejects_blank_or_stub_entries(bad):
    with pytest.raises(ValidationError):
        SubQuestions.model_validate({"questions": [bad, "A real question here?", "Another real question?"]})


def test_subquestions_rejects_wrong_key_like_the_live_model_did():
    """Failure B2: the live model answered {'sub_questions': [...]}."""
    with pytest.raises(ValidationError) as e:
        SubQuestions.model_validate({"sub_questions": q(3)["questions"]})
    msgs = {x["msg"] for x in e.value.errors()}
    assert "Field required" in msgs and "Extra inputs are not permitted" in msgs


def test_answer_rules():
    ok = {"sub_question": "x", "answer": "y" * 20, "confidence": "high"}
    assert Answer.model_validate(ok)
    for patch in ({"answer": "too short"}, {"confidence": "certain"}, {"extra": 1}):
        with pytest.raises(ValidationError):
            Answer.model_validate({**ok, **patch})


def test_valid_report_accepted():
    assert ResearchReport.model_validate(GOOD_REPORT).confidence == "low"


@pytest.mark.parametrize("patch", [
    {"caveats": []}, {"open_questions": []}, {"key_findings": []}, {"summary": "too short"},
    {"confidence": "very high"}, {"key_findings": [{"claim": "c" * 12, "support": "s" * 12}] * 9},
    {"key_findings": [{"claim": "short", "support": "s" * 12}]}, {"surprise": 1},
])
def test_report_rejects(patch):
    with pytest.raises(ValidationError):
        ResearchReport.model_validate({**GOOD_REPORT, **patch})


def test_json_schema_forbids_extra_properties_everywhere():
    """Strict mode on the API side relies on additionalProperties:false, including nested models."""
    sch = ResearchReport.model_json_schema()
    assert sch["additionalProperties"] is False
    assert sch["$defs"]["Finding"]["additionalProperties"] is False


def test_json_schema_carries_the_bounds():
    sch = SubQuestions.model_json_schema()["properties"]["questions"]
    assert (sch["minItems"], sch["maxItems"]) == (3, 5)


def test_round_trip():
    r = ResearchReport.model_validate(GOOD_REPORT)
    assert ResearchReport.model_validate_json(r.model_dump_json()) == r
