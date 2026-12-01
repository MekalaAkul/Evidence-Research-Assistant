import json

import pytest

from research_assistant.errors import AuthError, ModelOutputError, TransientError
from research_assistant.schemas import SubQuestions
from research_assistant.structured import StructuredOutputError, generate_structured, response_format_for
from helpers import FIXTURES, GOOD_SQ, ScriptedLLM, make_settings, trunc

MSGS = [{"role": "user", "content": "Topic: coral"}]
GOOD = json.dumps(GOOD_SQ)


def gen(script, settings=None, **ov):
    llm = ScriptedLLM(script)
    ov.setdefault("max_completion_tokens", 1000)
    return llm, generate_structured(llm, settings or make_settings(), MSGS, SubQuestions, **ov)


def fails(script, settings=None, **ov):
    llm = ScriptedLLM(script)
    ov.setdefault("max_completion_tokens", 1000)
    with pytest.raises(StructuredOutputError) as e:
        generate_structured(llm, settings or make_settings(), MSGS, SubQuestions, **ov)
    return llm, e.value


def budgets(llm):
    return [c["ov"]["max_completion_tokens"] for c in llm.calls]


def test_valid_first_try_makes_one_call_with_a_strict_schema():
    llm, out = gen([GOOD])
    assert out.questions == GOOD_SQ["questions"] and len(llm.calls) == 1
    rf = llm.calls[0]["ov"]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True and rf["json_schema"]["name"] == "SubQuestions"
    assert rf == response_format_for(SubQuestions)


def test_default_token_budget_comes_from_settings():
    llm = ScriptedLLM([GOOD])
    generate_structured(llm, make_settings(max_completion_tokens=1234), MSGS, SubQuestions)
    assert budgets(llm) == [1234]


def test_overrides_are_passed_through():
    llm, _ = gen([GOOD], temperature=0.1)
    assert llm.calls[0]["ov"]["temperature"] == 0.1


def test_markdown_fence_is_repaired_and_the_bad_reply_is_shown_back():
    fenced = "```json\n" + GOOD + "\n```"
    llm, out = gen([fenced, GOOD])
    assert out and len(llm.calls) == 2
    sent = llm.calls[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert sent[1]["content"] == fenced and "Invalid JSON" in sent[2]["content"]


def test_schema_violation_is_repaired_with_a_specific_complaint():
    llm, _ = gen([json.dumps({"questions": ["Only one?", "And two?"]}), GOOD])
    assert "questions" in llm.calls[1]["messages"][-1]["content"] and "at least 3" in llm.calls[1]["messages"][-1]["content"]


def test_extra_field_is_reported():
    llm, _ = gen([json.dumps({**GOOD_SQ, "note": "hi"}), GOOD])
    assert "note" in llm.calls[1]["messages"][-1]["content"] and "Extra inputs" in llm.calls[1]["messages"][-1]["content"]


def test_repair_message_never_echoes_offending_values():
    bad = json.dumps({"questions": ["ZZZSECRETZZZ", "b", "c"]})
    llm, _ = gen([bad, GOOD])
    assert "ZZZSECRETZZZ" not in llm.calls[1]["messages"][-1]["content"]   # complaint = location + message only


@pytest.mark.parametrize("bad,kind", [("not json at all", "invalid_json"), ('{"questions": "a string"}', "schema_violation")])
def test_failure_kinds_are_classified(bad, kind):
    _, err = fails([bad] * 3)
    assert [h["kind"] for h in err.history] == [kind] * 3


def test_repair_budget_is_bounded_and_failures_are_logged(logs):
    llm, err = fails(["nope"] * 3)
    assert len(llm.calls) == 3 and len(err.history) == 3 and isinstance(err, ModelOutputError)
    assert [e["next"] for e in logs.events("structured_failed")] == ["repair", "repair", "give_up"]


def test_zero_repairs_means_a_single_attempt():
    llm, _ = fails(["nope"], make_settings(max_repairs=0))
    assert len(llm.calls) == 1


def test_success_after_repair_is_logged(logs):
    gen(["nope", GOOD])
    ok = logs.events("structured_ok")[0]
    assert (ok["attempts"], ok["repairs_used"], ok["schema"]) == (2, 1, "SubQuestions")


# ---- truncation: the step-9 fix ------------------------------------------------------------
def test_reasoning_ate_the_budget_doubles_it_and_adds_no_message():
    llm, out = gen([trunc("", reasoning=998), GOOD])
    assert out and budgets(llm) == [1000, 2000] and len(llm.calls[1]["messages"]) == 1


def test_doubling_is_capped():
    llm, _ = gen([trunc(""), trunc(""), trunc(""), GOOD], make_settings(max_repairs=3), max_completion_tokens=3000)
    assert budgets(llm) == [3000, 6000, 8000, 8000]


def test_long_but_sane_truncated_text_also_gets_more_room():
    llm, _ = gen([trunc((FIXTURES / "normal_citations.txt").read_text()), GOOD])
    assert budgets(llm) == [1000, 2000]


def test_truncation_without_a_result_is_treated_as_needing_room():
    from research_assistant.errors import TruncatedError
    llm, _ = gen([TruncatedError("cut"), GOOD])
    assert budgets(llm) == [1000, 2000]


def test_real_repetition_loop_keeps_the_budget_and_is_not_echoed_back():
    loop = (FIXTURES / "repetition_loop.txt").read_text()
    llm, out = gen([trunc(loop), GOOD])
    assert out and budgets(llm) == [1000, 1000]
    sent = llm.calls[1]["messages"]
    assert len(sent) == 2 and "K. K. K." not in json.dumps(sent) and "SHORT" in sent[-1]["content"]


def test_loop_every_time_gives_up_without_inflating_the_budget():
    loop = (FIXTURES / "repetition_loop.txt").read_text()
    llm, err = fails([trunc(loop)] * 3)
    assert budgets(llm) == [1000] * 3 and {h["kind"] for h in err.history} == {"truncated_runaway"}


# ---- other failure shapes ---------------------------------------------------------------------
def test_groq_rejecting_the_json_is_repaired_using_failed_generation():
    e = ModelOutputError("json_validate_failed")
    e.failed_generation = '{"questions": ["a", "b"}'
    llm, out = gen([e, GOOD])
    assert out and llm.calls[1]["messages"][1] == {"role": "assistant", "content": '{"questions": ["a", "b"}'}


@pytest.mark.parametrize("exc", [AuthError("bad key", status=401), TransientError("down")])
def test_non_model_errors_propagate_unwrapped_and_are_not_repaired(exc):
    llm = ScriptedLLM([exc, GOOD])
    with pytest.raises(type(exc)):
        generate_structured(llm, make_settings(), MSGS, SubQuestions)
    assert len(llm.calls) == 1


def test_caller_messages_are_not_mutated():
    msgs = [{"role": "user", "content": "Topic"}]
    generate_structured(ScriptedLLM(["nope", GOOD]), make_settings(), msgs, SubQuestions)
    assert msgs == [{"role": "user", "content": "Topic"}]


def test_doubling_never_shrinks_a_budget_already_above_the_ceiling():
    llm, _ = gen([trunc(""), trunc(""), GOOD], max_completion_tokens=16000)
    assert budgets(llm) == [16000, 16000, 16000]


def test_blank_reply_is_repaired_without_a_blank_assistant_message():
    from research_assistant.errors import EmptyOutputError
    from helpers import make_result
    llm, out = gen([EmptyOutputError("no text", result=make_result("  ")), GOOD])
    sent = llm.calls[1]["messages"]
    assert out and [m["role"] for m in sent] == ["user", "user"] and "no text" in sent[1]["content"]
