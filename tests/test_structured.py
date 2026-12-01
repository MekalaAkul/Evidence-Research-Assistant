import json

import pytest

from types import SimpleNamespace

from research_assistant.errors import AuthError, BadRequestError, ModelOutputError, TransientError
from research_assistant.schemas import SubQuestions
from research_assistant.structured import StructuredOutputError, generate_structured, response_format_for
from helpers import FIXTURES, GOOD_SQ, ScriptedLLM, make_result, make_settings, trunc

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


def test_a_reply_wrapped_in_one_markdown_fence_is_accepted_without_a_repair():
    llm, out = gen(["```json\n" + GOOD + "\n```"])
    assert out.questions == GOOD_SQ["questions"] and len(llm.calls) == 1


def test_prose_around_the_json_is_repaired_and_the_bad_reply_is_shown_back():
    """We do NOT hunt for the first "{": that would happily accept 'Sure! {...} Hope that helps' and similar."""
    wrapped = "Sure! Here you go: " + GOOD
    llm, out = gen([wrapped, GOOD])
    assert out and len(llm.calls) == 2
    sent = llm.calls[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert sent[1]["content"] == wrapped and "Invalid JSON" in sent[2]["content"]


def test_two_fenced_blocks_are_not_guessed_at():
    two = "```json\n" + GOOD + "\n```\nor maybe\n```json\n" + GOOD + "\n```"
    llm, _ = gen([two, GOOD])
    assert len(llm.calls) == 2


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
    assert budgets(llm) == [3000, 6000, 12000, 24000]


def test_doubling_stops_at_our_own_ceiling():
    llm, _ = gen([trunc(""), trunc(""), GOOD], max_completion_tokens=20000)
    assert budgets(llm) == [20000, 32768, 32768]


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
def test_an_output_error_that_carries_text_is_repaired_by_showing_that_text():
    bad = '{"questions": ["a", "b"}'
    llm, out = gen([ModelOutputError("rejected", result=make_result(bad)), GOOD])
    assert out and llm.calls[1]["messages"][1] == {"role": "assistant", "content": bad}


def test_an_output_error_with_no_text_is_repaired_without_an_assistant_message():
    llm, out = gen([ModelOutputError("rejected"), GOOD])
    assert out and [m["role"] for m in llm.calls[1]["messages"]] == ["user", "user"]


# ---- structured mode: schema enforced by the API, or schema written into the prompt --------------------------------
def rf_of(llm, i=0):
    return llm.calls[i]["ov"].get("response_format")


def test_prompt_mode_sends_no_response_format_and_puts_the_schema_in_the_system_message():
    llm, out = gen([GOOD], make_settings(structured_mode="prompt"))
    assert out and rf_of(llm) is None
    sent = llm.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user"]
    assert "one JSON object" in sent[0]["content"] and '"questions"' in sent[0]["content"]


def test_prompt_mode_appends_to_an_existing_system_message_without_touching_the_callers_list():
    llm = ScriptedLLM([GOOD])
    msgs = [{"role": "system", "content": "You plan research."}, {"role": "user", "content": "Topic"}]
    generate_structured(llm, make_settings(structured_mode="prompt"), msgs, SubQuestions)
    sent = llm.calls[0]["messages"]
    assert sent[0]["content"].startswith("You plan research.") and '"questions"' in sent[0]["content"] and len(sent) == 2
    assert msgs[0] == {"role": "system", "content": "You plan research."}


def test_auto_mode_uses_prompt_mode_for_a_client_whose_model_has_no_schema_support():
    llm = ScriptedLLM([GOOD])
    llm.profile = SimpleNamespace(response_format=False)
    generate_structured(llm, make_settings(), MSGS, SubQuestions)
    assert rf_of(llm) is None and llm.calls[0]["messages"][0]["role"] == "system"


def test_a_schema_the_api_refuses_falls_back_to_prompt_mode_once_and_is_logged(logs):
    llm, out = gen([BadRequestError("response_format not allowed", status=422), GOOD])
    assert out and rf_of(llm, 0) is not None and rf_of(llm, 1) is None
    assert llm.calls[1]["messages"][0]["role"] == "system"
    assert logs.events("schema_mode_rejected")[0]["status"] == 422
    assert [e["next"] for e in logs.events("structured_failed")] == []      # a fallback is not a failed attempt


def test_the_fallback_does_not_use_up_the_repair_budget():
    # the default budget is 2 repairs = 3 attempts. If the fallback were counted as one, the second "bad" would be the last attempt.
    llm, out = gen([BadRequestError("nope", status=400), "bad", "bad", GOOD])
    assert out and len(llm.calls) == 4


def test_other_bad_requests_are_not_mistaken_for_a_schema_refusal():
    llm = ScriptedLLM([BadRequestError("too large", status=413), GOOD])
    with pytest.raises(BadRequestError):
        generate_structured(llm, make_settings(), MSGS, SubQuestions)
    assert len(llm.calls) == 1


def test_a_refusal_in_prompt_mode_is_not_swallowed():
    llm = ScriptedLLM([BadRequestError("bad", status=422)])
    with pytest.raises(BadRequestError):
        generate_structured(llm, make_settings(structured_mode="prompt"), MSGS, SubQuestions)


# ---- the optional semantic check -------------------------------------------------------------------------------
def test_check_problems_are_repaired_like_schema_violations():
    seen = []

    def check(obj):
        seen.append(obj)
        return [] if len(seen) > 1 else ["questions: the first question must mention coral"]
    llm = ScriptedLLM([GOOD, GOOD])
    out = generate_structured(llm, make_settings(), MSGS, SubQuestions, check=check)
    assert out and len(llm.calls) == 2
    last = llm.calls[1]["messages"][-1]["content"]
    assert "must mention coral" in last and llm.calls[1]["messages"][1] == {"role": "assistant", "content": GOOD}
    assert "check" not in llm.calls[0]["ov"]            # the callback is ours; it is never sent to the API


def test_a_check_that_never_passes_raises_with_the_last_valid_object_for_salvage(logs):
    llm = ScriptedLLM([GOOD] * 3)
    with pytest.raises(StructuredOutputError) as e:
        generate_structured(llm, make_settings(), MSGS, SubQuestions, check=lambda o: ["nope"])
    assert e.value.last_obj.questions == GOOD_SQ["questions"]
    assert {h["kind"] for h in e.value.history} == {"grounding_violation"}


def test_last_obj_is_none_when_no_reply_was_ever_schema_valid():
    _, err = fails(["nope"] * 3)
    assert err.last_obj is None


# ---- Phase 0: the invisible-character runaway --------------------------------------------------------------------
def test_an_invisible_character_flood_is_a_runaway_not_a_reason_to_double_the_budget():
    flood = (FIXTURES / "invisible_flood.txt").read_text(encoding="utf-8")
    llm, out = gen([trunc(flood), GOOD])
    assert out and budgets(llm) == [1000, 1000]
    sent = llm.calls[1]["messages"]
    assert len(sent) == 2 and "\u200e" not in json.dumps(sent, ensure_ascii=True).lower() and "SHORT" in sent[-1]["content"]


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
    llm, _ = gen([trunc(""), trunc(""), GOOD], max_completion_tokens=40000)
    assert budgets(llm) == [40000, 40000, 40000]


def test_blank_reply_is_repaired_without_a_blank_assistant_message():
    from research_assistant.errors import EmptyOutputError
    from helpers import make_result
    llm, out = gen([EmptyOutputError("no text", result=make_result("  ")), GOOD])
    sent = llm.calls[1]["messages"]
    assert out and [m["role"] for m in sent] == ["user", "user"] and "no text" in sent[1]["content"]
