import re

import pytest

from research_assistant.errors import AuthError, TransientError
from research_assistant.pipeline import PipelineError, run_research
from research_assistant.prompts import load_prompt
from research_assistant.structured import StructuredOutputError
from helpers import GOOD_REPORT, GOOD_SQ, ScriptedLLM, good_answer, make_settings, trunc

Q = "Why did the Bronze Age collapse?"
HAPPY = [GOOD_SQ] + [good_answer() for _ in range(4)] + [GOOD_REPORT]


def run(script, q=Q, settings=None):
    llm = ScriptedLLM(script)
    return llm, run_research(q, settings or make_settings(), llm=llm)


def test_happy_path_makes_the_minimum_six_calls():
    llm, r = run(HAPPY)
    assert len(llm.calls) == 6 and r.skipped == [] and len(r.answers) == 4
    assert {k: v.calls for k, v in r.stats.items()} == {"plan": 1, "answer": 4, "synthesize": 1}


def test_model_cannot_overwrite_the_question_or_sub_questions():
    _, r = run(HAPPY)
    assert r.report.question == Q                                    # model wrote "?"
    assert [a.sub_question for a in r.answers] == GOOD_SQ["questions"]   # model wrote "x"


def test_question_is_stripped():
    _, r = run(HAPPY, q="  " + Q + "  \n")
    assert r.report.question == Q


def test_prompts_and_untrusted_input_wrapping():
    llm, _ = run(HAPPY)
    plan = llm.calls[0]["messages"]
    assert plan[0] == {"role": "system", "content": load_prompt("plan_system")}
    assert plan[1]["content"] == f"<question>\n{Q}\n</question>"
    synth = llm.calls[-1]["messages"]
    assert synth[0]["content"] == load_prompt("synthesize_system")
    assert "<findings>" in synth[1]["content"] and GOOD_SQ["questions"][0] in synth[1]["content"]
    assert "Confidence: medium" in synth[1]["content"]


def test_token_accounting_adds_up():
    _, r = run(HAPPY)
    t = r.totals()
    assert (t.calls, t.prompt_tokens, t.completion_tokens, t.reasoning_tokens) == (6, 60, 120, 30)


def test_failed_attempts_still_count_their_tokens():
    _, r = run([trunc("", reasoning=500), GOOD_SQ] + HAPPY[1:])
    assert r.stats["plan"].calls == 2 and r.stats["plan"].completion_tokens == 1000 + 20


def test_one_request_id_ties_the_whole_run_together(logs):
    _, r = run(HAPPY)
    assert re.fullmatch(r"[0-9a-f]{8}", r.request_id)
    mine = [e for e in logs.lines() if e.get("request_id") == r.request_id]
    names = [e["event"] for e in mine]
    assert names[0] == "pipeline_start" and names[-1] == "pipeline_end" and names.count("stage_end") == 3
    end = mine[-1]
    assert (end["calls"], end["skipped"]) == (6, 0)


def test_a_sub_question_that_never_validates_is_skipped_and_disclosed(logs):
    script = [GOOD_SQ, good_answer(), "garbage", "garbage", "garbage", good_answer(), good_answer(), GOOD_REPORT]
    llm, r = run(script)
    assert r.skipped == [GOOD_SQ["questions"][1]] and len(r.answers) == 3
    assert r.report.caveats[-1] == f"Not answered because of errors: {GOOD_SQ['questions'][1]}"
    assert r.report.caveats[0] == GOOD_REPORT["caveats"][0]
    assert logs.events("sub_question_skipped")[0]["sub_question"] == GOOD_SQ["questions"][1]
    assert "3 of 4" not in " ".join(c for c in r.report.caveats)


def test_transient_failure_after_retries_also_skips_that_sub_question():
    script = [GOOD_SQ, good_answer(), TransientError("down"), good_answer(), good_answer(), GOOD_REPORT]
    _, r = run(script)
    assert len(r.skipped) == 1 and len(r.answers) == 3


def test_more_than_half_failing_aborts_instead_of_publishing_a_thin_report():
    llm = ScriptedLLM([GOOD_SQ, good_answer()] + ["garbage"] * 12)
    with pytest.raises(PipelineError, match="3 of 4") as e:
        run_research(Q, make_settings(), llm=llm)
    assert e.value.request_id


def test_exactly_half_failing_is_tolerated():
    script = [GOOD_SQ, good_answer(), good_answer()] + ["garbage"] * 6 + [GOOD_REPORT]
    _, r = run(script)
    assert len(r.skipped) == 2 and len(r.answers) == 2


def test_permanent_error_aborts_immediately_and_is_not_swallowed():
    llm = ScriptedLLM([GOOD_SQ, AuthError("bad key", status=401), good_answer()])
    with pytest.raises(AuthError):
        run_research(Q, make_settings(), llm=llm)
    assert len(llm.calls) == 2


def test_planning_failure_propagates_and_is_logged(logs):
    llm = ScriptedLLM(["nope"] * 3)
    with pytest.raises(StructuredOutputError):
        run_research(Q, make_settings(), llm=llm)
    ev = logs.events("pipeline_failed")[0]
    assert ev["stage"] == "plan" and ev["error_type"] == "StructuredOutputError"


@pytest.mark.parametrize("q", ["", "   \n", "a" * 1001])
def test_bad_questions_are_rejected_before_any_llm_call(q):
    llm = ScriptedLLM([])
    with pytest.raises(PipelineError, match="characters") as e:
        run_research(q, make_settings(), llm=llm)
    assert llm.calls == [] and e.value.request_id


def test_a_1000_character_question_is_accepted():
    _, r = run(HAPPY, q="a" * 1000)
    assert len(r.report.question) == 1000
