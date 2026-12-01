import json

import pytest

from research_assistant import cli
from research_assistant.errors import AuthError, RankerUnavailableError, SearchAuthError, TransientError
from research_assistant.pipeline import InvalidQuestionError, PipelineError, RunResult, StageStats
from research_assistant.schemas import ResearchReport
from research_assistant.structured import StructuredOutputError
from helpers import GOOD_REPORT, make_settings


def fake_result():
    stats = {"plan": StageStats(1, 10, 20, 5, 0.5), "answer": StageStats(4, 40, 80, 20, 2.0),
             "synthesize": StageStats(1, 10, 20, 5, 1.0)}
    report = ResearchReport.model_validate({**GOOD_REPORT, "question": "Why?"})
    return RunResult("abc12345", report, [], [], stats, 3.5)


@pytest.fixture
def patched(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "configure_logging", lambda s: None)
    monkeypatch.setattr(cli, "run_research", lambda q, s: calls.append((q, s)) or fake_result())
    return calls


def test_json_mode_prints_only_the_report_on_stdout(patched, capsys):
    assert cli.main(["--json", "Why?"]) == 0
    out, err = capsys.readouterr()
    assert ResearchReport.model_validate_json(out).question == "Why?"   # pure JSON, nothing else
    assert "llm_calls=6" in err and "request_id=abc12345" in err and "plan" in err and "synthesize" in err


def test_human_readable_output_has_every_section(patched, capsys):
    assert cli.main(["Why?"]) == 0
    out = capsys.readouterr().out
    for section in ("QUESTION", "SUMMARY", "KEY FINDINGS", "CONFIDENCE: low", "OPEN QUESTIONS", "CAVEATS"):
        assert section in out
    assert "None" not in out


def test_flags_override_settings_and_question_is_forwarded(patched):
    cli.main(["--temperature", "0.9", "--seed", "7", "--max-tokens", "999", "--model", "m/x", "Why?"])
    q, s = patched[0]
    assert q == "Why?" and (s.temperature, s.seed, s.max_completion_tokens, s.model) == (0.9, 7, 999, "m/x")


def test_invalid_flag_value_exits_2_before_any_work(patched, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--temperature", "5", "Why?"])
    assert e.value.code == 2 and patched == [] and "TEMPERATURE" in capsys.readouterr().err


def test_missing_question_exits_2(patched):
    with pytest.raises(SystemExit) as e:
        cli.main([])
    assert e.value.code == 2


@pytest.mark.parametrize("exc,code", [
    (InvalidQuestionError("question must be 1-1000 characters (got 0)", "r1"), 2),
    (PipelineError("the word characters must not decide the exit code", "r1"), 4),
    (PipelineError("3 of 4 sub-questions failed; aborting", "r1"), 4),
    (StructuredOutputError("no valid report", history=[]), 4),
    (AuthError("Invalid API Key", status=401), 3),
    (TransientError("down"), 3),
    (SearchAuthError("Tavily rejected the key", status=401), 3),     # not an LLMError, still a service failure
    (RankerUnavailableError("reranker model not available"), 3),
])
def test_exit_codes(monkeypatch, capsys, exc, code):
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "configure_logging", lambda s: None)
    monkeypatch.setattr(cli, "run_research", lambda q, s: (_ for _ in ()).throw(exc))
    assert cli.main(["Why?"]) == code
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("error:")      # failures never pollute stdout, never a stack trace
    assert "Traceback" not in err


def test_error_message_names_the_exception_type(monkeypatch, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "configure_logging", lambda s: None)
    monkeypatch.setattr(cli, "run_research", lambda q, s: (_ for _ in ()).throw(AuthError("Invalid API Key", status=401)))
    cli.main(["Why?"])
    assert "AuthError" in capsys.readouterr().err


def test_summary_warns_when_token_totals_are_a_lower_bound(patched, monkeypatch, capsys):
    r = fake_result()
    r.stats["plan"].unmetered_calls = 2
    monkeypatch.setattr(cli, "run_research", lambda q, s: r)
    assert cli.main(["Why?"]) == 0
    assert "2 call(s) reported no usage" in capsys.readouterr().err
