"""LIVE tests: real NVIDIA API, real tokens.   Run: uv run pytest -m live
Skipped automatically when .env has no key. They check what only the real service can tell us."""
import pytest
from pydantic import SecretStr

from research_assistant import cli
from research_assistant.errors import AuthError, ModelNotFoundError, TruncatedError
from research_assistant.llm_client import NvidiaClient
from research_assistant.logging_setup import configure_logging
from research_assistant.schemas import ResearchReport
from conftest import LogReader

pytestmark = pytest.mark.live
MSGS = [{"role": "user", "content": "Name a color in one word."}]


def test_bad_key_fails_fast_with_a_single_attempt(live_settings, logs):
    s = live_settings.model_copy(update={"nvidia_api_key": SecretStr("nvapi-" + "x" * 48)})
    with pytest.raises(AuthError) as e:
        NvidiaClient(s).chat_retrying(MSGS)
    assert e.value.status in (401, 403) and e.value.attempts == 1 and not e.value.retryable
    assert len(logs.events("llm_request")) == 1


def test_nonexistent_model_is_a_permanent_error(live_settings):
    with pytest.raises(ModelNotFoundError) as e:
        NvidiaClient(live_settings).chat_retrying(MSGS, model="no-such/model-xyz")
    assert e.value.status == 404 and not e.value.retryable and e.value.attempts == 1


def test_a_tiny_token_budget_is_reported_as_truncation_not_success(live_settings):
    with pytest.raises(TruncatedError) as e:
        NvidiaClient(live_settings).chat(MSGS, max_completion_tokens=5)
    assert e.value.result.finish_reason == "length" and e.value.result.completion_tokens <= 5


def test_end_to_end_cli_produces_a_valid_report(live_settings, monkeypatch, capsys, tmp_path):
    log_path = tmp_path / "live.jsonl"
    monkeypatch.setattr(cli, "get_settings", lambda: live_settings)
    monkeypatch.setattr(cli, "configure_logging", lambda s: configure_logging(s, path=str(log_path)))
    q = "Why did the Bronze Age collapse?"

    assert cli.main(["--json", q]) == 0
    out, err = capsys.readouterr()

    report = ResearchReport.model_validate_json(out)           # stdout is pure JSON that satisfies the schema
    assert report.question == q
    assert 1 <= len(report.key_findings) <= 8 and report.confidence in {"low", "medium", "high"}
    assert report.caveats and report.open_questions and len(report.summary) >= 40
    assert "llm_calls=" in err                                 # run summary went to stderr

    end = [e for e in LogReader(log_path).lines() if e["event"] == "pipeline_end"][0]
    assert end["calls"] >= 5 and end["skipped"] <= 2 and end["completion_tokens"] > 0
