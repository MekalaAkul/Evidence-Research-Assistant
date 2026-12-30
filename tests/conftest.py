import json
import os

import pytest

from research_assistant.config import get_settings
from research_assistant.logging_setup import configure_logging, new_request_id

from helpers import make_settings

ENV_VARS = ["GROQ_API_KEY", "NVIDIA_API_KEY", "NVIDIA_BASE_URL", "TAVILY_API_KEY", "SEARCH_DEPTH", "SEARCH_RESULTS", "FETCH_TIMEOUT_S", "REASONING_EFFORT", "STRUCTURED_MODE", "LLM_CONCURRENCY", "MODEL", "VERIFIER_MODEL", "TIMEOUT_S", "MAX_ATTEMPTS", "MAX_TOTAL_RETRY_S", "MAX_RUN_S", "BACKOFF_BASE_S", "MAX_REPAIRS",
            "TEMPERATURE", "TOP_P", "SEED", "MAX_COMPLETION_TOKENS", "LOG_LEVEL", "LOG_FULL_TEXT"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """No test may depend on the developer's real environment."""
    for v in ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings():
    return make_settings()


class LogReader:
    def __init__(self, path):
        self.path = path

    def lines(self):
        return [json.loads(x) for x in self.path.read_text().splitlines()] if self.path.exists() else []

    def events(self, name=None):
        return [e for e in self.lines() if name is None or e["event"] == name]


@pytest.fixture(autouse=True)
def logs(tmp_path, clean_env):
    """Every test logs to its own tmp file, never into the project's logs/ directory."""
    path = tmp_path / "app.jsonl"
    configure_logging(make_settings(), path=str(path))
    new_request_id()
    return LogReader(path)


@pytest.fixture
def live_settings():
    """Real settings from .env, or skip. Live tests cost tokens."""
    from research_assistant.config import Settings
    from pydantic import ValidationError
    try:
        return Settings()
    except ValidationError:
        pytest.skip("no usable NVIDIA_API_KEY in .env")
