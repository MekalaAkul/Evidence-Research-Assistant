"""Step 2: structured (JSON) logging.

Every log line is one JSON object, so it can be filtered with `jq` instead of grepped.
Lines go to STDERR (stdout is reserved for the program's real output, e.g. `research --json | jq`)
AND to logs/app.jsonl (append-only).

Three safety nets run on EVERY event before it is written:
  1. redact  - API keys never reach disk, even if some code logs one by mistake
  2. truncate - long prompt/response text is shortened unless LOG_FULL_TEXT=true
  3. context  - request_id (bound once per run) is stamped on every line
"""
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import structlog
from pydantic import SecretStr

from research_assistant.config import Settings

MAX_TEXT = 200
# Shapes of keys we have used: NVIDIA (nvapi-), Tavily (tvly-), and Groq (gsk_, kept so old logs and pasted text stay safe).
# Group 1 is the prefix, so a redacted value still shows what kind of key it was.
SECRET_SHAPES = re.compile(r"(gsk_|nvapi-|tvly-)[A-Za-z0-9_\-]{10,}")
SENSITIVE_FIELDS = {"api_key", "authorization", "groq_api_key", "nvidia_api_key", "tavily_api_key"}


def _walk(value: Any, fn) -> Any:
    """Apply fn to every string inside nested dicts/lists."""
    if isinstance(value, dict):
        return {k: _walk(v, fn) if k not in SENSITIVE_FIELDS else "***REDACTED***" for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_walk(v, fn) for v in value]
    if isinstance(value, SecretStr):
        return "***REDACTED***"
    if isinstance(value, str):
        return fn(value)
    return value


def scrub_secrets(text: str, secrets: list[str]) -> str:
    """For text that is not going through the logger (error messages shown to the user): exact secrets and key shapes -> ***."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return SECRET_SHAPES.sub(lambda m: m.group(1) + "***", text)


def make_redactor(exact_secrets: list[str]):
    def redact_str(s: str) -> str:
        for secret in exact_secrets:
            if secret:
                s = s.replace(secret, "***REDACTED***")
        return SECRET_SHAPES.sub(lambda m: m.group(1) + "***REDACTED***", s)

    def processor(_logger, _method, event_dict):
        return _walk(event_dict, redact_str)

    return processor


def make_truncator(full_text: bool):
    def trunc(s: str) -> str:
        if full_text or len(s) <= MAX_TEXT:
            return s
        return f"{s[:MAX_TEXT]}...[+{len(s) - MAX_TEXT} chars]"

    def processor(_logger, _method, event_dict):
        # Tracebacks put the error line LAST, so cutting them to MAX_TEXT would delete exactly the part that says
        # what went wrong. They are already redacted by the processor before this one, and are bounded in size.
        exc = event_dict.pop("exception", None)
        out = _walk(event_dict, trunc)
        if exc is not None:
            out["exception"] = exc
        return out

    return processor


class TeeLogger:
    """structlog hands us a finished JSON string; write it to stderr and the log file."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "a", buffering=1, encoding="utf-8")  # line-buffered

    def msg(self, message: str) -> None:
        print(message, file=sys.stderr, flush=True)
        self._file.write(message + "\n")

    debug = info = warning = warn = error = critical = fatal = exception = log = msg


LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40}


def configure_logging(settings: Settings, path: str = "logs/app.jsonl") -> None:
    sink = TeeLogger(Path(path))  # opened once; the factory below runs on EVERY log call
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,            # adds request_id etc.
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,               # exceptions -> text field
            make_redactor([settings.nvidia_api_key.get_secret_value(),
                           settings.tavily_api_key.get_secret_value() if settings.tavily_api_key else ""]),  # AFTER everything that adds data
            make_truncator(settings.log_full_text),
            structlog.processors.JSONRenderer(sort_keys=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(LEVELS[settings.log_level]),
        logger_factory=lambda *_: sink,
        cache_logger_on_first_use=False,
    )


def new_request_id() -> str:
    """Call once at the start of a run; every later log line carries this id."""
    rid = uuid.uuid4().hex[:8]
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=rid)
    return rid


def get_logger(name: str = "app"):
    return structlog.get_logger(name)
