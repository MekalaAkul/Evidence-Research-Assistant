"""Step 3: one call to the model API, with logging and error mapping. NO retries here (step 4).

`NvidiaClient.chat()` = exactly ONE HTTP request. It either returns an LLMResult or raises one of our errors.
Keeping "one attempt" separate from "retry policy" means each can be tested alone.

We talk to NVIDIA's OpenAI-compatible endpoint with plain httpx (no SDK), so there is nothing hidden between us and the
wire: no automatic retries, no environment proxies, no redirects. Everything below was checked against the real API in
Phase 0 (docs/NVIDIA_NOTES.md); where the documentation was wrong, the code follows what was observed.
"""
import json
import time
from dataclasses import dataclass, field

import httpx

from research_assistant import errors as E
from research_assistant.config import Settings
from research_assistant.http_util import clip, code_from, message_from
from research_assistant.logging_setup import get_logger, scrub_secrets
from research_assistant.retry import parse_retry_after, retry_call

log = get_logger("llm")


@dataclass(frozen=True)
class ModelProfile:
    """What we know a model accepts. The API schema forbids unknown fields, so a model we know nothing about gets the
    most conservative request: no reasoning_effort, and structured.py uses prompt mode instead of response_format."""
    response_format: bool
    efforts: frozenset[str]


PROFILES = {
    "nvidia/nemotron-3.5-super-vl-120b-a12b": ModelProfile(True, frozenset({"none", "low", "high"})),
    "nvidia/nemotron-3-ultra-550b-a55b": ModelProfile(True, frozenset({"none", "medium", "high"})),  # schema enforced: observed
}
CONSERVATIVE = ModelProfile(False, frozenset())


def profile_for(model: str) -> ModelProfile:
    return PROFILES.get(model, CONSERVATIVE)


@dataclass
class LLMResult:
    text: str
    reasoning: str | None
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    latency_s: float
    request_id: str | None
    ratelimit: dict = field(default_factory=dict)
    attempts: int = 1  # which transport attempt produced this result


def map_response(status: int, headers, body: str, secrets: list[str] | None = None) -> E.LLMError:
    """Translate a non-200 reply (or a 202) into our taxonomy. `headers` is any mapping with lower-case keys."""
    msg = scrub_secrets(clip(message_from(body) or f"HTTP {status}"), secrets or [])
    kw = dict(status=status, code=code_from(body), request_id=headers.get("x-request-id"))

    if status == 202:  # accepted but not finished: NVIDIA's long-running mode. We have no poll URL, so never treat as success
        return E.TransientError(f"result pending (HTTP 202): {msg}", **{**kw, "code": "pending"})
    if status == 429:
        return E.RateLimitedError(msg, retry_after=parse_retry_after(headers.get("retry-after")), **kw)
    if status in (401, 403):  # a bad key is a 403 here, not a 401
        return E.AuthError(msg, **kw)
    if status == 402:
        return E.PermanentError(msg, **{**kw, "code": "quota"})
    if status == 404:  # an unknown model answers a plain-text "404 page not found"
        return E.ModelNotFoundError(msg, **kw)
    if status in (400, 413, 422):
        return E.BadRequestError(msg, **kw)
    if status in (408, 409) or status >= 500:
        return E.TransientError(msg, **kw)
    return E.PermanentError(msg, **kw)  # unknown 4xx: do not hammer the API


def map_transport(exc: Exception) -> E.LLMError:
    """Translate an httpx failure into our taxonomy."""
    if isinstance(exc, httpx.TimeoutException):
        return E.TransientError(f"timeout talking to the API: {exc}", code="timeout")
    if isinstance(exc, httpx.TransportError):  # connect failures, resets, DNS, protocol errors
        return E.TransientError(f"connection error talking to the API: {exc}", code="connection")
    return E.PermanentError(f"unexpected {type(exc).__name__}: {exc}")  # a bug in OUR code: never retry


class NvidiaClient:
    def __init__(self, settings: Settings, *, model: str | None = None, transport: httpx.BaseTransport | None = None):
        self.s = settings
        self.model = model or settings.model
        self.profile = profile_for(self.model)
        self._key = settings.nvidia_api_key.get_secret_value()
        # trust_env=False: no proxy variables from the environment. follow_redirects=False: a redirect is a surprise,
        # not something to chase with our key attached. No retries exist in httpx unless asked for.
        self.http = httpx.Client(base_url=settings.nvidia_base_url, trust_env=False, follow_redirects=False,
                                 timeout=settings.timeout_s, transport=transport)

    def _params(self, overrides: dict) -> tuple[dict, float]:
        o = dict(overrides)
        timeout = float(o.pop("timeout", self.s.timeout_s))
        body = {"model": self.model, "temperature": self.s.temperature, "top_p": self.s.top_p,
                "max_tokens": self.s.max_completion_tokens, **o}
        if "max_completion_tokens" in body:  # our name for the budget; the wire name is max_tokens
            body["max_tokens"] = body.pop("max_completion_tokens")
        if self.s.seed is not None and "seed" not in body:
            body["seed"] = self.s.seed
        if "reasoning_effort" not in body and self.s.reasoning_effort in profile_for(body["model"]).efforts:
            body["reasoning_effort"] = self.s.reasoning_effort  # only for models whose profile lists it
        body["stream"] = False  # NVIDIA's default is TRUE; a streamed reply would not parse as one JSON document
        return body, timeout

    def chat(self, messages: list[dict], *, attempt: int = 1, **overrides) -> LLMResult:
        body, timeout = self._params(overrides)
        body["messages"] = messages
        log.info("llm_request", attempt=attempt, **{k: v for k, v in body.items()})
        t0 = time.perf_counter()
        try:
            resp = self.http.post("/chat/completions", json=body, timeout=timeout,
                                  headers={"Authorization": f"Bearer {self._key}", "Accept": "application/json"})
        except Exception as exc:
            mapped = map_transport(exc)
            self._log_error(mapped, attempt, t0, transport_exception=type(exc).__name__)
            raise mapped from exc

        latency = round(time.perf_counter() - t0, 3)
        headers = {k.lower(): v for k, v in resp.headers.items()}
        if resp.status_code != 200:
            mapped = map_response(resp.status_code, headers, resp.text, [self._key])
            self._log_error(mapped, attempt, t0, retry_after=getattr(mapped, "retry_after", None))
            raise mapped

        try:
            data = resp.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            log.warning("llm_output_problem", problem="not_json", status=200)
            raise E.EmptyOutputError("200 OK but the body was not a JSON object", request_id=headers.get("x-request-id"))

        # A 200 can arrive with no choices, no message, null content or no usage. Never crash on those.
        choices = data.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
        result = LLMResult(
            text=message.get("content") or "",
            reasoning=message.get("reasoning_content") or message.get("reasoning"),
            finish_reason=choice.get("finish_reason") or "no_choices",
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
            reasoning_tokens=details.get("reasoning_tokens") or 0,
            latency_s=latency,
            request_id=headers.get("x-request-id"),
            ratelimit={k: v for k, v in headers.items() if k.startswith(("x-ratelimit", "ratelimit"))},
            attempts=attempt,
        )
        log.info("llm_response", attempt=attempt, latency_s=latency, finish_reason=result.finish_reason,
                 prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
                 reasoning_tokens=result.reasoning_tokens, nvidia_request_id=result.request_id,
                 answer=result.text)

        # A 200 OK is NOT success. Check the content before handing it on.
        if result.finish_reason == "length":
            log.warning("llm_output_problem", problem="truncated", completion_tokens=result.completion_tokens,
                        reasoning_tokens=result.reasoning_tokens, has_text=bool(result.text))
            raise E.TruncatedError(
                f"hit max_tokens={body['max_tokens']} "
                f"({result.reasoning_tokens} of {result.completion_tokens} tokens were reasoning)",
                result=result, request_id=result.request_id)
        if not result.text.strip():
            log.warning("llm_output_problem", problem="empty", finish_reason=result.finish_reason)
            raise E.EmptyOutputError("200 OK but the model returned no text",
                                     result=result, request_id=result.request_id)
        return result

    def _log_error(self, mapped: E.LLMError, attempt: int, t0: float, **extra) -> None:
        log.warning("llm_error", attempt=attempt, latency_s=round(time.perf_counter() - t0, 3),
                    error_type=type(mapped).__name__, retryable=mapped.retryable, status=mapped.status,
                    code=mapped.code, message=mapped.message, nvidia_request_id=mapped.request_id, **extra)

    def chat_retrying(self, messages: list[dict], *, deadline: float | None = None, **overrides) -> LLMResult:
        """chat() wrapped in the bounded retry policy. This is what the pipeline calls.
        `deadline` is a time.monotonic() value: no retry wait goes past it, and each attempt's timeout is cut to fit."""
        def attempt_once(attempt: int) -> LLMResult:
            ov = dict(overrides)
            if deadline is not None:
                ov["timeout"] = min(self.s.timeout_s, max(1.0, deadline - time.monotonic()))
            return self.chat(messages, attempt=attempt, **ov)
        return retry_call(attempt_once, self.s, deadline=deadline)
