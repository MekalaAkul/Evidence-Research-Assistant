"""Step 3: one call to Groq, with logging and error mapping. NO retries here (step 4).

`GroqClient.chat()` = exactly ONE attempt. It either returns an LLMResult or raises one of
our errors. Keeping "one attempt" separate from "retry policy" means each can be tested alone.
"""
import re
import time
from dataclasses import dataclass, field

import groq

from research_assistant import errors as E
from research_assistant.config import Settings
from research_assistant.logging_setup import get_logger
from research_assistant.retry import retry_call

log = get_logger("llm")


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


def parse_duration(s: str | None) -> float | None:
    """Groq sends durations like '1.83s', '2m52.8s', '250ms'. Return seconds."""
    if not s:
        return None
    try:
        return float(s)  # Retry-After is often plain seconds
    except ValueError:
        pass
    total, matched = 0.0, False
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", s):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
        matched = True
    return total if matched else None


def map_exception(exc: Exception) -> E.LLMError:
    """Translate any groq/httpx failure into our taxonomy. THE heart of step 3."""
    if isinstance(exc, groq.APIConnectionError):  # includes APITimeoutError
        kind = "timeout" if isinstance(exc, groq.APITimeoutError) else "connection"
        return E.TransientError(f"{kind} error talking to Groq: {exc}", code=kind)

    if isinstance(exc, groq.APIStatusError):
        status = exc.status_code
        body = exc.body if isinstance(exc.body, dict) else {}
        err = body.get("error", {}) if isinstance(body.get("error"), dict) else {}
        msg = err.get("message") or str(exc)
        code = err.get("code")
        rid = exc.response.headers.get("x-request-id")
        kw = dict(status=status, code=code, request_id=rid)

        if status == 429:
            hdrs = exc.response.headers
            return E.RateLimitedError(msg, retry_after=parse_duration(hdrs.get("retry-after")), **kw)
        if status in (401, 403):
            return E.AuthError(msg, **kw)
        if status == 404:
            return E.ModelNotFoundError(msg, **kw)
        if status == 400 and code == "json_validate_failed":
            out = E.ModelOutputError(msg, **kw)  # model produced invalid JSON; step 6 repairs
            out.failed_generation = err.get("failed_generation")  # what the model actually wrote
            return out
        if status in (400, 413, 422):
            return E.BadRequestError(msg, **kw)
        if status in (408, 409) or status >= 500:
            return E.TransientError(msg, **kw)
        return E.PermanentError(msg, **kw)  # unknown 4xx: don't hammer the API

    return E.PermanentError(f"unexpected {type(exc).__name__}: {exc}")  # a bug in OUR code: never retry


class GroqClient:
    def __init__(self, settings: Settings, sdk: groq.Groq | None = None):
        self.s = settings
        # max_retries=0: the SDK would otherwise retry 2x behind our back, hiding failures.
        self.sdk = sdk or groq.Groq(
            api_key=settings.groq_api_key.get_secret_value(),
            timeout=settings.timeout_s,
            max_retries=0,
        )

    def chat(self, messages: list[dict], *, attempt: int = 1, **overrides) -> LLMResult:
        params = {
            "model": self.s.model,
            "temperature": self.s.temperature,
            "top_p": self.s.top_p,
            "max_completion_tokens": self.s.max_completion_tokens,
            **overrides,
        }
        if self.s.seed is not None and "seed" not in params:
            params["seed"] = self.s.seed

        log.info("llm_request", attempt=attempt, messages=messages,
                 **{k: v for k, v in params.items() if k != "messages"})
        t0 = time.perf_counter()
        try:
            raw = self.sdk.chat.completions.with_raw_response.create(messages=messages, **params)
            resp = raw.parse()
        except Exception as exc:
            mapped = map_exception(exc)
            log.warning("llm_error", attempt=attempt, latency_s=round(time.perf_counter() - t0, 3),
                        error_type=type(mapped).__name__, retryable=mapped.retryable,
                        status=mapped.status, code=mapped.code, message=mapped.message,
                        retry_after=getattr(mapped, "retry_after", None),
                        groq_request_id=mapped.request_id, sdk_exception=type(exc).__name__)
            raise mapped from exc

        latency = round(time.perf_counter() - t0, 3)
        # A 200 can arrive with no choices or no usage. No choices -> blank text -> EmptyOutputError below.
        choice = resp.choices[0] if resp.choices else None
        message = getattr(choice, "message", None)
        details = getattr(resp.usage, "completion_tokens_details", None)
        result = LLMResult(
            text=getattr(message, "content", None) or "",
            reasoning=getattr(message, "reasoning", None),
            finish_reason=getattr(choice, "finish_reason", None) or "no_choices",
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
            reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0,
            latency_s=latency,
            request_id=raw.headers.get("x-request-id"),
            ratelimit={k: v for k, v in raw.headers.items() if k.startswith("x-ratelimit")},
            attempts=attempt,
        )
        log.info("llm_response", attempt=attempt, latency_s=latency, finish_reason=result.finish_reason,
                 prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
                 reasoning_tokens=result.reasoning_tokens, groq_request_id=result.request_id,
                 ratelimit_remaining_tokens=result.ratelimit.get("x-ratelimit-remaining-tokens"),
                 ratelimit_reset_tokens=result.ratelimit.get("x-ratelimit-reset-tokens"),
                 answer=result.text)

        # A 200 OK is NOT success. Check the content before handing it on.
        if result.finish_reason == "length":
            log.warning("llm_output_problem", problem="truncated", completion_tokens=result.completion_tokens,
                        reasoning_tokens=result.reasoning_tokens, has_text=bool(result.text))
            raise E.TruncatedError(
                f"hit max_completion_tokens={params['max_completion_tokens']} "
                f"({result.reasoning_tokens} of {result.completion_tokens} tokens were reasoning)",
                result=result, request_id=result.request_id)
        if not result.text.strip():
            log.warning("llm_output_problem", problem="empty", finish_reason=result.finish_reason)
            raise E.EmptyOutputError("200 OK but the model returned no text",
                                     result=result, request_id=result.request_id)
        return result

    def chat_retrying(self, messages: list[dict], *, deadline: float | None = None, **overrides) -> LLMResult:
        """chat() wrapped in the bounded retry policy. This is what the pipeline will call.
        `deadline` is a time.monotonic() value: no retry wait goes past it, and each attempt's timeout is cut to fit."""
        def attempt_once(attempt: int) -> LLMResult:
            ov = dict(overrides)
            if deadline is not None:
                ov["timeout"] = min(self.s.timeout_s, max(1.0, deadline - time.monotonic()))
            return self.chat(messages, attempt=attempt, **ov)
        return retry_call(attempt_once, self.s, deadline=deadline)
