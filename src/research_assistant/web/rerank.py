"""The reranker: given a question and passages, one score (a logit) per passage, higher = more relevant.

`Reranker` is the protocol rank.py needs. `NemotronReranker` is the hosted one (nvidia/nemotron-3.5-rerank-8b). Facts from Phase 0
(docs/NVIDIA_NOTES.md): the reply is sorted best first, so we map `index` back to input order; the logits are compressed and
negative (about -4 to -1), so thresholds belong to a reranker and are fitted in Phase E; the documented 10,240-token pair limit
is not enforced.

Failure policy is the same as for the LLM and search clients: only transient problems are retried, a Retry-After wins over our
backoff, the key is never put in a message or a log line, and a failure after the retries is a RankerUnavailableError. There is
NO silent fallback to another ranking (invariant I8). A reply that does not hold exactly one finite logit per passage is an
error, not something to patch up.
"""
import hashlib
import math
import time
from typing import Callable, Protocol, runtime_checkable

import httpx

from research_assistant import errors as E
from research_assistant.config import Settings
from research_assistant.http_util import clip, code_from, message_from
from research_assistant.logging_setup import get_logger, scrub_secrets
from research_assistant.retry import parse_retry_after, retry_call

log = get_logger("rerank")
RERANK_URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
RERANK_MODEL = "nvidia/nemotron-3.5-rerank-8b"
MAX_PASSAGES = 512          # the documented limit per request


@runtime_checkable
class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str], *, deadline: float | None = None) -> list[float]:
        """One logit per text, IN INPUT ORDER. Raises RankerUnavailableError (never returns a partial or substitute answer)."""
        ...


def map_rerank_response(status: int, headers, body: str, secrets: list[str] | None = None) -> E.RankerUnavailableError:
    msg = scrub_secrets(clip(message_from(body) or f"HTTP {status}"), secrets or [])
    kw = dict(status=status, request_id=headers.get("x-request-id") or headers.get("nvcf-reqid"))
    if status == 429:
        return E.RankerRateLimitedError(msg, retry_after=parse_retry_after(headers.get("retry-after")), code="rate_limited", **kw)
    if status in (401, 403):
        return E.RankerUnavailableError(msg, code="auth", **kw)
    if status == 402:
        return E.RankerUnavailableError(msg, code="quota", **kw)
    if status == 404:
        return E.RankerUnavailableError(msg, code="model_not_found", **kw)
    if status in (400, 413, 422):
        return E.RankerUnavailableError(msg, code="bad_request", **kw)
    if status in (408, 409) or status >= 500:
        return E.RankerTransientError(msg, code="transient", **kw)
    return E.RankerUnavailableError(msg, code=code_from(body) or "unexpected_status", **kw)


def map_rerank_transport(exc: Exception) -> E.RankerUnavailableError:
    if isinstance(exc, httpx.TimeoutException):
        return E.RankerTransientError(f"timeout talking to the reranker: {exc}", code="timeout")
    return E.RankerTransientError(f"connection error talking to the reranker: {type(exc).__name__}: {exc}", code="connection")


def _bad_reply(why: str) -> E.RankerUnavailableError:
    return E.RankerUnavailableError(f"the reranker's reply cannot be used: {why}", code="bad_reply")


def _logits_in_input_order(data, n: int) -> list[float]:
    rows = data.get("rankings") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise _bad_reply("no 'rankings' list")
    out: list[float | None] = [None] * n
    for r in rows:
        if not isinstance(r, dict):
            raise _bad_reply("a ranking entry is not an object")
        i, v = r.get("index"), r.get("logit")
        if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n:
            raise _bad_reply(f"index {i!r} is not one of the {n} passages")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise _bad_reply(f"logit for passage {i} is not a finite number")
        if out[i] is not None:
            raise _bad_reply(f"passage {i} appears twice")
        out[i] = float(v)
    if any(v is None for v in out):
        raise _bad_reply(f"{sum(v is None for v in out)} of {n} passages have no logit")
    return out  # type: ignore[return-value]


class NemotronReranker:
    def __init__(self, settings: Settings, *, model: str = RERANK_MODEL, url: str = RERANK_URL,
                 transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.s, self.name, self.url, self._sleep, self._clock = settings, model, url, sleep, clock
        self._key = settings.nvidia_api_key.get_secret_value()
        self.http = httpx.Client(trust_env=False, follow_redirects=False, timeout=settings.timeout_s, transport=transport)

    def score(self, query: str, texts: list[str], *, deadline: float | None = None) -> list[float]:
        if not texts:
            return []
        if len(texts) > MAX_PASSAGES:
            raise E.RankerUnavailableError(f"at most {MAX_PASSAGES} passages per request (got {len(texts)})", code="bad_request")
        body = {"model": self.name, "query": {"text": query}, "passages": [{"text": t} for t in texts], "truncate": "NONE"}

        def attempt_once(attempt: int) -> list[float]:
            timeout = float(self.s.timeout_s)
            if deadline is not None:
                timeout = min(timeout, max(1.0, deadline - self._clock()))
            log.info("rerank_request", attempt=attempt, model=self.name, passages=len(texts), query=query)
            t0 = time.perf_counter()
            try:
                resp = self.http.post(self.url, json=body, timeout=timeout, headers={"Authorization": f"Bearer {self._key}"})
            except httpx.HTTPError as exc:
                mapped = map_rerank_transport(exc)
                self._log_error(mapped, attempt)
                raise mapped from exc
            if resp.status_code != 200:
                mapped = map_rerank_response(resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, resp.text, [self._key])
                self._log_error(mapped, attempt)
                raise mapped
            try:
                data = resp.json()
            except ValueError:
                data = None
            try:
                logits = _logits_in_input_order(data, len(texts))
            except E.RankerUnavailableError as e:
                self._log_error(e, attempt)
                raise
            log.info("rerank_response", attempt=attempt, passages=len(texts), latency_s=round(time.perf_counter() - t0, 3),
                     best_logit=max(logits), worst_logit=min(logits))
            return logits
        return retry_call(attempt_once, self.s, deadline=deadline, sleep=self._sleep, clock=self._clock)

    def _log_error(self, e: E.RankerUnavailableError, attempt: int) -> None:
        log.warning("rerank_error", attempt=attempt, error_type=type(e).__name__, retryable=e.retryable, status=e.status,
                    code=e.code, message=e.message, retry_after=getattr(e, "retry_after", None))


class CachingReranker:
    """Remembers scores per (reranker, query, text) so a passage selected for two sub-questions, or a re-run, is not paid for twice.
    Only successes are stored. Share `store` between instances only if their `name`s differ: it is part of the key."""

    def __init__(self, inner: Reranker, store: dict | None = None):
        self.inner, self.store = inner, {} if store is None else store

    @property
    def name(self) -> str:
        return self.inner.name

    def score(self, query: str, texts: list[str], *, deadline: float | None = None) -> list[float]:
        keys = [(self.inner.name, query, hashlib.sha256(t.encode("utf-8")).hexdigest()) for t in texts]
        missing: dict[tuple, str] = {k: t for k, t in zip(keys, texts) if k not in self.store}
        if missing:
            logits = self.inner.score(query, list(missing.values()), deadline=deadline)
            if len(logits) != len(missing):
                raise E.RankerUnavailableError("the reranker returned the wrong number of scores", code="bad_reply")
            self.store.update(zip(missing.keys(), logits))
        return [self.store[k] for k in keys]
