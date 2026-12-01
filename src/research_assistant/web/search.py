"""Web search through Tavily.

Search results are LEADS, not evidence: a result's snippet has no context and cannot be traced to a slice of a page, so later
phases fetch and extract the page itself. What we keep from a result is its URL, its title, Tavily's own copy of the page text
(`raw_content`, the fallback when a site blocks our fetch), and a score that is Tavily's, not ours.

Failure policy (shared with the LLM client): only transient problems are retried, a Retry-After wins over our own backoff, a
missing key or an exhausted plan is never retried, and nothing here ever puts the key in a message or a log line.
"""
import time
from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable
from urllib.parse import urlsplit

import httpx

from research_assistant import errors as E
from research_assistant.config import Settings
from research_assistant.http_util import clip, code_from, message_from
from research_assistant.logging_setup import get_logger, scrub_secrets
from research_assistant.retry import parse_retry_after, retry_call
from research_assistant.web.urls import canonical_url, registrable_domain

log = get_logger("search")
TAVILY_URL = "https://api.tavily.com/search"
MAX_QUERY_CHARS = 400
MAX_RESULTS = 20


@dataclass(frozen=True)
class SearchHit:
    url: str                    # exactly as the provider gave it
    canonical_url: str
    domain: str                 # registrable domain: worldhistory.org, not etc.worldhistory.org
    title: str
    snippet: str                # the provider's summary of the page; a lead, never evidence
    score: float | None         # the provider's relevance score; NOT ours and not comparable with later scores
    raw_content: str | None     # the provider's markdown copy of the page, or None
    published: str | None       # the provider's date when it gives one
    provider_id: str | None


@dataclass(frozen=True)
class SearchResponse:
    query: str
    hits: tuple[SearchHit, ...]
    dropped: int                # malformed items we refused to turn into hits
    credits: int | None         # what the provider says this search cost; None when it did not say
    request_id: str | None
    latency_s: float
    attempts: int


@runtime_checkable
class SearchProvider(Protocol):
    def search(self, query: str, *, max_results: int | None = None, deadline: float | None = None) -> SearchResponse: ...


def map_search_response(status: int, headers, body: str, secrets: list[str] | None = None) -> E.SearchError:
    msg = scrub_secrets(clip(message_from(body) or f"HTTP {status}"), secrets or [])
    kw = dict(status=status, code=code_from(body), request_id=headers.get("x-request-id"))
    if status == 429:
        return E.SearchRateLimitedError(msg, retry_after=parse_retry_after(headers.get("retry-after")), **kw)
    if status in (401, 403):
        return E.SearchAuthError(msg, **kw)
    if status in (432, 433):  # Tavily's own codes: plan limit / pay-as-you-go limit exceeded
        return E.SearchQuotaError(msg, **kw)
    if status in (408, 409) or status >= 500:
        return E.SearchTransientError(msg, **kw)
    return E.SearchRequestError(msg, **kw)  # 400, 422 and any unknown 4xx: our request is wrong, do not repeat it


def map_search_transport(exc: Exception) -> E.SearchError:
    if isinstance(exc, httpx.TimeoutException):
        return E.SearchTransientError(f"timeout talking to the search provider: {exc}", code="timeout")
    if isinstance(exc, httpx.TransportError):
        return E.SearchTransientError(f"connection error talking to the search provider: {exc}", code="connection")
    return E.SearchTransientError(f"search request failed: {type(exc).__name__}: {exc}", code="http_client")


def _text(v) -> str | None:
    return v if isinstance(v, str) and v.strip() else None


def _parse_item(item) -> SearchHit | None:
    """None for anything we cannot safely use: not an object, no usable http(s) URL, credentials in the URL."""
    if not isinstance(item, dict) or not isinstance(item.get("url"), str):
        return None
    try:
        canon = canonical_url(item["url"])
    except ValueError:
        return None
    score = item.get("score")
    return SearchHit(
        url=item["url"].strip(), canonical_url=canon, domain=registrable_domain(urlsplit(canon).hostname or ""),
        title=item["title"] if isinstance(item.get("title"), str) else "",
        snippet=item["content"] if isinstance(item.get("content"), str) else "",
        score=float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None,
        raw_content=_text(item.get("raw_content")), published=_text(item.get("published_date")),
        provider_id=_text(item.get("id")))


class TavilySearch:
    def __init__(self, settings: Settings, *, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.s, self._sleep, self._clock = settings, sleep, clock
        key = settings.tavily_api_key
        self._key = key.get_secret_value() if key else None
        self.http = httpx.Client(trust_env=False, follow_redirects=False, timeout=settings.timeout_s, transport=transport)

    def search(self, query: str, *, max_results: int | None = None, deadline: float | None = None) -> SearchResponse:
        """`deadline` is an absolute time on this client's clock (time.monotonic by default): no retry wait crosses it and
        each attempt's timeout is cut to fit."""
        if not self._key:
            raise E.SearchAuthError("TAVILY_API_KEY is missing or blank. Add it to .env (https://app.tavily.com) to use web search.",
                                    code="missing_key")
        if not isinstance(query, str) or not query.strip() or len(query.strip()) > MAX_QUERY_CHARS:
            raise E.SearchRequestError(f"a search query must be 1 to {MAX_QUERY_CHARS} characters", code="bad_query")
        q = query.strip()
        n = self.s.search_results if max_results is None else max_results
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_RESULTS:
            raise E.SearchRequestError(f"max_results must be a whole number from 1 to {MAX_RESULTS}", code="bad_count")
        body = {"query": q, "search_depth": self.s.search_depth, "max_results": n, "include_raw_content": "markdown",
                "include_answer": False,   # Tavily's generated answer is unsourced model text: never ask for it
                "include_usage": True}     # without this the reply does not say what the search cost

        def attempt_once(attempt: int) -> SearchResponse:
            timeout = float(self.s.timeout_s)
            if deadline is not None:
                timeout = min(timeout, max(1.0, deadline - self._clock()))
            log.info("search_request", attempt=attempt, query=q, max_results=n, search_depth=self.s.search_depth)
            t0 = time.perf_counter()
            try:
                resp = self.http.post(TAVILY_URL, json=body, timeout=timeout, headers={"Authorization": f"Bearer {self._key}"})
            except httpx.HTTPError as exc:
                mapped = map_search_transport(exc)
                self._log_error(mapped, attempt)
                raise mapped from exc
            if resp.status_code != 200:
                mapped = map_search_response(resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, resp.text, [self._key])
                self._log_error(mapped, attempt)
                raise mapped
            try:
                data = resp.json()
            except ValueError:
                data = None
            if not isinstance(data, dict):
                mapped = E.SearchTransientError("the search provider answered 200 but not with a JSON object", code="bad_reply")
                self._log_error(mapped, attempt)
                raise mapped
            items = data.get("results") if isinstance(data.get("results"), list) else []
            hits = [h for h in (_parse_item(i) for i in items) if h is not None]
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            credits = usage.get("credits")
            out = SearchResponse(
                query=q, hits=tuple(hits), dropped=len(items) - len(hits),
                credits=credits if isinstance(credits, int) and not isinstance(credits, bool) else None,
                request_id=_text(data.get("request_id")), latency_s=round(time.perf_counter() - t0, 3), attempts=attempt)
            log.info("search_response", attempt=attempt, hits=len(out.hits), dropped=out.dropped, credits=out.credits,
                     latency_s=out.latency_s, domains=sorted({h.domain for h in out.hits}), search_request_id=out.request_id)
            return out
        return retry_call(attempt_once, self.s, deadline=deadline, sleep=self._sleep, clock=self._clock)

    def _log_error(self, mapped: E.SearchError, attempt: int) -> None:
        log.warning("search_error", attempt=attempt, error_type=type(mapped).__name__, retryable=mapped.retryable,
                    status=mapped.status, code=mapped.code, message=mapped.message,
                    retry_after=getattr(mapped, "retry_after", None))
