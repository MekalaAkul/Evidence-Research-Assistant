import json

import httpx
import pytest

from research_assistant import errors as E
from research_assistant.web.search import SearchHit, SearchProvider, SearchResponse, TavilySearch
from helpers import FakeServer, FakeTime, http_error, make_settings

TVLY = "tvly-" + "K" * 20 + "SECRETMIDDLE" + "Z" * 20


def tavily_settings(**kw):
    return make_settings(tavily_api_key=TVLY, **kw)


def item(url="https://en.wikipedia.org/wiki/X", **kw):
    return {"url": url, "title": "X", "content": "snippet text", "score": 0.85, "raw_content": "# X\n\nfull page text",
            "id": "r1", **kw}


def body(results=None, credits=1, **kw):
    out = {"query": "q", "answer": "an unsourced generated answer", "follow_up_questions": None, "images": [],
           "results": [item()] if results is None else results, "response_time": 1.2, "request_id": "tav_req_1", **kw}
    if credits is not None:
        out["usage"] = {"credits": credits}
    return out


def provider(script, settings=None, **kw):
    server = FakeServer(script)
    ft = FakeTime()
    return TavilySearch(settings or tavily_settings(), transport=server.transport, sleep=ft.sleep, clock=ft.clock, **kw), server, ft


def ok(json_body=None, **kw):
    return httpx.Response(200, json=body() if json_body is None else json_body, **kw)


# ---- the request ---------------------------------------------------------------------------------------------------
def test_request_shape_matches_what_the_plan_asks_for():
    p, server, _ = provider([ok()])
    p.search("why did the bronze age collapse?")
    req, sent = server.requests[0], server.bodies[0]
    assert req.method == "POST" and str(req.url) == "https://api.tavily.com/search"
    assert req.headers["authorization"] == f"Bearer {TVLY}"
    assert sent == {"query": "why did the bronze age collapse?", "search_depth": "basic", "max_results": 8,
                    "include_raw_content": "markdown", "include_answer": False, "include_usage": True}


def test_depth_and_result_count_come_from_settings_and_the_call_can_override_the_count():
    p, server, _ = provider([ok(), ok()], tavily_settings(search_depth="advanced", search_results=5))
    p.search("q one")
    p.search("q two", max_results=12)
    assert [(b["search_depth"], b["max_results"]) for b in server.bodies] == [("advanced", 5), ("advanced", 12)]


def test_the_generated_answer_is_never_requested_or_returned():
    p, server, _ = provider([ok()])
    resp = p.search("q")
    assert server.bodies[0]["include_answer"] is False
    assert "unsourced" not in repr(resp)


@pytest.mark.parametrize("query", ["", "   ", "x" * 401, None, 42])
def test_a_bad_query_is_refused_before_any_request(query):
    p, server, _ = provider([])
    with pytest.raises(E.SearchRequestError):
        p.search(query)
    assert server.requests == []


@pytest.mark.parametrize("n", [0, -1, 21, 2.5, "8"])
def test_a_bad_result_count_is_refused_before_any_request(n):
    p, server, _ = provider([])
    with pytest.raises(E.SearchRequestError):
        p.search("fine query", max_results=n)
    assert server.requests == []


def test_the_query_is_trimmed():
    p, server, _ = provider([ok()])
    p.search("  spaced out  ")
    assert server.bodies[0]["query"] == "spaced out"


# ---- the key ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw", [None, "", "  "])
def test_a_missing_key_is_a_clear_error_and_nothing_is_sent(raw):
    p, server, _ = provider([], make_settings(tavily_api_key=raw))
    with pytest.raises(E.SearchAuthError) as e:
        p.search("q")
    assert e.value.code == "missing_key" and "TAVILY_API_KEY" in e.value.message and not e.value.retryable
    assert server.requests == []


def test_the_key_is_never_in_the_body_the_logs_or_an_error(logs, capsys):
    p, server, _ = provider([http_error(401, json_body={"detail": f"bad key {TVLY} and tvly-{'Q' * 30}"})])
    with pytest.raises(E.SearchAuthError) as e:
        p.search("q")
    assert TVLY not in server.requests[0].content.decode()
    assert "SECRETMIDDLE" not in e.value.message and "QQQQQQQQ" not in e.value.message
    assert "SECRETMIDDLE" not in logs.path.read_text() and "SECRETMIDDLE" not in capsys.readouterr().err


# ---- the reply ----------------------------------------------------------------------------------------------------------
def test_hits_are_parsed_with_canonical_url_and_registrable_domain():
    p, _, _ = provider([ok(body([item("https://ETC.worldhistory.org/article/1/?utm_source=x&id=3#top", title="Bronze",
                                     content="snip", score=0.8, raw_content="# md", published_date="2023-02-08", id="abc")]))])
    resp = p.search("q")
    assert isinstance(resp, SearchResponse) and resp.dropped == 0 and len(resp.hits) == 1
    h = resp.hits[0]
    assert isinstance(h, SearchHit)
    assert h.url == "https://ETC.worldhistory.org/article/1/?utm_source=x&id=3#top"      # as the provider gave it
    assert h.canonical_url == "https://etc.worldhistory.org/article/1/?id=3" and h.domain == "worldhistory.org"
    assert (h.title, h.snippet, h.score, h.raw_content, h.published, h.provider_id) == ("Bronze", "snip", 0.8, "# md", "2023-02-08", "abc")


def test_credits_request_id_and_latency_are_reported():
    p, _, _ = provider([ok(body(credits=2))])
    resp = p.search("q")
    assert resp.credits == 2 and resp.request_id == "tav_req_1" and resp.query == "q" and resp.attempts == 1 and resp.latency_s >= 0


def test_a_reply_without_usage_has_unknown_credits_not_zero():
    p, _, _ = provider([ok(body(credits=None))])
    assert p.search("q").credits is None


def test_malformed_items_are_dropped_and_counted_and_never_crash():
    items = [item("https://good.example/a"), 5, None, "https://str.example", {"title": "no url"},
             {"url": 123}, {"url": "ftp://old.example/x"}, {"url": "https://user:pw@creds.example/x"},
             {"url": "https://tolerant.example/b", "title": None, "content": 7, "score": "abc", "raw_content": ["x"], "published_date": 3}]
    resp = provider([ok(body(items))])[0].search("q")
    assert [h.canonical_url for h in resp.hits] == ["https://good.example/a", "https://tolerant.example/b"] and resp.dropped == 7
    odd = resp.hits[1]
    assert (odd.title, odd.snippet, odd.score, odd.raw_content, odd.published) == ("", "", None, None, None)


@pytest.mark.parametrize("payload", [{}, {"results": None}, {"results": "none"}, {"results": []}])
def test_a_reply_with_no_usable_results_list_is_an_empty_response_not_an_error(payload):
    resp = provider([ok(payload)])[0].search("q")
    assert resp.hits == () and resp.dropped == 0


def test_a_200_that_is_not_json_is_a_retryable_provider_problem():
    p, _, _ = provider([httpx.Response(200, text="<html>maintenance</html>")] * 4)
    with pytest.raises(E.SearchTransientError) as e:
        p.search("q")
    assert e.value.retryable and e.value.attempts == 4


# ---- errors ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("status,cls,retryable", [
    (401, E.SearchAuthError, False), (403, E.SearchAuthError, False),
    (432, E.SearchQuotaError, False), (433, E.SearchQuotaError, False),
    (400, E.SearchRequestError, False), (422, E.SearchRequestError, False), (418, E.SearchRequestError, False),
    (408, E.SearchTransientError, True), (500, E.SearchTransientError, True), (502, E.SearchTransientError, True),
    (503, E.SearchTransientError, True), (504, E.SearchTransientError, True),
])
def test_status_codes_map_to_our_search_errors(status, cls, retryable):
    p, server, _ = provider([http_error(status, json_body={"detail": "nope"})] * 4)
    with pytest.raises(cls) as e:
        p.search("q")
    assert type(e.value) is cls and e.value.retryable is retryable and e.value.status == status
    assert len(server.requests) == (4 if retryable else 1)      # only transient errors are retried, up to max_attempts


def test_a_429_carries_retry_after_and_is_waited_for():
    p, server, ft = provider([http_error(429, json_body={"detail": "slow"}, headers={"retry-after": "3"}), ok()])
    resp = p.search("q")
    assert resp.attempts == 2 and ft.slept == [3.0] and len(server.requests) == 2


def test_a_429_without_a_usable_retry_after_falls_back_to_backoff():
    p, _, ft = provider([http_error(429, headers={"retry-after": "-9"}), ok()])
    p.search("q")
    assert len(ft.slept) == 1 and 0 <= ft.slept[0] <= 1.0


def test_transient_failures_are_retried_then_succeed():
    p, server, ft = provider([http_error(503, text="busy"), httpx.ConnectError("refused"), ok()])
    resp = p.search("q")
    assert resp.attempts == 3 and len(server.requests) == 3 and len(ft.slept) == 2


def test_a_transport_failure_is_a_chained_retryable_error():
    boom = httpx.ReadTimeout("slow")
    p, _, _ = provider([boom] * 4)
    with pytest.raises(E.SearchTransientError) as e:
        p.search("q")
    assert e.value.__cause__ is boom and e.value.code == "timeout" and e.value.retryable


def test_a_server_message_is_surfaced_in_the_error():
    p, _, _ = provider([http_error(432, json_body={"detail": {"error": "plan limit exceeded"}})])
    with pytest.raises(E.SearchQuotaError) as e:
        p.search("q")
    assert "plan limit exceeded" in e.value.message


# ---- deadline and logging ----------------------------------------------------------------------------------------------------
def test_the_run_deadline_shortens_the_request_timeout():
    p, server, ft = provider([ok(), ok()])
    ft.t = 100.0
    p.search("a", deadline=105.0)
    p.search("b", deadline=10_000.0)
    reads = [r.extensions["timeout"]["read"] for r in server.requests]
    assert 1.0 <= reads[0] <= 5.0 and reads[1] == p.s.timeout_s


def test_the_run_deadline_limits_the_retry_wait():
    p, _, ft = provider([http_error(429, headers={"retry-after": "50"}), ok()])
    with pytest.raises(E.SearchRateLimitedError):
        p.search("q", deadline=ft.t + 10)         # a 50 s wait would cross the deadline, so give up now
    assert ft.slept == []


def test_each_search_is_logged_without_page_text(logs):
    p, _, _ = provider([ok(body([item(raw_content="UNIQUEPAGETEXT" * 50)]))])
    p.search("a question")
    req, resp = logs.events("search_request")[0], logs.events("search_response")[0]
    assert req["query"] == "a question" and req["search_depth"] == "basic" and req["attempt"] == 1
    assert resp["hits"] == 1 and resp["dropped"] == 0 and resp["credits"] == 1 and resp["domains"] == ["wikipedia.org"]
    assert "UNIQUEPAGETEXT" not in logs.path.read_text()


def test_a_failed_search_is_logged(logs):
    p, _, _ = provider([http_error(432, json_body={"detail": "limit"})])
    with pytest.raises(E.SearchQuotaError):
        p.search("q")
    ev = logs.events("search_error")[0]
    assert (ev["error_type"], ev["status"], ev["retryable"]) == ("SearchQuotaError", 432, False)


def test_the_provider_satisfies_the_protocol_later_phases_depend_on():
    assert isinstance(provider([])[0], SearchProvider)


def test_the_http_client_is_locked_down():
    c = TavilySearch(tavily_settings())
    assert c.http.trust_env is False and c.http.follow_redirects is False
