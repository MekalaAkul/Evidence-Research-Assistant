import math

import httpx
import pytest

from research_assistant import errors as E
from research_assistant.web.rerank import CachingReranker, NemotronReranker, Reranker, map_rerank_response
from helpers import KEY, FakeServer, FakeTime, http_error, make_settings

URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"


def reranker(script, **kw):
    server, ft = FakeServer(script), FakeTime()
    return NemotronReranker(make_settings(), transport=server.transport, sleep=ft.sleep, clock=ft.clock, **kw), server, ft


def reply(*logits_by_index, order=None):
    rows = [{"index": i, "logit": v} for i, v in enumerate(logits_by_index)]
    rows = [rows[i] for i in order] if order else sorted(rows, key=lambda r: -r["logit"])
    return httpx.Response(200, json={"rankings": rows, "usage": {"prompt_tokens": 9, "total_tokens": 9}})


def test_request_shape():
    r, server, _ = reranker([reply(1.0, 2.0)])
    r.score("what happened?", ["first text", "second text"])
    req = server.requests[0]
    assert req.method == "POST" and str(req.url) == URL
    assert req.headers["authorization"] == f"Bearer {KEY}"
    assert server.bodies[0] == {"model": "nvidia/nemotron-3.5-rerank-8b", "query": {"text": "what happened?"},
                                "passages": [{"text": "first text"}, {"text": "second text"}], "truncate": "NONE"}


def test_logits_come_back_in_input_order_not_in_rank_order():
    r, _, _ = reranker([reply(-3.0, -1.0, -2.0)])          # the reply is sorted best first: indexes 1, 2, 0
    assert r.score("q", ["a", "b", "c"]) == [-3.0, -1.0, -2.0]


def test_it_satisfies_the_protocol_and_has_a_name():
    r, _, _ = reranker([])
    assert isinstance(r, Reranker) and r.name == "nvidia/nemotron-3.5-rerank-8b"


def test_no_passages_means_no_request():
    r, server, _ = reranker([])
    assert r.score("q", []) == [] and server.requests == []


def test_more_than_512_passages_is_refused_before_any_request():
    r, server, _ = reranker([])
    with pytest.raises(E.RankerUnavailableError) as ei:
        r.score("q", ["x"] * 513)
    assert ei.value.code == "bad_request" and server.requests == []


@pytest.mark.parametrize("rankings", [
    [{"index": 0, "logit": 1.0}],                                          # one missing
    [{"index": 0, "logit": 1.0}, {"index": 0, "logit": 2.0}],              # one twice
    [{"index": 0, "logit": 1.0}, {"index": 1, "logit": 2.0}, {"index": 1, "logit": 3.0}],   # every passage covered, one twice
    [{"index": 0, "logit": 1.0}, {"index": 2, "logit": 2.0}],              # out of range
    [{"index": 0, "logit": 1.0}, {"index": -1, "logit": 2.0}],
    [{"index": 0, "logit": 1.0}, {"index": 1, "logit": "high"}],           # not a number
    [{"index": 0, "logit": 1.0}, {"index": 1, "logit": True}],             # a bool is not a logit
    [{"index": 0, "logit": 1.0}, {"index": "1", "logit": 1.0}],
    [{"index": 0, "logit": 1.0}, {"index": 1}],
    [{"index": 0, "logit": 1.0}, 7],
])
def test_a_reply_that_is_not_one_logit_per_passage_is_an_error(rankings):
    r, _, _ = reranker([httpx.Response(200, json={"rankings": rankings})] * 4)
    with pytest.raises(E.RankerUnavailableError) as ei:
        r.score("q", ["a", "b"])
    assert ei.value.code == "bad_reply"


@pytest.mark.parametrize("literal", [b"NaN", b"Infinity", b"-Infinity"])
def test_non_finite_logits_are_an_error(literal):
    content = b'{"rankings":[{"index":0,"logit":1.0},{"index":1,"logit":' + literal + b"}]}"
    r, _, _ = reranker([httpx.Response(200, content=content)] * 4)
    with pytest.raises(E.RankerUnavailableError) as ei:
        r.score("q", ["a", "b"])
    assert ei.value.code == "bad_reply"


@pytest.mark.parametrize("body", [b"not json", b"[1,2]", b'{"rankings":"x"}', b"{}"])
def test_a_200_that_is_not_a_rankings_object_is_an_error(body):
    r, _, _ = reranker([httpx.Response(200, content=body)] * 4)
    with pytest.raises(E.RankerUnavailableError):
        r.score("q", ["a"])


@pytest.mark.parametrize("status,cls,code,retryable", [
    (401, E.RankerUnavailableError, "auth", False),
    (403, E.RankerUnavailableError, "auth", False),
    (402, E.RankerUnavailableError, "quota", False),
    (404, E.RankerUnavailableError, "model_not_found", False),
    (400, E.RankerUnavailableError, "bad_request", False),
    (413, E.RankerUnavailableError, "bad_request", False),
    (422, E.RankerUnavailableError, "bad_request", False),
    (429, E.RankerRateLimitedError, "rate_limited", True),
    (408, E.RankerTransientError, "transient", True),
    (409, E.RankerTransientError, "transient", True),
    (500, E.RankerTransientError, "transient", True),
    (503, E.RankerTransientError, "transient", True),
    (418, E.RankerUnavailableError, "unexpected_status", False),
])
def test_status_to_error_map(status, cls, code, retryable):
    e = map_rerank_response(status, {"retry-after": "3"}, '{"detail":"nope"}')
    assert type(e) is cls and e.code == code and e.retryable is retryable and e.status == status
    assert isinstance(e, E.RankerUnavailableError) and not isinstance(e, (E.LLMError, E.SearchError))
    if status == 429:
        assert e.retry_after == 3.0


def test_a_plain_text_error_body_is_fine():
    assert "page not found" in map_rerank_response(404, {}, "404 page not found").message


def test_permanent_errors_are_not_retried():
    r, server, ft = reranker([http_error(403, json_body={"detail": "Authorization failed"})])
    with pytest.raises(E.RankerUnavailableError) as ei:
        r.score("q", ["a"])
    assert len(server.requests) == 1 and ft.slept == [] and ei.value.attempts == 1


def test_transient_errors_are_retried_then_succeed():
    r, server, ft = reranker([http_error(503, json_body={"detail": "busy"}), httpx.ConnectError("refused"), reply(0.5)])
    assert r.score("q", ["a"]) == [0.5]
    assert len(server.requests) == 3 and len(ft.slept) == 2


def test_after_retries_the_error_is_still_a_ranker_unavailable_error_never_a_silent_fallback():
    r, server, _ = reranker([http_error(503, json_body={})] * 10)
    with pytest.raises(E.RankerUnavailableError) as ei:
        r.score("q", ["a"])
    assert isinstance(ei.value, E.RankerTransientError) and len(server.requests) == 4     # MAX_ATTEMPTS default
    assert ei.value.retryable                                                              # retryable by nature, exhausted by budget


def test_retry_after_wins_over_our_backoff():
    r, _, ft = reranker([http_error(429, json_body={}, headers={"retry-after": "7"}), reply(1.0)])
    r.score("q", ["a"])
    assert ft.slept == [7.0]


def test_a_timeout_is_transient():
    r, _, _ = reranker([httpx.ReadTimeout("slow")] * 4)
    with pytest.raises(E.RankerTransientError) as ei:
        r.score("q", ["a"])
    assert ei.value.code == "timeout"


def test_the_key_never_appears_in_errors_or_logs(logs):
    secret = "nvapi-" + "K" * 10 + "MIDDLESECRET" + "Z" * 10
    s = make_settings(nvidia_api_key=secret)
    server = FakeServer([http_error(403, json_body={"detail": f"bad key {secret}"})])
    r = NemotronReranker(s, transport=server.transport)
    with pytest.raises(E.RankerUnavailableError) as ei:
        r.score("q", ["a"])
    assert "MIDDLESECRET" not in str(ei.value) and "MIDDLESECRET" not in logs.path.read_text()


def test_a_redirect_is_an_error_and_is_never_followed():
    r, server, _ = reranker([httpx.Response(302, headers={"location": "https://evil.example/"})] * 4)
    with pytest.raises(E.RankerUnavailableError):
        r.score("q", ["a"])
    assert all(str(q.url) == URL for q in server.requests)


# ---- the cache -----------------------------------------------------------------------------------
class Counting:
    name = "counting"

    def __init__(self):
        self.calls = []

    def score(self, query, texts, *, deadline=None):
        self.calls.append((query, list(texts)))
        return [float(len(t)) for t in texts]


def test_cache_only_sends_what_it_has_not_seen_and_keeps_input_order():
    inner = Counting()
    c = CachingReranker(inner)
    assert c.score("q", ["aa", "b"]) == [2.0, 1.0]
    assert c.score("q", ["b", "cccc", "aa"]) == [1.0, 4.0, 2.0]
    assert inner.calls == [("q", ["aa", "b"]), ("q", ["cccc"])]
    assert c.score("q", ["aa"]) == [2.0] and len(inner.calls) == 2           # fully cached: no call at all


def test_cache_is_per_query_and_per_reranker_name():
    inner = Counting()
    c = CachingReranker(inner)
    c.score("q1", ["aa"]); c.score("q2", ["aa"])
    assert len(inner.calls) == 2
    other = Counting(); other.name = "other"
    c2 = CachingReranker(other, store=c.store)         # sharing a store must not mix two rerankers' logits
    c2.score("q1", ["aa"])
    assert len(other.calls) == 1


def test_cache_does_not_store_failures():
    class Flaky(Counting):
        def score(self, query, texts, *, deadline=None):
            if not self.calls:
                self.calls.append(1)
                raise E.RankerTransientError("x")
            return super().score(query, texts)
    c = CachingReranker(Flaky())
    with pytest.raises(E.RankerTransientError):
        c.score("q", ["a"])
    assert c.score("q", ["a"]) == [1.0]


def test_cache_exposes_the_inner_name():
    assert CachingReranker(Counting()).name == "counting"
