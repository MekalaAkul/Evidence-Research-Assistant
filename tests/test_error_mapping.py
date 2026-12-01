from datetime import datetime, timezone
from email.utils import format_datetime

import httpx
import pytest

from research_assistant import errors as E
from research_assistant.llm_client import map_response, map_transport
from research_assistant.retry import parse_retry_after
from helpers import KEY, conn_error

NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("raw,expected", [("7", 7.0), ("1.5", 1.5), ("0", 0.0), (" 12 ", 12.0),
                                          (None, None), ("", None), ("garbage", None), ("-5", None),
                                          ("nan", None), ("inf", None), ("-inf", None)])
def test_parse_retry_after_seconds_and_junk(raw, expected):
    assert parse_retry_after(raw, now=NOW) == expected


def test_parse_retry_after_accepts_an_http_date():
    later = format_datetime(datetime(2026, 12, 1, 12, 0, 30, tzinfo=timezone.utc), usegmt=True)
    earlier = format_datetime(datetime(2026, 12, 1, 11, 0, 0, tzinfo=timezone.utc), usegmt=True)
    assert parse_retry_after(later, now=NOW) == pytest.approx(30.0)
    assert parse_retry_after(earlier, now=NOW) == 0.0      # a date already past means "now", never a negative wait


def test_connection_error_is_transient():
    e = map_transport(conn_error())
    assert type(e) is E.TransientError and e.retryable and e.code == "connection"


@pytest.mark.parametrize("exc", [httpx.ReadTimeout("x"), httpx.ConnectTimeout("x"), httpx.PoolTimeout("x")])
def test_timeouts_are_transient_with_timeout_code(exc):
    e = map_transport(exc)
    assert type(e) is E.TransientError and e.retryable and e.code == "timeout"


def test_a_dropped_connection_is_transient():
    e = map_transport(httpx.RemoteProtocolError("peer closed connection"))
    assert type(e) is E.TransientError and e.code == "connection"


def test_non_http_exception_is_permanent():
    e = map_transport(KeyError("a bug in our own code"))
    assert isinstance(e, E.PermanentError) and not e.retryable and "KeyError" in e.message


def test_429_carries_retry_after_and_is_retryable():
    e = map_response(429, {"retry-after": "7"}, '{"detail": "slow down"}')
    assert isinstance(e, E.RateLimitedError) and e.retryable and e.retry_after == 7.0 and e.status == 429


def test_429_without_header_has_no_retry_after():
    e = map_response(429, {}, "")
    assert isinstance(e, E.RateLimitedError) and e.retry_after is None


def test_429_with_a_junk_retry_after_is_treated_as_absent():
    assert map_response(429, {"retry-after": "-30"}, "").retry_after is None


@pytest.mark.parametrize("status", [401, 403])
def test_auth_errors_are_permanent(status):
    e = map_response(status, {}, '{"status": 403, "title": "Forbidden", "detail": "Authorization failed"}')
    assert isinstance(e, E.AuthError) and not e.retryable and "Authorization failed" in e.message


def test_402_is_a_permanent_quota_error():
    e = map_response(402, {}, '{"detail": "payment required", "type": "x"}')
    assert type(e) is E.PermanentError and e.code == "quota" and not e.retryable


def test_404_with_a_plain_text_body_is_model_not_found():
    """Phase 0: an unknown model answers 404 with the body `404 page not found`, which is not JSON."""
    e = map_response(404, {}, "404 page not found\n")
    assert isinstance(e, E.ModelNotFoundError) and isinstance(e, E.PermanentError) and not e.retryable
    assert "404 page not found" in e.message


@pytest.mark.parametrize("status", [400, 413, 422])
def test_bad_request_is_permanent(status):
    e = map_response(status, {}, "{}")
    assert isinstance(e, E.BadRequestError) and not e.retryable


@pytest.mark.parametrize("status", [408, 409, 500, 502, 503, 504])
def test_server_side_and_timeouts_are_transient(status):
    e = map_response(status, {}, "upstream is down")
    assert type(e) is E.TransientError and e.retryable


def test_202_pending_is_transient_and_never_success():
    e = map_response(202, {"nvcf-reqid": "abc"}, '{"status": "pending"}')
    assert type(e) is E.TransientError and e.code == "pending" and e.retryable


def test_unknown_4xx_is_permanent_so_we_do_not_hammer_the_api():
    e = map_response(418, {}, "teapot")
    assert type(e) is E.PermanentError and not e.retryable


@pytest.mark.parametrize("body,expected", [
    ('{"detail": "bad thing"}', "bad thing"),
    ('{"error": {"message": "nested message", "code": "c1"}}', "nested message"),
    ('{"error": "plain error string"}', "plain error string"),
    ('{"detail": [{"loc": ["body", "temperature"], "msg": "must be at most 1"}]}', "must be at most 1"),
    ('{"title": "Forbidden"}', "Forbidden"),
    ("<html>502 Bad Gateway</html>", "502 Bad Gateway"),
    ("", "HTTP 500"),
])
def test_the_message_is_pulled_from_whatever_shape_the_body_has(body, expected):
    assert expected in map_response(500, {}, body).message


def test_a_huge_body_is_cut_down_in_the_message():
    assert len(map_response(500, {}, "x" * 50000).message) < 600


def test_the_provider_request_id_is_kept():
    assert map_response(500, {"x-request-id": "req_9"}, "").request_id == "req_9"


def test_the_error_code_comes_from_the_body_when_there_is_one():
    assert map_response(400, {}, '{"error": {"message": "m", "code": "bad_param"}}').code == "bad_param"


def test_a_key_echoed_in_an_error_body_is_scrubbed_from_the_message():
    e = map_response(401, {}, f'{{"detail": "invalid {KEY} and nvapi-{"Q" * 30}"}}', secrets=[KEY])
    assert KEY not in e.message and "QQQQQQQQ" not in e.message


def test_taxonomy_flags_and_hierarchy():
    assert E.TransientError("x").retryable and E.RateLimitedError("x").retryable
    for cls in (E.PermanentError, E.AuthError, E.ModelNotFoundError, E.BadRequestError,
                E.ModelOutputError, E.TruncatedError, E.EmptyOutputError):
        assert not cls("x").retryable
    assert issubclass(E.TruncatedError, E.ModelOutputError) and issubclass(E.RateLimitedError, E.TransientError)


def test_search_and_ranker_errors_share_a_base_but_are_not_llm_errors():
    """The pipeline skips a sub-question on LLMError. A search or ranker outage must never be skipped that way."""
    for cls in (E.LLMError, E.SearchError, E.RankerUnavailableError):
        assert issubclass(cls, E.ServiceError)
    for cls in (E.SearchError, E.SearchTransientError, E.SearchRateLimitedError, E.SearchAuthError,
                E.SearchQuotaError, E.SearchRequestError, E.RankerUnavailableError):
        assert not issubclass(cls, E.LLMError)
    assert E.SearchTransientError("x").retryable and E.SearchRateLimitedError("x", retry_after=3.0).retryable
    assert E.SearchRateLimitedError("x", retry_after=3.0).retry_after == 3.0
    for cls in (E.SearchAuthError, E.SearchQuotaError, E.SearchRequestError, E.RankerUnavailableError):
        assert not cls("x").retryable
    e = E.SearchAuthError("no", status=401, code="c", request_id="r")
    assert (e.message, e.status, e.code, e.request_id, e.attempts) == ("no", 401, "c", "r", 1)
