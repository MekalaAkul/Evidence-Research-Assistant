import groq
import pytest

from research_assistant import errors as E
from research_assistant.llm_client import map_exception, parse_duration
from helpers import conn_error, status_error


@pytest.mark.parametrize("raw,expected", [
    ("1.83s", 1.83), ("2m52.8s", 172.8), ("250ms", 0.25), ("7", 7.0), ("1h", 3600.0), ("1m26.4s", 86.4),
    (None, None), ("", None), ("garbage", None),
])
def test_parse_duration(raw, expected):
    got = parse_duration(raw)
    assert got == pytest.approx(expected) if expected is not None else got is None


def test_connection_error_is_transient():
    e = map_exception(conn_error())
    assert type(e) is E.TransientError and e.retryable and e.code == "connection"


def test_timeout_is_transient_with_timeout_code():
    e = map_exception(conn_error(timeout=True))
    assert type(e) is E.TransientError and e.retryable and e.code == "timeout"


def test_429_carries_retry_after_and_is_retryable():
    e = map_exception(status_error(groq.RateLimitError, 429, code="rate_limit_exceeded", headers={"retry-after": "7"}))
    assert isinstance(e, E.RateLimitedError) and e.retryable and e.retry_after == 7.0 and e.status == 429


def test_429_without_header_has_no_retry_after():
    e = map_exception(status_error(groq.RateLimitError, 429))
    assert isinstance(e, E.RateLimitedError) and e.retry_after is None


@pytest.mark.parametrize("cls,status", [(groq.AuthenticationError, 401), (groq.PermissionDeniedError, 403)])
def test_auth_errors_are_permanent(cls, status):
    e = map_exception(status_error(cls, status, code="invalid_api_key"))
    assert isinstance(e, E.AuthError) and not e.retryable and e.code == "invalid_api_key"


def test_404_is_model_not_found_and_permanent():
    e = map_exception(status_error(groq.NotFoundError, 404, code="model_not_found"))
    assert isinstance(e, E.ModelNotFoundError) and isinstance(e, E.PermanentError) and not e.retryable


@pytest.mark.parametrize("cls,status", [(groq.BadRequestError, 400), (groq.UnprocessableEntityError, 422)])
def test_bad_request_is_permanent(cls, status):
    e = map_exception(status_error(cls, status))
    assert isinstance(e, E.BadRequestError) and not e.retryable


def test_413_with_rate_limit_code_is_still_permanent():
    """The real-world trap: the code says rate_limit_exceeded, but the request can never fit, so waiting is useless."""
    e = map_exception(status_error(groq.APIStatusError, 413, code="rate_limit_exceeded"))
    assert isinstance(e, E.BadRequestError) and not e.retryable


def test_json_validate_failed_is_a_model_output_error_and_keeps_the_generation():
    e = map_exception(status_error(groq.BadRequestError, 400, code="json_validate_failed",
                                   extra={"failed_generation": '{"a": [1, 2}'}))
    assert isinstance(e, E.ModelOutputError) and not e.retryable
    assert e.failed_generation == '{"a": [1, 2}'


@pytest.mark.parametrize("cls,status", [(groq.InternalServerError, 500), (groq.InternalServerError, 503),
                                        (groq.APIStatusError, 408), (groq.ConflictError, 409)])
def test_server_side_and_timeouts_are_transient(cls, status):
    e = map_exception(status_error(cls, status))
    assert type(e) is E.TransientError and e.retryable


def test_unknown_4xx_is_permanent_so_we_do_not_hammer_the_api():
    e = map_exception(status_error(groq.APIStatusError, 418))
    assert type(e) is E.PermanentError and not e.retryable


def test_non_groq_exception_is_permanent():
    e = map_exception(KeyError("a bug in our own code"))
    assert isinstance(e, E.PermanentError) and "KeyError" in e.message


def test_taxonomy_flags():
    assert E.TransientError("x").retryable and E.RateLimitedError("x").retryable
    for cls in (E.PermanentError, E.AuthError, E.ModelNotFoundError, E.BadRequestError,
                E.ModelOutputError, E.TruncatedError, E.EmptyOutputError):
        assert not cls("x").retryable
    assert issubclass(E.TruncatedError, E.ModelOutputError) and issubclass(E.RateLimitedError, E.TransientError)
