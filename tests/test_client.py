import groq
import pytest

from research_assistant import errors as E
from research_assistant.llm_client import GroqClient
from helpers import FakeSDK, conn_error, raw_response, status_error

MSGS = [{"role": "user", "content": "hi"}]


def test_success_returns_result_and_logs_request_and_response(settings, logs):
    sdk = FakeSDK([raw_response("Blue.", reasoning=4, completion=9, prompt=11)])
    r = GroqClient(settings, sdk=sdk).chat(MSGS)
    assert (r.text, r.finish_reason, r.prompt_tokens, r.completion_tokens, r.reasoning_tokens) == ("Blue.", "stop", 11, 9, 4)
    assert r.request_id == "req_1" and r.ratelimit["x-ratelimit-remaining-tokens"] == "7000"
    req, resp = logs.events("llm_request")[0], logs.events("llm_response")[0]
    assert req["model"] == settings.model and req["temperature"] == 0.2 and req["attempt"] == 1
    assert resp["finish_reason"] == "stop" and resp["groq_request_id"] == "req_1" and resp["reasoning_tokens"] == 4


def test_params_come_from_settings_and_overrides_win(settings):
    sdk = FakeSDK([raw_response(), raw_response()])
    c = GroqClient(settings, sdk=sdk)
    c.chat(MSGS)
    c.chat(MSGS, temperature=1.1, max_completion_tokens=77)
    assert sdk.calls[0]["temperature"] == 0.2 and sdk.calls[0]["max_completion_tokens"] == 2000
    assert sdk.calls[1]["temperature"] == 1.1 and sdk.calls[1]["max_completion_tokens"] == 77


def test_seed_only_sent_when_configured():
    from helpers import make_settings
    s1, s2 = FakeSDK([raw_response()]), FakeSDK([raw_response()])
    GroqClient(make_settings(), sdk=s1).chat(MSGS)
    GroqClient(make_settings(seed=42), sdk=s2).chat(MSGS)
    assert "seed" not in s1.calls[0] and s2.calls[0]["seed"] == 42


def test_truncation_raises_with_the_partial_result(settings, logs):
    sdk = FakeSDK([raw_response(text="", finish="length", reasoning=48, completion=50)])
    with pytest.raises(E.TruncatedError) as e:
        GroqClient(settings, sdk=sdk).chat(MSGS)
    assert e.value.result.reasoning_tokens == 48 and "48 of 50" in e.value.message
    assert logs.events("llm_output_problem")[0]["problem"] == "truncated"


def test_200_ok_with_blank_text_is_an_error(settings):
    with pytest.raises(E.EmptyOutputError):
        GroqClient(settings, sdk=FakeSDK([raw_response(text="   ")])).chat(MSGS)


def test_sdk_exception_is_mapped_chained_and_logged(settings, logs):
    boom = status_error(groq.NotFoundError, 404, code="model_not_found", message="no such model")
    with pytest.raises(E.ModelNotFoundError) as e:
        GroqClient(settings, sdk=FakeSDK([boom])).chat(MSGS, attempt=3)
    assert e.value.__cause__ is boom
    ev = logs.events("llm_error")[0]
    assert (ev["error_type"], ev["retryable"], ev["status"], ev["code"], ev["attempt"]) == \
        ("ModelNotFoundError", False, 404, "model_not_found", 3)
    assert ev["sdk_exception"] == "NotFoundError"


def test_connection_error_logged_as_transient(settings, logs):
    with pytest.raises(E.TransientError):
        GroqClient(settings, sdk=FakeSDK([conn_error()])).chat(MSGS)
    assert logs.events("llm_error")[0]["retryable"] is True


def test_real_sdk_is_built_with_hidden_retries_disabled(settings):
    """Regression for failure A14: groq.Groq() defaults to max_retries=2, hiding failures and tripling requests."""
    assert GroqClient(settings).sdk.max_retries == 0


@pytest.mark.parametrize("breakage", ["no_choices", "choices_none", "no_message"])
def test_200_ok_without_a_usable_choice_is_our_error_not_a_crash(settings, breakage):
    raw = raw_response()
    resp = raw.parse()
    if breakage == "no_message":
        resp.choices[0].message = None
    else:
        resp.choices = [] if breakage == "no_choices" else None
    with pytest.raises(E.EmptyOutputError):
        GroqClient(settings, sdk=FakeSDK([raw])).chat(MSGS)


def test_missing_usage_does_not_discard_a_good_answer(settings):
    raw = raw_response("Blue.")
    raw.parse().usage = None
    r = GroqClient(settings, sdk=FakeSDK([raw])).chat(MSGS)
    assert r.text == "Blue." and (r.prompt_tokens, r.completion_tokens, r.reasoning_tokens) == (0, 0, 0)


def test_result_records_which_attempt_succeeded(settings):
    assert GroqClient(settings, sdk=FakeSDK([raw_response()])).chat(MSGS, attempt=3).attempts == 3


def test_deadline_shortens_the_request_timeout_and_is_not_sent_to_the_api(settings):
    import time
    sdk = FakeSDK([raw_response(), raw_response(), raw_response()])
    c = GroqClient(settings, sdk=sdk)
    c.chat_retrying(MSGS, deadline=time.monotonic() + 5)
    c.chat_retrying(MSGS, deadline=time.monotonic() + 500)
    c.chat_retrying(MSGS)
    assert 1.0 <= sdk.calls[0]["timeout"] <= 5 and sdk.calls[1]["timeout"] == settings.timeout_s
    assert "timeout" not in sdk.calls[2] and all("deadline" not in k for k in sdk.calls)
