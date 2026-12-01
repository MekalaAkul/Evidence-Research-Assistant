import time

import httpx
import pytest

from research_assistant import errors as E
from research_assistant.llm_client import NvidiaClient, profile_for
from helpers import KEY, client_for, completion, conn_error, http_error, make_settings, ok

MSGS = [{"role": "user", "content": "hi"}]
SUPER = "nvidia/nemotron-3.5-super-vl-120b-a12b"
ULTRA = "nvidia/nemotron-3-ultra-550b-a55b"


def test_success_returns_result_and_logs_request_and_response(settings, logs):
    c, server = client_for([ok("Blue.", reasoning=4, completion_tokens=9, prompt=11,
                               headers={"x-ratelimit-remaining-tokens": "7000"})], settings)
    r = c.chat(MSGS)
    assert (r.text, r.finish_reason, r.prompt_tokens, r.completion_tokens, r.reasoning_tokens) == ("Blue.", "stop", 11, 9, 4)
    assert r.request_id == "req_1" and r.ratelimit == {"x-ratelimit-remaining-tokens": "7000"}
    req, resp = logs.events("llm_request")[0], logs.events("llm_response")[0]
    assert req["model"] == settings.model and req["temperature"] == 0.2 and req["attempt"] == 1
    assert resp["finish_reason"] == "stop" and resp["nvidia_request_id"] == "req_1" and resp["reasoning_tokens"] == 4


def test_request_goes_to_the_configured_base_url_with_bearer_auth_and_never_streams(settings):
    c, server = client_for([ok()], settings)
    c.chat(MSGS)
    req = server.requests[0]
    assert str(req.url) == "https://integrate.api.nvidia.com/v1/chat/completions" and req.method == "POST"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    assert server.bodies[0]["stream"] is False          # NVIDIA's default is TRUE; we must ask for false every time
    assert server.bodies[0]["messages"] == MSGS


def test_a_different_base_url_is_honoured():
    c, server = client_for([ok()], make_settings(nvidia_base_url="https://nim.example.com/v1"))
    c.chat(MSGS)
    assert str(server.requests[0].url) == "https://nim.example.com/v1/chat/completions"


def test_the_key_is_never_logged(settings, logs, capsys):
    c, _ = client_for([ok()], settings)
    c.chat(MSGS)
    assert KEY not in logs.path.read_text() and KEY not in capsys.readouterr().err


def test_params_come_from_settings_and_overrides_win_and_max_tokens_is_the_wire_name(settings):
    c, server = client_for([ok(), ok()], settings)
    c.chat(MSGS)
    c.chat(MSGS, temperature=1.0, max_completion_tokens=77)
    b0, b1 = server.bodies
    assert b0["temperature"] == 0.2 and b0["max_tokens"] == 8192 and b0["top_p"] == 1.0
    assert b1["temperature"] == 1.0 and b1["max_tokens"] == 77
    assert "max_completion_tokens" not in b0 and "max_completion_tokens" not in b1


def test_seed_only_sent_when_configured():
    c1, s1 = client_for([ok()], make_settings())
    c2, s2 = client_for([ok()], make_settings(seed=42))
    c1.chat(MSGS)
    c2.chat(MSGS)
    assert "seed" not in s1.bodies[0] and s2.bodies[0]["seed"] == 42


def test_model_defaults_to_settings_and_can_be_chosen_per_client_or_per_call():
    c, server = client_for([ok(), ok(), ok()], make_settings(), model=ULTRA)
    c.chat(MSGS)
    c.chat(MSGS, model=SUPER)
    plain, s2 = client_for([ok()], make_settings())
    plain.chat(MSGS)
    assert [b["model"] for b in server.bodies[:2]] == [ULTRA, SUPER] and s2.bodies[0]["model"] == SUPER


@pytest.mark.parametrize("model", [SUPER, ULTRA])
def test_known_models_get_the_reasoning_effort_setting(model):
    c, server = client_for([ok(), ok()], make_settings(reasoning_effort="none"), model=model)
    c.chat(MSGS)
    assert server.bodies[0]["reasoning_effort"] == "none"


def test_an_unknown_model_gets_no_reasoning_effort_field():
    """Phase 0: the API schema forbids unknown fields. A model we have no profile for gets the conservative request."""
    c, server = client_for([ok()], make_settings(model="acme/some-model"))
    c.chat(MSGS)
    assert "reasoning_effort" not in server.bodies[0]
    assert not profile_for("acme/some-model").response_format and profile_for(SUPER).response_format
    assert profile_for(ULTRA).response_format      # observed enforced on Ultra too, though the docs are silent


def test_response_format_passes_through_when_the_caller_asks_for_it():
    rf = {"type": "json_schema", "json_schema": {"name": "X", "schema": {"type": "object"}, "strict": True}}
    c, server = client_for([ok()], make_settings())
    c.chat(MSGS, response_format=rf)
    assert server.bodies[0]["response_format"] == rf


def test_reasoning_text_and_reasoning_tokens_are_captured(settings):
    c, _ = client_for([ok("391", reasoning=55, completion_tokens=60, reasoning_text="17*23 = 391")], settings)
    r = c.chat(MSGS)
    assert r.reasoning == "17*23 = 391" and r.reasoning_tokens == 55 and r.text == "391"


def test_truncation_raises_with_the_partial_result(settings, logs):
    c, _ = client_for([ok("", finish="length", reasoning=48, completion_tokens=50)], settings)
    with pytest.raises(E.TruncatedError) as e:
        c.chat(MSGS)
    assert e.value.result.reasoning_tokens == 48 and "48 of 50" in e.value.message
    assert logs.events("llm_output_problem")[0]["problem"] == "truncated"


def test_null_content_with_finish_length_is_truncation_not_a_crash(settings):
    """Phase 0: Super VL at max_tokens=16 answered 200 with content: null and finish_reason: length."""
    body = completion("", finish="length")
    body["choices"][0]["message"]["content"] = None
    c, _ = client_for([httpx.Response(200, json=body)], settings)
    with pytest.raises(E.TruncatedError) as e:
        c.chat(MSGS)
    assert e.value.result.text == ""


def test_200_ok_with_blank_text_is_an_error(settings):
    c, _ = client_for([ok("   ")], settings)
    with pytest.raises(E.EmptyOutputError):
        c.chat(MSGS)


@pytest.mark.parametrize("body", [{}, {"choices": None}, {"choices": []}, {"choices": [{}]},
                                  {"choices": [{"message": None, "finish_reason": "stop"}]}])
def test_200_ok_without_a_usable_choice_is_our_error_not_a_crash(settings, body):
    c, _ = client_for([httpx.Response(200, json=body)], settings)
    with pytest.raises(E.EmptyOutputError):
        c.chat(MSGS)


def test_200_ok_that_is_not_json_is_an_error_not_a_crash(settings):
    c, _ = client_for([httpx.Response(200, text="<html>gateway page</html>")], settings)
    with pytest.raises(E.EmptyOutputError) as e:
        c.chat(MSGS)
    assert e.value.result is None          # nothing was reported, so the pipeline counts it as unmetered


def test_missing_usage_does_not_discard_a_good_answer(settings):
    body = completion("Blue.")
    del body["usage"]
    c, _ = client_for([httpx.Response(200, json=body)], settings)
    r = c.chat(MSGS)
    assert r.text == "Blue." and (r.prompt_tokens, r.completion_tokens, r.reasoning_tokens) == (0, 0, 0)


def test_202_pending_is_never_parsed_as_success(settings):
    c, _ = client_for([httpx.Response(202, json={"status": "pending"}, headers={"nvcf-reqid": "abc"})], settings)
    with pytest.raises(E.TransientError) as e:
        c.chat(MSGS)
    assert e.value.code == "pending" and e.value.retryable


def test_http_error_is_mapped_and_logged(settings, logs):
    c, _ = client_for([http_error(404, text="404 page not found\n")], settings)
    with pytest.raises(E.ModelNotFoundError) as e:
        c.chat(MSGS, attempt=3)
    assert "404 page not found" in e.value.message
    ev = logs.events("llm_error")[0]
    assert (ev["error_type"], ev["retryable"], ev["status"], ev["attempt"]) == ("ModelNotFoundError", False, 404, 3)


def test_transport_failure_is_mapped_chained_and_logged_as_retryable(settings, logs):
    boom = conn_error()
    c, _ = client_for([boom], settings)
    with pytest.raises(E.TransientError) as e:
        c.chat(MSGS)
    assert e.value.__cause__ is boom and e.value.code == "connection"
    ev = logs.events("llm_error")[0]
    assert ev["retryable"] is True and ev["transport_exception"] == "ConnectError"


def test_error_text_from_the_server_cannot_leak_the_key(settings, logs):
    c, _ = client_for([http_error(401, json_body={"detail": f"bad key {KEY} and nvapi-{'Z' * 30}"})], settings)
    with pytest.raises(E.AuthError) as e:
        c.chat(MSGS)
    assert KEY not in e.value.message and "ZZZZZZZZ" not in e.value.message and "***" in e.value.message
    assert KEY not in logs.path.read_text()


def test_one_chat_call_is_exactly_one_http_request_even_on_a_5xx(settings):
    """Regression for failure A14 (hidden retries): the client itself must never retry behind our back."""
    c, server = client_for([http_error(503, text="busy")], settings)
    with pytest.raises(E.TransientError):
        c.chat(MSGS)
    assert len(server.requests) == 1


def test_the_http_client_ignores_proxy_environment_and_never_follows_redirects(settings):
    c = NvidiaClient(settings)
    assert c.http.trust_env is False and c.http.follow_redirects is False


def test_result_records_which_attempt_succeeded(settings):
    c, _ = client_for([ok()], settings)
    assert c.chat(MSGS, attempt=3).attempts == 3


def test_deadline_shortens_the_request_timeout_and_is_not_sent_to_the_api(settings):
    c, server = client_for([ok(), ok(), ok()], settings)
    c.chat_retrying(MSGS, deadline=time.monotonic() + 5)
    c.chat_retrying(MSGS, deadline=time.monotonic() + 500)
    c.chat_retrying(MSGS)
    reads = [r.extensions["timeout"]["read"] for r in server.requests]
    assert 1.0 <= reads[0] <= 5 and reads[1] == settings.timeout_s and reads[2] == settings.timeout_s
    assert all("deadline" not in b and "timeout" not in b for b in server.bodies)


def test_chat_retrying_retries_a_transient_failure_then_succeeds(settings):
    c, server = client_for([http_error(503, text="busy"), ok("done")], make_settings(backoff_base_s=0.001))
    r = c.chat_retrying(MSGS)
    assert r.text == "done" and r.attempts == 2 and len(server.requests) == 2


def test_chat_retrying_does_not_retry_a_bad_key(settings):
    c, server = client_for([http_error(403, json_body={"status": 403, "title": "Forbidden", "detail": "Authorization failed"})],
                           settings)
    with pytest.raises(E.AuthError) as e:
        c.chat_retrying(MSGS)
    assert len(server.requests) == 1 and e.value.attempts == 1 and "Authorization failed" in e.value.message
