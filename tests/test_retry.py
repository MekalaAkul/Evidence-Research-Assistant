import random

import pytest

from research_assistant.errors import (AuthError, ModelOutputError, RankerUnavailableError, RateLimitedError, SearchAuthError,
                                       SearchRateLimitedError, SearchTransientError, TransientError)
from research_assistant.retry import MAX_DELAY_S, backoff_delay, retry_call
from helpers import FakeTime, make_settings


def run(settings, errors, ft=None, rng=None):
    ft, calls = ft or FakeTime(), []

    def fn(attempt):
        calls.append(attempt)
        if attempt <= len(errors):
            raise errors[attempt - 1]
        return "OK"
    try:
        out = retry_call(fn, settings, sleep=ft.sleep, clock=ft.clock, rng=rng or random.Random(1).random)
    except Exception as e:
        out = e
    return out, calls, ft


def T():
    return TransientError("flaky", code="connection")


def test_success_first_try_no_sleep(settings):
    out, calls, ft = run(settings, [])
    assert (out, calls, ft.slept) == ("OK", [1], [])


def test_transient_then_success(settings):
    out, calls, ft = run(settings, [T(), T()])
    assert out == "OK" and calls == [1, 2, 3] and len(ft.slept) == 2


def test_gives_up_after_max_attempts_and_raises_the_last_error(settings):
    errs = [TransientError(f"e{i}") for i in range(9)]
    out, calls, ft = run(make_settings(max_attempts=3), errs)
    assert out is errs[2] and calls == [1, 2, 3] and len(ft.slept) == 2 and out.attempts == 3


@pytest.mark.parametrize("err", [AuthError("bad key", status=401), ModelOutputError("bad json")])
def test_non_retryable_errors_are_raised_immediately(settings, err):
    out, calls, ft = run(settings, [err])
    assert out is err and calls == [1] and ft.slept == []


def test_max_attempts_one_means_no_retry():
    out, calls, _ = run(make_settings(max_attempts=1), [T()])
    assert isinstance(out, TransientError) and calls == [1]


def test_retry_after_header_wins_over_backoff(settings):
    out, calls, ft = run(settings, [RateLimitedError("slow", retry_after=7.0, status=429)])
    assert out == "OK" and ft.slept == [7.0]


def test_retry_after_longer_than_budget_gives_up_without_sleeping(logs):
    s = make_settings(max_total_retry_s=20)
    out, calls, ft = run(s, [RateLimitedError("slow", retry_after=60.0)])
    assert isinstance(out, RateLimitedError) and calls == [1] and ft.slept == []
    g = logs.events("retry_giveup")[0]
    assert g["reason"] == "budget_exhausted" and g["wanted_delay_s"] == 60.0


def test_429_without_retry_after_falls_back_to_jitter_backoff(settings, logs):
    run(settings, [RateLimitedError("slow", retry_after=None)])
    assert logs.events("retry_scheduled")[0]["delay_source"] == "backoff_jitter"


def test_total_budget_is_wall_clock_across_attempts():
    s = make_settings(max_attempts=10, max_total_retry_s=5, backoff_base_s=4)
    # rng()=1.0 -> full ceiling each time: waits 4, 8(>remaining) -> must stop on the second retry
    out, calls, ft = run(s, [T() for _ in range(9)], rng=lambda: 1.0)
    assert isinstance(out, TransientError) and ft.slept == [4.0] and calls == [1, 2]


@pytest.mark.parametrize("attempt", range(1, 12))
@pytest.mark.parametrize("r", [0.0, 0.5, 0.999999])
def test_backoff_delay_is_bounded(attempt, r):
    d = backoff_delay(attempt, base=1.0, rng=lambda: r)
    ceiling = min(MAX_DELAY_S, 2 ** (attempt - 1))
    assert 0 <= d <= ceiling and d == pytest.approx(r * ceiling)


def test_backoff_never_exceeds_the_cap():
    assert backoff_delay(20, base=5.0, rng=lambda: 1.0) == MAX_DELAY_S


def test_jitter_actually_varies():
    ds = {backoff_delay(3, 1.0, random.Random(i).random) for i in range(20)}
    assert len(ds) > 10


def test_every_retry_is_logged(settings, logs):
    run(settings, [T(), T()])
    ev = logs.events("retry_scheduled")
    assert [(e["failed_attempt"], e["next_attempt"]) for e in ev] == [(1, 2), (2, 3)]
    assert all(e["error_type"] == "TransientError" and e["delay_s"] >= 0 for e in ev)


def test_run_deadline_stops_a_wait_that_would_cross_it(settings, logs):
    ft, calls = FakeTime(), []

    def fn(attempt):
        calls.append(attempt)
        raise RateLimitedError("slow", retry_after=10.0)
    with pytest.raises(RateLimitedError):
        retry_call(fn, settings, deadline=15.0, sleep=ft.sleep, clock=ft.clock)
    assert calls == [1, 2] and ft.slept == [10.0]        # second 10s wait would end at t=20, past 15
    assert logs.events("retry_giveup")[0]["reason"] == "budget_exhausted"


def test_search_errors_are_retried_with_the_same_policy(settings):
    out, calls, ft = run(settings, [SearchTransientError("tavily blip"), SearchRateLimitedError("slow", retry_after=4.0, status=429)])
    assert out == "OK" and calls == [1, 2, 3] and len(ft.slept) == 2 and ft.slept[1] == 4.0


@pytest.mark.parametrize("err", [SearchAuthError("bad key", status=401), RankerUnavailableError("model missing")])
def test_non_retryable_service_errors_are_raised_immediately(settings, err):
    out, calls, ft = run(settings, [err])
    assert out is err and calls == [1] and ft.slept == [] and out.attempts == 1


@pytest.mark.parametrize("hint", [-5.0, float("nan"), float("inf")])
def test_a_nonsense_retry_after_is_ignored_in_favour_of_backoff(settings, logs, hint):
    out, calls, ft = run(settings, [RateLimitedError("slow", retry_after=hint)])
    assert out == "OK" and logs.events("retry_scheduled")[0]["delay_source"] == "backoff_jitter"
    assert 0 <= ft.slept[0] <= 1.0
