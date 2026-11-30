"""Step 4 demo A: the retry POLICY with scripted failures and a fake clock (instant, deterministic).
Run: uv run python labs/retry_demo.py
"""
import random

from research_assistant.config import get_settings
from research_assistant.errors import AuthError, RateLimitedError, TransientError
from research_assistant.logging_setup import configure_logging, new_request_id
from research_assistant.retry import retry_call

S = get_settings().model_copy(update={"max_attempts": 5, "backoff_base_s": 1.0, "max_total_retry_s": 20.0})
configure_logging(S, path="logs/retry_demo.jsonl")


class FakeTime:
    def __init__(self): self.t, self.slept = 0.0, []
    def sleep(self, s): self.slept.append(round(s, 2)); self.t += s
    def clock(self): return self.t


def scenario(title, errors, final="OK"):
    new_request_id()
    ft, calls = FakeTime(), []
    def fn(attempt):
        calls.append(attempt)
        if attempt <= len(errors):
            raise errors[attempt - 1]
        return final
    print(f"\n=== {title}")
    try:
        r = retry_call(fn, S, sleep=ft.sleep, clock=ft.clock, rng=random.Random(42).random)
        print(f"-> result={r!r} after {len(calls)} call(s); slept {ft.slept}")
    except Exception as e:
        print(f"-> RAISED {type(e).__name__} after {len(calls)} call(s); slept {ft.slept}")


T = lambda: TransientError("flaky", code="connection")
scenario("transient x2 then success", [T(), T()])
scenario("always transient (hits max_attempts=5)", [T()] * 9)
scenario("permanent error: no retry at all", [AuthError("bad key", status=401)])
scenario("429 with Retry-After=7 then success", [RateLimitedError("slow down", retry_after=7.0, status=429)])
scenario("429 asks for 60s but budget is 20s -> give up now", [RateLimitedError("slow down", retry_after=60.0, status=429)])
