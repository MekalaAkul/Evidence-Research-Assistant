"""Step 4: bounded retries.

Rules (each one is a decision you can argue with):
  1. Only errors with `retryable=True` are retried. Permanent errors raise immediately.
  2. At most `max_attempts` calls in total (the first call counts).
  3. Wall-clock budget: never sleep past `max_total_retry_s` since the first attempt began.
  4. Wait time = "full jitter" exponential backoff: uniform(0, min(MAX_DELAY, base * 2**(n-1))).
     Jitter matters: without it, 1000 clients that failed together all retry together.
  5. If the server says how long to wait (429 + Retry-After), that wins over our guess,
     but if it exceeds the remaining budget we give up now instead of sleeping uselessly.
`sleep`, `clock` and `rng` are parameters so tests and demos run instantly and deterministically.
"""
import random
import time
from typing import Callable, TypeVar

from research_assistant.config import Settings
from research_assistant.errors import LLMError, RateLimitedError
from research_assistant.logging_setup import get_logger

T = TypeVar("T")
MAX_DELAY_S = 30.0
log = get_logger("retry")


def backoff_delay(attempt: int, base: float, rng: Callable[[], float]) -> float:
    """Full jitter. attempt is the attempt that just FAILED (1-based)."""
    ceiling = min(MAX_DELAY_S, base * 2 ** (attempt - 1))
    return rng() * ceiling


def retry_call(
    fn: Callable[[int], T],
    settings: Settings,
    *,
    deadline: float | None = None,  # same time base as clock(); caps waits across the whole run
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> T:
    """Call fn(attempt) until it succeeds or we run out of attempts/budget. Raises the LAST error."""
    start = clock()
    for attempt in range(1, settings.max_attempts + 1):
        try:
            return fn(attempt)
        except LLMError as e:
            e.attempts = attempt  # lets callers/logs know how many tries it took
            if not e.retryable:
                log.info("retry_giveup", reason="not_retryable", attempt=attempt, error_type=type(e).__name__)
                raise
            if attempt == settings.max_attempts:
                log.warning("retry_giveup", reason="max_attempts", attempt=attempt, error_type=type(e).__name__)
                raise

            server_hint = e.retry_after if isinstance(e, RateLimitedError) else None
            if server_hint is not None:
                delay, source = server_hint, "retry_after_header"
            else:
                delay, source = backoff_delay(attempt, settings.backoff_base_s, rng), "backoff_jitter"

            elapsed = clock() - start
            remaining = settings.max_total_retry_s - elapsed
            if deadline is not None:
                remaining = min(remaining, deadline - clock())
            if delay > remaining:
                log.warning("retry_giveup", reason="budget_exhausted", attempt=attempt, wanted_delay_s=round(delay, 2),
                            budget_remaining_s=round(max(remaining, 0), 2), error_type=type(e).__name__)
                raise

            log.warning("retry_scheduled", failed_attempt=attempt, next_attempt=attempt + 1,
                        delay_s=round(delay, 2), delay_source=source, error_type=type(e).__name__,
                        code=e.code, budget_remaining_s=round(remaining - delay, 2))
            sleep(delay)
    raise AssertionError("unreachable: loop always returns or raises")
