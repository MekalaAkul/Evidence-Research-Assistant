"""Step 2 demo: make one REAL Groq call and log it the way our client will in step 3.
Also deliberately tries to leak the key and to log a huge string, to prove the safety nets work.
Run: uv run python labs/logging_demo.py
"""
import time

import httpx

from research_assistant.config import get_settings
from research_assistant.logging_setup import configure_logging, get_logger, new_request_id

s = get_settings()
configure_logging(s)
log = get_logger("demo")
rid = new_request_id()

messages = [
    {"role": "system", "content": "You are a concise research assistant."},
    {"role": "user", "content": "In one sentence, what caused the Bronze Age collapse?"},
]
params = {"temperature": s.temperature, "top_p": s.top_p, "max_completion_tokens": s.max_completion_tokens}

log.info("llm_request", attempt=1, model=s.model, params=params, messages=messages)

t0 = time.perf_counter()
r = httpx.post(
    "https://api.groq.com/openai/v1/chat/completions",
    headers={"Authorization": f"Bearer {s.groq_api_key.get_secret_value()}"},
    json={"model": s.model, "messages": messages, **params},
    timeout=s.timeout_s,
)
latency = round(time.perf_counter() - t0, 3)
d = r.json()
u = d["usage"]
log.info(
    "llm_response",
    attempt=1, status=r.status_code, latency_s=latency, finish_reason=d["choices"][0]["finish_reason"],
    prompt_tokens=u["prompt_tokens"], completion_tokens=u["completion_tokens"],
    reasoning_tokens=u["completion_tokens_details"]["reasoning_tokens"],
    groq_total_time=u["total_time"], groq_queue_time=u["queue_time"],
    ratelimit_remaining_tokens=int(r.headers["x-ratelimit-remaining-tokens"]),
    ratelimit_reset_tokens=r.headers["x-ratelimit-reset-tokens"],
    groq_request_id=r.headers["x-request-id"],
    answer=d["choices"][0]["message"]["content"],
)

# --- deliberate mistakes: the safety nets must catch these ---
log.warning("oops_leak_attempt", headers={"Authorization": f"Bearer {s.groq_api_key.get_secret_value()}"},
            note=f"debugging, key is {s.groq_api_key.get_secret_value()}")
log.info("huge_text", text="lorem ipsum " * 100)
log.debug("this_is_filtered_at_INFO")
