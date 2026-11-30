"""Step 4 demo B: retries against the REAL API.
  uv run python labs/retry_live.py badkey | unreachable | burst
"""
import sys
import time

import groq
from pydantic import SecretStr

from research_assistant.config import get_settings
from research_assistant.errors import LLMError
from research_assistant.llm_client import GroqClient
from research_assistant.logging_setup import configure_logging, new_request_id

S = get_settings()
configure_logging(S)
new_request_id()
which = sys.argv[1]


def run(client, msgs, label, **kw):
    t0 = time.perf_counter()
    try:
        r = client.chat_retrying(msgs, **kw) if label.startswith("retrying") else client.chat(msgs, **kw)
        out = f"OK  '{r.text.strip()[:30]}'"
    except LLMError as e:
        out = f"{type(e).__name__} (status={e.status}, attempts={getattr(e, 'attempts', 1)}, retry_after={getattr(e, 'retry_after', None)})"
    print(f"[{time.perf_counter() - t0:5.1f}s] {label:28} {out}")


if which == "badkey":
    c = GroqClient(S.model_copy(update={"groq_api_key": SecretStr("gsk_" + "x" * 52)}))
    run(c, [{"role": "user", "content": "hi"}], "retrying, bad key")

elif which == "unreachable":
    s = S.model_copy(update={"max_attempts": 4, "backoff_base_s": 0.5})
    c = GroqClient(s, sdk=groq.Groq(api_key="gsk_" + "x" * 52, base_url="http://127.0.0.1:9", timeout=2, max_retries=0))
    run(c, [{"role": "user", "content": "hi"}], "retrying, server down")

elif which == "burst":
    c = GroqClient(S)
    big = [{"role": "user", "content": "hello world " * 1500 + "\nReply with the single word OK."}]
    print("--- 5 calls back-to-back, NO retries (each ~3000 tokens vs an 8000/min limit) ---")
    for i in range(5):
        run(c, big, f"plain call {i + 1}", max_completion_tokens=300)
    print("--- same call WITH retries ---")
    run(c, big, "retrying, same prompt", max_completion_tokens=300)
