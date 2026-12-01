"""Step 8: change ONE parameter at a time, same prompt, several samples, measure.
  uv run python labs/params_lab.py temp | topp | seed | tokens | effort | models
"""
import itertools
import statistics
import sys
from difflib import SequenceMatcher

from research_assistant.config import get_settings
from research_assistant.errors import LLMError, ModelOutputError
from research_assistant.llm_client import NvidiaClient
from research_assistant.logging_setup import configure_logging, new_request_id

S = get_settings()
configure_logging(S, path="logs/params_lab.jsonl")
new_request_id()
C = NvidiaClient(S)
MSGS = [{"role": "system", "content": "You are a concise research assistant."},
        {"role": "user", "content": "In two sentences, explain why the Bronze Age collapse happened."}]


def sample(n, messages=MSGS, **params):
    params.setdefault("max_completion_tokens", 1500)
    out = []
    for _ in range(n):
        try:
            out.append(C.chat_retrying(messages, **params))
        except ModelOutputError as e:       # truncated/empty still carry the result + tokens
            out.append(e.result or e)
        except LLMError as e:
            out.append(e)
    return out


def summarize(label, rs):
    ok = [r for r in rs if not isinstance(r, Exception)]
    errs = [r for r in rs if isinstance(r, Exception)]
    if not ok:
        print(f"{label:26} ALL FAILED: {type(errs[0]).__name__}: {errs[0].message[:90]}"); return
    texts = [r.text.strip() for r in ok]
    # word-level + autojunk=False: the default char-level matcher silently discards common letters on texts >=200 chars
    sims = [SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio() for a, b in itertools.combinations(texts, 2)]
    print(f"{label:26} distinct={len(set(texts))}/{len(texts)} "
          f"similarity={statistics.mean(sims) if sims else 1:.2f} "
          f"chars={statistics.mean(len(t) for t in texts):.0f} "
          f"completion_tok={statistics.mean(r.completion_tokens for r in ok):.0f} "
          f"(reasoning {statistics.mean(r.reasoning_tokens for r in ok):.0f}) "
          f"latency={statistics.mean(r.latency_s for r in ok):.2f}s"
          + (f"  [{len(errs)} errors]" if errs else ""))
    print(f"{'':26}   e.g. {texts[0][:150]!r}")


which = sys.argv[1]
N = 3
if which == "temp":
    for t in (0, 0.7, 1.5, 2.0):
        summarize(f"temperature={t}", sample(N, temperature=t))
elif which == "topp":
    print("(temperature fixed at 1.2 so top_p has something to cut)")
    for p in (1.0, 0.9, 0.3, 0.05):
        summarize(f"top_p={p}", sample(N, temperature=1.2, top_p=p))
elif which == "seed":
    summarize("temp=1.0 no seed", sample(4, temperature=1.0))
    summarize("temp=1.0 seed=42", sample(4, temperature=1.0, seed=42))
    summarize("temp=1.0 seed=43", sample(4, temperature=1.0, seed=43))
    summarize("temp=0   seed=42", sample(4, temperature=0, seed=42))
elif which == "tokens":
    for m in (50, 150, 300, 600, 1500):
        rs = sample(1, max_completion_tokens=m)
        r = rs[0]
        print(f"max_completion_tokens={m:5} finish={getattr(r, 'finish_reason', '?'):7} used={getattr(r, 'completion_tokens', '?'):>4} "
              f"reasoning={getattr(r, 'reasoning_tokens', '?'):>4} answer_chars={len(getattr(r, 'text', '').strip())}")
elif which == "effort":
    for e in ("none", "low", "high"):   # the default model (Super VL) lists none/low/high; Ultra lists none/medium/high
        summarize(f"reasoning_effort={e}", sample(N, temperature=0.2, reasoning_effort=e))
elif which == "models":
    for m in ("nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3.5-lightning-30b-a3b"):
        summarize(m, sample(2, temperature=0.2, model=m))
