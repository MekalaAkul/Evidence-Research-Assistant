"""Step 6: structured output.   uv run python labs/structured_lab.py modes | repair | report"""
import json
import sys
from collections import Counter

from pydantic import ValidationError

from research_assistant.config import get_settings
from research_assistant.errors import LLMError, TruncatedError
from research_assistant.llm_client import LLMResult, NvidiaClient
from research_assistant.logging_setup import configure_logging, new_request_id
from research_assistant.schemas import ResearchReport, SubQuestions
from research_assistant.structured import generate_structured, response_format_for, StructuredOutputError

S = get_settings()
configure_logging(S, path="logs/structured_lab.jsonl")
new_request_id()
which = sys.argv[1]

if which == "modes":
    C = NvidiaClient(S)
    base = [{"role": "system", "content": "Break the user's topic into research sub-questions."},
            {"role": "user", "content": "Topic: coral bleaching"}]
    json_hint = {"role": "system", "content": 'Reply with JSON like {"questions": ["...", "...", "..."]} (3 to 5 questions).'}
    modes = {
        "A prompt-only (asked for JSON in words)": ([json_hint] + base, {}),
        "B response_format=json_object": ([json_hint] + base, {"response_format": {"type": "json_object"}}),
        "C response_format=json_schema strict": (base, {"response_format": response_format_for(SubQuestions)}),
        "D json_object but NO word 'json' in prompt": (base, {"response_format": {"type": "json_object"}}),
    }
    N = 3
    for name, (msgs, extra) in modes.items():
        tally = Counter()
        for _ in range(N):
            try:
                r = C.chat_retrying(msgs, temperature=1.0, max_completion_tokens=1500, **extra)
                try:
                    SubQuestions.model_validate_json(r.text); tally["valid"] += 1
                except ValidationError as ve:
                    kinds = {e["type"] for e in ve.errors()}
                    tally["not JSON (" + r.text.strip()[:12].replace("\n", " ") + "...)" if "json_invalid" in kinds
                          else "valid JSON, wrong shape: " + ve.errors()[0]["msg"][:45]] += 1
            except LLMError as e:
                tally[f"{type(e).__name__} {e.status}: {e.message[:60]}"] += 1
        print(f"{name:46} -> {dict(tally)}")

elif which == "repair":
    class Scripted:
        """Stands in for the LLM: returns/raises the next scripted thing. Deterministic, no network."""
        def __init__(self, script): self.script, self.calls = list(script), []
        def chat_retrying(self, messages, **ov):
            self.calls.append((len(messages), ov["max_completion_tokens"], sum(len(m["content"]) for m in messages)))
            item = self.script.pop(0)
            if isinstance(item, Exception): raise item
            return LLMResult(text=item, reasoning=None, finish_reason="stop", prompt_tokens=0, completion_tokens=0,
                             reasoning_tokens=0, latency_s=0, request_id=None)

    def trunc(text, reasoning=0):
        res = LLMResult(text=text, reasoning=None, finish_reason="length", prompt_tokens=0, completion_tokens=1000,
                        reasoning_tokens=reasoning, latency_s=0, request_id=None)
        return TruncatedError("hit max_completion_tokens", result=res)

    loop = open("tests/fixtures/repetition_loop.txt").read()   # REAL model output
    sane = open("tests/fixtures/normal_citations.txt").read()
    good = json.dumps({"questions": ["What causes coral bleaching?", "How fast do reefs recover?", "Which reefs are most at risk?"]})
    cases = {
        "invalid JSON (markdown fence) -> repaired": ["```json\n" + good + "\n```", good],
        "schema violation (2 questions) -> repaired": [json.dumps({"questions": ["Only one?", "And two?"]}), good],
        "extra field + blank question -> repaired": [json.dumps({"questions": ["", "x", "y"], "note": "hi"}), good],
        "truncated, reasoning ate budget (empty text) -> 2x tokens": [trunc("", reasoning=998), good],
        "truncated, long-but-sane text -> 2x tokens": [trunc(sane), good],
        "truncated by REAL repetition loop -> same tokens, loop not echoed": [trunc(loop), good],
        "loop every time -> gives up, budget never inflated": [trunc(loop), trunc(loop), trunc(loop)],
        "never valid -> gives up after budget": ["nope", "still nope", "no way"],
    }
    for title, script in cases.items():
        llm = Scripted(script)
        print(f"\n=== {title}")
        try:
            out = generate_structured(llm, S, [{"role": "user", "content": "Topic: coral"}], SubQuestions,
                                      max_completion_tokens=1000)
            print(f"   OK after {len(llm.calls)} call(s); (n_messages, max_tokens, chars_sent) per call = {llm.calls}")
        except StructuredOutputError as e:
            print(f"   RAISED after {len(llm.calls)} call(s): {e.message}")
            for h in e.history: print("    ", h)

elif which == "report":
    C = NvidiaClient(S)
    msgs = [{"role": "system", "content": "You are a careful research assistant. Write a research report as JSON. "
             "Be honest about uncertainty; list real caveats."},
            {"role": "user", "content": "Research question: Why did the Bronze Age collapse?"}]
    rep = generate_structured(C, S, msgs, ResearchReport)
    print(json.dumps(rep.model_dump(), indent=2, ensure_ascii=False))
