"""Step 7: command line.   uv run research "your question" [--temperature 0.2 --model ... --json]
Exit codes: 0 ok | 2 bad config/flags/question | 3 LLM/API failure | 4 could not produce a valid report."""
import argparse
import json
import sys

from research_assistant.config import get_settings, with_overrides
from research_assistant.errors import ModelOutputError, ServiceError
from research_assistant.logging_setup import configure_logging
from research_assistant.pipeline import InvalidQuestionError, PipelineError, RunResult, run_research


def render(r: RunResult) -> str:
    p = r.report
    out = [f"QUESTION\n  {p.question}", f"\nSUMMARY\n  {p.summary}", "\nKEY FINDINGS"]
    for i, f in enumerate(p.key_findings, 1):
        out.append(f"  {i}. {f.claim}\n     - {f.support}")
    out += [f"\nCONFIDENCE: {p.confidence}", "\nOPEN QUESTIONS"] + [f"  - {q}" for q in p.open_questions]
    out += ["\nCAVEATS"] + [f"  - {c}" for c in p.caveats]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="research", description="LLM research assistant (NVIDIA Nemotron)")
    ap.add_argument("question")
    ap.add_argument("--model")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--top-p", type=float, dest="top_p")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-tokens", type=int, dest="max_completion_tokens")
    ap.add_argument("--json", action="store_true", help="print the report as JSON only")
    a = ap.parse_args(argv)

    s = with_overrides(get_settings(), model=a.model, temperature=a.temperature, top_p=a.top_p,
                       seed=a.seed, max_completion_tokens=a.max_completion_tokens)
    configure_logging(s)
    try:
        r = run_research(a.question, s)
    except PipelineError as e:
        print(f"error: {e}  (request_id={e.request_id})", file=sys.stderr)
        return 2 if isinstance(e, InvalidQuestionError) else 4
    except ModelOutputError as e:
        print(f"error: the model never produced a valid result: {e.message}", file=sys.stderr)
        return 4
    except ServiceError as e:  # the LLM API, and later the search provider or reranker: all exit 3
        print(f"error: {type(e).__name__}: {e.message}", file=sys.stderr)
        return 3

    print(json.dumps(r.report.model_dump(), indent=2, ensure_ascii=False) if a.json else render(r))
    t = r.totals()
    print(f"\n[request_id={r.request_id}  llm_calls={t.calls} attempts={t.attempts}  tokens: prompt={t.prompt_tokens} "
          f"completion={t.completion_tokens} (reasoning={t.reasoning_tokens})  {r.total_s}s  skipped={len(r.skipped)}]",
          file=sys.stderr)
    if t.unmetered_calls:
        print(f"  note: {t.unmetered_calls} call(s) reported no usage; token totals are a lower bound", file=sys.stderr)
    for name, st in r.stats.items():
        print(f"  {name:11} calls={st.calls} tokens={st.prompt_tokens}+{st.completion_tokens} {st.seconds}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
