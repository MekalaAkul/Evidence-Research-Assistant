"""Phase F lab: grounded answering on the golden set, end to end except search and fetch.

For each golden question: rank all 237 passages with the CACHED hosted reranker scores (no rerank requests), apply the calibrated
gate, then answer (MODEL), run the grounding checks, and verify the surviving claims (VERIFIER_MODEL). What it measures:

  answerable       a claim survives AND cites a sentence that overlaps a labelled quote
  unanswerable     nothing survives (gated, `insufficient`, or every claim removed): Phase E's open problem R3 lands here
  off_topic        same
  false_premise    a claim survives citing the contradicting quote, with verdict `partial`

  uv run python labs/answer_eval.py plan                 # what a run would cost; sends nothing
  uv run python labs/answer_eval.py run --fake           # the whole path with a fake model: free, checks the plumbing
  uv run python labs/answer_eval.py run --go [--only a01,u03] [--max-calls N]   # REAL calls (MODEL + VERIFIER_MODEL)
  uv run python labs/answer_eval.py report [--fake]      # tables from the saved results, offline

Results are saved per question in logs/answer_eval/; a re-run skips questions already done (use --redo to repeat them).
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import structlog

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING), logger_factory=structlog.PrintLoggerFactory(sys.stderr))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rank_eval import RankRaw, make_reranker  # noqa: E402

from research_assistant import errors as E  # noqa: E402
from research_assistant.config import get_settings  # noqa: E402
from research_assistant.llm_client import LLMResult, NvidiaClient  # noqa: E402
from research_assistant.web.evaluate import build_corpus, load_pages, load_questions, run_questions  # noqa: E402
from research_assistant.web.evidence import EvidenceRegistry  # noqa: E402
from research_assistant.web.ground import answer_question, split_by_verification, verify_claims  # noqa: E402
from research_assistant.web.rank import RankConfig  # noqa: E402
from research_assistant.web.sufficiency import gate, thresholds_for  # noqa: E402

OUT = Path("logs/answer_eval")


class Counted:
    def __init__(self, inner, budget):
        self.inner, self.budget, self.calls = inner, budget, 0
        self.profile = getattr(inner, "profile", None)

    def chat_retrying(self, messages, **ov):
        if self.budget is not None and self.calls >= self.budget[0]:
            raise SystemExit(f"--max-calls reached ({self.budget[0]}); results so far are saved")
        self.calls += 1
        if self.budget is not None:
            self.budget[1] += 1
        return self.inner.chat_retrying(messages, **ov)


class FakeModel:
    """Free stand-in: the answerer quotes the first shown sentence as its claim; the verifier calls everything supported."""

    def chat_retrying(self, messages, **ov):
        user = messages[1]["content"]
        if "<claims>" in user:
            ids = [line.split('"')[1] for line in user.splitlines() if line.startswith("<claim id=")]
            body = {"results": [{"claim_id": i, "label": "supported", "reason": "fake"} for i in ids]}
        else:
            first = next(line for line in user.splitlines() if line.startswith("E") and "." in line.split(" ")[0])
            sid, text = first.split(" ", 1)
            body = {"verdict": "answered", "claims": [{"text": text[:300], "citations": [sid]}], "missing": []}
        return LLMResult(json.dumps(body), None, "stop", 0, 0, 0, 0.0, None)


def quote_spans(q, corpus):
    out = []
    for page, quote in q.evidence:
        i = corpus.texts[page].find(quote)
        out.append((page, i, i + len(quote)))
    return out


def run(args) -> None:
    settings = get_settings()
    pages, questions = load_pages(), load_questions()
    if args.only:
        keep = set(args.only.split(","))
        questions = [q for q in questions if q.id in keep]
    corpus = build_corpus(pages)
    rr, _, rname = make_reranker("hosted", live=False)
    thresholds = thresholds_for(rname)
    ranked = run_questions(questions, corpus, rr, RankConfig(**RankRaw.base))
    if args.fake:
        answerer = verifier = FakeModel()
        label = "fake"
    else:
        answerer, verifier = NvidiaClient(settings), NvidiaClient(settings, model=settings.verifier_model)
        label = "live"
    budget = [args.max_calls, 0] if args.max_calls else None
    answerer, verifier = Counted(answerer, budget), Counted(verifier, budget)
    path = OUT / f"results_{label}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    results = json.loads(path.read_text()) if path.exists() else {}
    try:
        for q in questions:
            if q.id in results and not args.redo:
                continue
            t0 = time.monotonic()
            r = ranked[q.id]
            g = gate(r, thresholds, hits=1, docs=1)
            rec = {"question": q.question, "category": q.category, "split": q.split, "gate": g.passed, "margin": g.margin}
            if g.passed:
                reg = EvidenceRegistry()
                evidence = [reg.add(p, corpus.sources[p.source_id], pages[p.source_id].title or p.source_id) for p in r.selected_passages]
                try:
                    a = answer_question(answerer, settings, q.question, evidence)
                except E.PermanentError:
                    raise
                except E.LLMError as e:
                    rec.update(error=f"answer: {type(e).__name__}: {e}")
                    results[q.id] = rec
                    continue
                claims = {f"C{i}": c for i, c in enumerate(a.claims, 1)}
                v = verify_claims(verifier, settings, claims, evidence)
                kept, dropped = split_by_verification(claims, v)
                sent = {s.id: (ev.source_id, s.start, s.end) for ev in evidence for s in ev.sentences}
                rec.update(verdict=a.verdict, missing=a.missing, verifier_error=v.error,
                           claims=[{"id": cid, "text": c.text, "citations": c.citations, "label": v.labels.get(cid),
                                    "reason": v.reasons.get(cid), "kept": cid in kept,
                                    "spans": [sent[s] for s in c.citations if s in sent]} for cid, c in claims.items()],
                           grounding_rejected=[{"text": x.text, "reason": x.reason, "problems": list(x.problems)} for x in a.rejected])
            rec["seconds"] = round(time.monotonic() - t0, 1)
            results[q.id] = rec
            print(f"{q.id} {q.category:13s} gate={'pass' if g.passed else 'fail'} verdict={rec.get('verdict', '-'):12s} "
                  f"kept={sum(c['kept'] for c in rec.get('claims', []))} {rec['seconds']}s", file=sys.stderr)
    finally:
        path.write_text(json.dumps(results, indent=1))
        print(f"saved {len(results)} results to {path}; LLM calls this run: answerer {answerer.calls}, verifier {verifier.calls}")


def grade(q, rec, corpus) -> tuple[bool, str]:
    kept = [c for c in rec.get("claims", []) if c["kept"]]
    if "error" in rec:
        return False, "error"
    if q.category in ("unanswerable", "off_topic"):
        if not rec["gate"]:
            return True, "gated"
        return (not kept), ("insufficient" if not kept else f"answered ({rec['verdict']})")
    gold = quote_spans(q, corpus)
    hits = any(p == page and s < j and e > i for c in kept for p, s, e in c["spans"] for page, i, j in gold)
    if not rec["gate"]:
        return False, "gated"
    if q.category == "false_premise":
        return hits and rec["verdict"] == "partial", f"{rec['verdict']}, contradiction {'cited' if hits else 'not cited'}"
    return hits, ("cites the answer" if hits else ("nothing kept" if not kept else "kept claims miss the labelled quote"))


def report(args) -> None:
    path = OUT / f"results_{'fake' if args.fake else 'live'}.json"
    results = json.loads(path.read_text())
    corpus = build_corpus(load_pages())
    qs = [q for q in load_questions() if q.id in results]
    print(f"# Grounded answering on the golden set ({path}, {len(qs)} questions)\n")
    print("| category | split | n | correct | outcomes |\n|---|---|---|---|---|")
    for cat in ("answerable", "false_premise", "unanswerable", "off_topic"):
        for split in ("tune", "heldout"):
            sub = [q for q in qs if q.category == cat and q.split == split]
            if not sub:
                continue
            g = [grade(q, results[q.id], corpus) for q in sub]
            tally: dict[str, int] = {}
            for _, why in g:
                tally[why] = tally.get(why, 0) + 1
            print(f"| {cat} | {split} | {len(sub)} | {sum(ok for ok, _ in g)} | {', '.join(f'{k}: {v}' for k, v in sorted(tally.items()))} |")
    claims = [c for r in results.values() for c in r.get("claims", [])]
    labels: dict[str, int] = {}
    for c in claims:
        labels[c["label"]] = labels.get(c["label"], 0) + 1
    rej: dict[str, int] = {}
    for r in results.values():
        for x in r.get("grounding_rejected", []):
            rej[x["reason"]] = rej.get(x["reason"], 0) + 1
    print(f"\nclaims written: {len(claims)}; verifier labels: {labels}; removed by grounding checks: {rej or 'none'}")
    print(f"verifier failures: {sum(1 for r in results.values() if r.get('verifier_error'))}; answer errors: {sum(1 for r in results.values() if 'error' in r)}")
    print("\n## Wrong outcomes\n")
    for q in qs:
        ok, why = grade(q, results[q.id], corpus)
        if not ok:
            r = results[q.id]
            print(f"- {q.id} ({q.category}): {why}. Q: {q.question}")
            for c in r.get("claims", []):
                print(f"    {c['id']} [{c['label']}{', kept' if c['kept'] else ''}] {c['text']}  {c['citations']}")


def plan(args) -> None:
    questions = load_questions()
    corpus = build_corpus(load_pages())
    rr, _, rname = make_reranker("hosted", live=False)
    ranked = run_questions(questions, corpus, rr, RankConfig(**RankRaw.base))
    passed = sum(gate(ranked[q.id], thresholds_for(rname), hits=1, docs=1).passed for q in questions)
    s = get_settings()
    print(f"{len(questions)} questions; {passed} pass the gate and need an answer call ({s.model}) and at most one verifier call "
          f"({s.verifier_model}).\nAbout {passed * 2} calls, plus repairs (at most {s.max_repairs} per call). No rerank requests "
          f"(cached scores). Nothing is sent without --go.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "run", "report"])
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--max-calls", type=int)
    args = ap.parse_args()
    if args.cmd == "plan":
        plan(args)
    elif args.cmd == "report":
        report(args)
    elif not (args.fake or args.go):
        print("run sends real requests: add --go (or --fake for a free dry run)")
    else:
        run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
