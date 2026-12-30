"""Phase E: prove the ranking before using it. Grades rankers against the golden set (tests/fixtures/golden.jsonl).

    uv run python labs/rank_eval.py plan                       what each command would send; sends nothing
    uv run python labs/rank_eval.py bm25                       BM25 alone (free, offline)
    uv run python labs/rank_eval.py score  -r hosted --go      ONE reranker request per question (about 40) + a few more, results cached on disk
    uv run python labs/rank_eval.py score  -r local  --go      local cross-encoder (needs `uv add --dev fastembed`; downloads ~80 MB once)
    uv run python labs/rank_eval.py report -r hosted           every table, from the cache only: no network
    uv run python labs/rank_eval.py repeat -r hosted --go      re-ask 5 questions to see whether the scores drift (5 requests)
    -r lexical                                                 BM25 scores used as logits; needs nothing, dry-runs the whole pipeline

Scores are cached per (reranker, query, passage text) in logs/rank_eval/cache_<reranker>.json, so every ablation reuses one pass:
the BM25-60 prefilter is a subset of the BM25-200 one. Nothing here tunes anything: thresholds are only SWEPT and shown, and the
person decides (blueprint section Phase E). Tune on the `tune` half, read the `heldout` half.
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import logging  # noqa: E402

import structlog  # noqa: E402

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING), logger_factory=structlog.PrintLoggerFactory(sys.stderr))  # tables only on stdout

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from research_assistant.config import get_settings  # noqa: E402
from research_assistant.web.bm25 import BM25  # noqa: E402
from research_assistant.web.evaluate import (  # noqa: E402
    auc, build_corpus, gate_sweep, load_pages, load_questions, rank_by_bm25, run_questions, summarize)
from research_assistant.web.rank import RankConfig  # noqa: E402
from research_assistant.web.rerank import CachingReranker, NemotronReranker  # noqa: E402
from research_assistant.web.sufficiency import thresholds_for  # noqa: E402

OUT = Path("logs/rank_eval")
LADDER = {   # name -> RankConfig. Caps and diversity are switched off until the last row so each row adds ONE thing
    "reranker only": dict(weights=(1.0, 0.0, 0.0), top_k=12, per_source=12, per_domain=12, first_pass_domains=0),
    "+ blend": dict(top_k=12, per_source=12, per_domain=12, first_pass_domains=0),
    "+ caps and diversity": dict(),
}


def cfg(**kw) -> RankConfig:
    return RankConfig(**{**RankRaw.base, **kw})


class RankRaw:
    base = dict(prefilter_n=200, per_source_prefilter=25, floor=None, a=1.0, b=0.0, top_k=12, per_source=3, per_domain=4, first_pass_domains=5)


class Lexical:
    """BM25 scores as logits: lets the whole lab run with no network and no model. NOT a serious ranker."""
    name = "lexical"

    def score(self, query, texts, *, deadline=None):
        return list(BM25(texts).scores(query))


class FastembedReranker:
    """The local cross-encoder baseline (lab only: fastembed is not a runtime dependency)."""
    name = "local:Xenova/ms-marco-MiniLM-L-6-v2"

    def __init__(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.model = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")

    def score(self, query, texts, *, deadline=None):
        return [float(x) for x in self.model.rerank(query, texts, batch_size=4)]    # batch size set explicitly: memory (blueprint section 3)


class CacheOnly:
    """Reads the cache and refuses to guess: a missing score is an error, never a zero."""
    def __init__(self, name):
        self.name = name

    def score(self, query, texts, *, deadline=None):
        raise RuntimeError(f"no cached score for this request ({len(texts)} passages): run `score` first")


class Counting:
    def __init__(self, inner, limit=None):
        self.inner, self.limit, self.requests, self.passages = inner, limit, 0, 0

    @property
    def name(self):
        return self.inner.name

    def score(self, query, texts, *, deadline=None):
        if self.limit is not None and self.requests >= self.limit:
            raise RuntimeError(f"--max-requests {self.limit} reached")
        self.requests += 1
        self.passages += len(texts)
        return self.inner.score(query, texts, deadline=deadline)


# ---------------------------------------------------------------------------------------------------- cache on disk
def cache_path(name: str) -> Path:
    return OUT / f"cache_{re.sub(r'[^A-Za-z0-9._-]+', '_', name)}.json"


def load_store(name: str) -> dict:
    p = cache_path(name)
    return {tuple(k): v for k, v in json.loads(p.read_text())} if p.exists() else {}


def save_store(name: str, store: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path(name).write_text(json.dumps([[list(k), v] for k, v in sorted(store.items())]))


def make_reranker(kind: str, *, live: bool, limit: int | None = None):
    if kind == "lexical":
        inner = Lexical()
    elif kind == "local":
        inner = FastembedReranker()
    elif kind == "hosted":
        inner = NemotronReranker(get_settings())
    else:
        raise SystemExit(f"unknown reranker {kind}")
    store = load_store(inner.name)
    counted = Counting(inner if live else CacheOnly(inner.name), limit)
    return CachingReranker(counted, store), counted, inner.name


# ---------------------------------------------------------------------------------------------------- tables
def f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def table(rows, header):
    print("| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


def metrics_row(name, questions, ranked, corpus):
    out = [name]
    for split in ("tune", "heldout", None):
        s = summarize(questions, ranked, corpus, split=split)
        out += [f(s["recall@12"]), f(s["ndcg@12"]), f(s["mrr"])]
    return out


METRIC_HEADER = ["configuration", "tune recall@12", "tune nDCG@12", "tune MRR", "held-out recall@12", "held-out nDCG@12", "held-out MRR", "all recall@12", "all nDCG@12", "all MRR"]


def ranked_of(runs):
    return {qid: [t.cid for t in r.selected] for qid, r in runs.items()}


def best_logit(res):
    return max((t.ce_logit for t in res.selected if t.ce_logit is not None), default=None)


def separation(questions, runs):
    rows = []
    for split in ("tune", "heldout", None):
        qs = [q for q in questions if split is None or q.split == split]
        pos = [best_logit(runs[q.id]) for q in qs if q.category in ("answerable", "false_premise")]
        neg = [best_logit(runs[q.id]) for q in qs if q.category in ("unanswerable", "off_topic")]
        onl = [best_logit(runs[q.id]) for q in qs if q.category == "unanswerable"]
        ans = [best_logit(runs[q.id]) for q in qs if q.category == "answerable"]
        ok = lambda xs: [x for x in xs if x is not None]  # noqa: E731
        rows.append([split or "all", f(auc(ok(pos), ok(neg))), f(auc(ok(ans), ok(onl)))])
    return rows


def report(kind: str, args) -> None:
    pages, questions = load_pages(), load_questions()
    filtered, raw = build_corpus(pages), build_corpus(pages, filtered=False)
    rr, counted, name = make_reranker(kind, live=False)
    print(f"# Rank evaluation: reranker `{name}` ({len(questions)} questions, {len(filtered.passages)} passages filtered / {len(raw.passages)} unfiltered)\n")
    print("## BM25 alone\n")
    bm = lambda c: {q.id: rank_by_bm25(q.question, c.passages, 12) for q in questions}  # noqa: E731
    table([metrics_row("BM25 only, unfiltered pages", questions, bm(raw), raw), metrics_row("BM25 only, filtered pages", questions, bm(filtered), filtered)], METRIC_HEADER)
    print("## Ablation ladder (each row adds one thing)\n")
    rows = [metrics_row("BM25 only (unfiltered)", questions, bm(raw), raw)]
    first = True
    for label, kw in LADDER.items():
        r = run_questions(questions, raw, rr, cfg(**kw))
        rows.append(metrics_row(f"{label} (unfiltered)", questions, ranked_of(r), raw))
        if first:
            first = False
            rows.append(metrics_row("+ section filter", questions, ranked_of(run_questions(questions, filtered, rr, cfg(**kw))), filtered))
    full = run_questions(questions, filtered, rr, cfg())
    rows.append(metrics_row("(final row repeated on filtered pages)", questions, ranked_of(full), filtered))
    table(rows, METRIC_HEADER)
    print("## Prefilter size (filtered pages, full configuration)\n")
    table([metrics_row("BM25 prefilter 200 (hosted preset)", questions, ranked_of(full), filtered),
           metrics_row("BM25 prefilter 60, 10 per source (local preset)", questions,
                       ranked_of(run_questions(questions, filtered, rr, cfg(prefilter_n=60, per_source_prefilter=10))), filtered)], METRIC_HEADER)
    print("## Does the best logit separate answerable from unanswerable? (AUC; 0.5 = no)\n")
    table(separation(questions, full), ["split", "answerable+false premise vs unanswerable+off topic", "answerable vs on-topic unanswerable"])
    print("## Best logit per category (mean and range)\n")
    cat_rows = []
    for cat in ("answerable", "false_premise", "unanswerable", "off_topic"):
        xs = [best_logit(full[q.id]) for q in questions if q.category == cat and best_logit(full[q.id]) is not None]
        cat_rows.append([cat, len(xs), f(sum(xs) / len(xs), 2) if xs else "n/a", f(min(xs), 2) if xs else "n/a", f(max(xs), 2) if xs else "n/a"])
    table(cat_rows, ["category", "n", "mean", "min", "max"])
    print("## Gate sweep (thresholds are shown, not chosen)\n")
    allv = sorted(x for x in (best_logit(r) for r in full.values()) if x is not None)
    strongs = sorted({round(allv[min(len(allv) - 1, int(i * (len(allv) - 1) / 9))], 2) for i in range(10)})
    for split in ("tune", "heldout"):
        qs = [q for q in questions if q.split == split]
        grid = [(s, round(s - d, 2)) for s in strongs for d in (0.0, 1.0, 2.0)]
        sweep = gate_sweep(qs, full, grid)
        print(f"### {split}\n")
        table([[r["strong"], r["weak"], f(r["answerable_passed"], 2), f(r["false_premise_passed"], 2), f(r["unanswerable_wrongly_passed"], 2),
                f(r["unanswerable_passed"], 2), f(r["off_topic_passed"], 2)] for r in sweep],
              ["strong", "weak", "answerable passed", "false premise passed", "unanswerable wrongly passed (pooled)", "on-topic unanswerable passed", "off-topic passed"])
    cal = thresholds_for(name)
    if cal is not None:
        print(f"## Calibrated gate for `{name}` ({'margin: best selected logit minus the median scored logit' if cal.relative else 'absolute logit'}; "
              f"strong {cal.strong}, weak {cal.weak})\n")
        grid = [(round(x / 10, 2), round(x / 10, 2)) for x in range(10, 19)]
        for split in ("tune", "heldout"):
            qs = [q for q in questions if q.split == split]
            print(f"### {split} (strong = weak; the calibrated value is marked)\n")
            table([[f"**{r['strong']}**" if r["strong"] == cal.strong else str(r["strong"]), f(r["answerable_passed"], 2), f(r["false_premise_passed"], 2),
                    f(r["unanswerable_wrongly_passed"], 2), f(r["unanswerable_passed"], 2), f(r["off_topic_passed"], 2)]
                   for r in gate_sweep(qs, full, grid, cal)],
                  ["margin threshold", "answerable passed", "false premise passed", "unanswerable wrongly passed (pooled)", "on-topic unanswerable passed", "off-topic passed"])
    OUT.mkdir(parents=True, exist_ok=True)
    detail = {q.id: {"question": q.question, "category": q.category, "split": q.split,
                     "selected": [{"cid": t.cid, "page": t.source_id, "logit": t.ce_logit, "final": t.final, "rank": t.rank} for t in full[q.id].selected]}
              for q in questions}
    (OUT / f"detail_{re.sub(r'[^A-Za-z0-9._-]+', '_', name)}.json").write_text(json.dumps(detail, indent=1))
    print(f"(per-question detail: {OUT}/detail_*.json)")


def score(kind: str, args) -> None:
    pages, questions = load_pages(), load_questions()
    rr, counted, name = make_reranker(kind, live=True, limit=args.max_requests)
    before = len(rr.store)
    try:
        for label, corpus in (("filtered", build_corpus(pages)), ("unfiltered", build_corpus(pages, filtered=False))):
            run_questions(questions, corpus, rr, RankConfig(**RankRaw.base))
            print(f"{label}: {counted.requests} requests so far, {counted.passages} passages sent")
    finally:
        save_store(name, rr.store)
    print(f"cache: {before} -> {len(rr.store)} scores in {cache_path(name)}")


def repeat(kind: str, args) -> None:
    pages, questions = load_pages(), load_questions()
    corpus = build_corpus(pages)
    first = make_reranker(kind, live=False)
    fresh = make_reranker(kind, live=True, limit=args.max_requests)
    cached = first[0].store
    worst = 0.0
    n = 0
    for q in [q for q in questions if q.category == "answerable"][:5]:
        r = run_questions([q], corpus, CachingReranker(fresh[1], {}), RankConfig(**RankRaw.base))[q.id]
        for t in r.traces:
            p = next(p for p in corpus.passages if p.cid == t.cid)
            key = (fresh[2], q.question, hashlib.sha256(p.context().encode("utf-8")).hexdigest())
            if t.ce_logit is not None and key in cached:
                worst = max(worst, abs(t.ce_logit - cached[key])); n += 1
    print(f"compared {n} scores over 5 questions; largest absolute difference {worst:.6f} ({fresh[1].requests} requests)")


def plan(args) -> None:
    pages, questions = load_pages(), load_questions()
    filt, raw = build_corpus(pages), build_corpus(pages, filtered=False)
    extra = {p.cid for p in raw.passages} - {p.cid for p in filt.passages}
    print(f"questions: {len(questions)}; pages: {len(pages)}; passages: {len(filt.passages)} filtered, {len(raw.passages)} unfiltered "
          f"({len(extra)} passages exist only in the unfiltered corpus)")
    n = len(questions)
    print(f"score  -r hosted: {n} requests for the filtered corpus (one per question, up to 200 passages each)"
          + (f", plus up to {n} more for the unfiltered one (it differs)" if extra else ", and none for the unfiltered one (its passages are identical, so every score is cached)"))
    print("score  -r local : no requests; needs fastembed installed (dev dependency, downloads a model once)")
    print("repeat -r hosted: 5 requests.  report / bm25: no requests.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["plan", "bm25", "score", "report", "repeat"])
    ap.add_argument("-r", "--reranker", default="lexical", choices=["lexical", "hosted", "local"])
    ap.add_argument("--go", action="store_true", help="allow requests that cost something (hosted) or downloads (local)")
    ap.add_argument("--max-requests", type=int, default=100)
    a = ap.parse_args()
    if a.cmd in ("score", "repeat") and a.reranker != "lexical" and not a.go:
        print(f"{a.cmd} -r {a.reranker} would send requests; nothing sent. Add --go to run it.", file=sys.stderr)
        return 2
    {"plan": lambda: plan(a), "bm25": lambda: report("lexical", a) if False else bm25_only(), "score": lambda: score(a.reranker, a),
     "report": lambda: report(a.reranker, a), "repeat": lambda: repeat(a.reranker, a)}[a.cmd]()
    return 0


def bm25_only() -> None:
    pages, questions = load_pages(), load_questions()
    out = []
    for label, filtered in (("unfiltered pages", False), ("filtered pages", True)):
        c = build_corpus(pages, filtered=filtered)
        out.append(metrics_row(f"BM25 only, {label}", questions, {q.id: rank_by_bm25(q.question, c.passages, 12) for q in questions}, c))
    table(out, METRIC_HEADER)


if __name__ == "__main__":
    raise SystemExit(main())
