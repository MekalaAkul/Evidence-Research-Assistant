"""Phase E support: the golden set, the saved corpus it points into, and the metrics that grade a ranking against it.

The golden set (`tests/fixtures/golden.jsonl`) was written and labelled BEFORE any ranker saw it: every answerable question names
the exact sentence that answers it (a quote, not a passage id, so it survives a change of chunking) and the page it is in.
`evidence_sets()` turns a quote into the passages that overlap it. Categories:

  answerable     a page states the answer (the quote)
  unanswerable   on topic, but no page states it (checked by keyword search over the whole corpus)
  off_topic      nothing in the corpus is about it
  false_premise  the question assumes something a page contradicts; the contradicting sentence is the evidence and the gate SHOULD
                 pass (the answer is then a cited correction), so it is reported apart from the unanswerable ones

Every question is ranked against ALL passages of ALL pages, as in a real run. The pages are US government works (public domain).
"""
import gzip
import json
import math
from dataclasses import replace, dataclass
from datetime import date
from pathlib import Path
from unittest import mock

from research_assistant.web import extract
from research_assistant.web.bm25 import BM25
from research_assistant.web.chunk import Passage, chunk_document
from research_assistant.web.extract import ExtractedDoc, extract_document
from research_assistant.web.fetch import FetchResult
from research_assistant.web.rank import RankConfig, RankResult, rank_passages
from research_assistant.web.sources import SourceInfo, classify
from research_assistant.web.sufficiency import Thresholds, gate
from research_assistant.web.urls import canonical_url, registrable_domain
from urllib.parse import urlsplit

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
GOLDEN_DIR = FIXTURES / "golden_pages"
QUESTIONS_PATH = FIXTURES / "golden.jsonl"
EVIDENCE_CATEGORIES = ("answerable", "false_premise")


@dataclass(frozen=True)
class Page:
    id: str
    url: str
    title: str | None
    text: str                  # the extracted text the labels point into
    quality: float
    licence: str
    retrieved_at: str
    text_sha256: str
    html_path: Path
    charset: str | None


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    category: str
    split: str                 # tune | heldout
    time_sensitive: bool
    evidence: tuple[tuple[str, str], ...]     # (page id, exact quote)


@dataclass
class Corpus:
    pages: dict[str, Page]
    passages: list[Passage]
    sources: dict[str, SourceInfo]
    texts: dict[str, str]      # the text the passages slice, per page (differs from Page.text when extraction was changed)


def load_pages(directory: Path = GOLDEN_DIR) -> dict[str, Page]:
    out = {}
    for m in json.loads((directory / "pages.json").read_text(encoding="utf-8")):
        out[m["id"]] = Page(m["id"], m["url"], m["title"], (directory / f"{m['id']}.md").read_text(encoding="utf-8"), m["extraction_quality"],
                            m["licence"], m["retrieved_at"], m["text_sha256"], directory / "html" / f"{m['id']}.html.gz", m.get("charset"))
    return out


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    return [Question(r["id"], r["question"], r["category"], r["split"], r["time_sensitive"],
                     tuple((e["page"], e["quote"]) for e in r["evidence"]))
            for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r]


def _doc_for(page: Page, text: str, quality: float) -> ExtractedDoc:
    import hashlib
    return ExtractedDoc(page.url, text, page.title, None, None, None, "direct_html", quality, (), (), None,
                        hashlib.sha256(text.encode("utf-8")).hexdigest(), ())


def build_corpus(pages: dict[str, Page], *, filtered: bool = True, reextract: bool = False) -> Corpus:
    """Passages for every page. `filtered=True` uses the saved text unless `reextract` (to check the extractor still agrees).
    `filtered=False` re-extracts from the saved HTML with section and bibliography dropping switched OFF (the ablation)."""
    passages: list[Passage] = []
    texts: dict[str, str] = {}
    sources: dict[str, SourceInfo] = {}
    for pid, pg in pages.items():
        if filtered and not reextract:
            text, quality = pg.text, pg.quality
        else:
            fetched = FetchResult(pg.url, pg.url, "html", gzip.decompress(pg.html_path.read_bytes()), "text/html", pg.charset, 200, (), 0.0)
            if filtered:
                doc = extract_document(fetched, None)
            else:
                with mock.patch.object(extract, "_drop_sections", lambda t: (t, [])), \
                        mock.patch.object(extract, "_drop_bibliography", lambda t: (t, [])):
                    doc = extract_document(fetched, None)
            if not isinstance(doc, ExtractedDoc):
                raise RuntimeError(f"{pid}: re-extraction failed: {doc.reason}")
            text, quality = doc.text, doc.quality
        texts[pid] = text
        passages += chunk_document(_doc_for(pg, text, quality), canonical_url(pg.url), pid)
        domain = registrable_domain(urlsplit(pg.url).hostname or "")
        sources[pid] = SourceInfo(pid, domain, classify(domain), quality)
    return Corpus(pages, passages, sources, texts)


def evidence_sets(q: Question, corpus: Corpus) -> list[frozenset[str]]:
    """One set per quote: the ids of the passages that overlap it. An empty set means the quote was not found (never guessed at)."""
    out = []
    for page, quote in q.evidence:
        i = corpus.texts.get(page, "").find(quote)
        if i < 0:
            out.append(frozenset())
            continue
        j = i + len(quote)
        out.append(frozenset(p.cid for p in corpus.passages if p.source_id == page and p.start < j and p.end > i))
    return out


# ---------------------------------------------------------------------------------------------------- metrics
def recall_at_k(ranked: list[str], sets: list[frozenset[str]], k: int) -> float | None:
    """Fraction of the quotes whose answer-bearing passages include one of the first k. None when there is nothing to find."""
    if not sets:
        return None
    top = set(ranked[:k])
    return sum(bool(s & top) for s in sets) / len(sets)


def reciprocal_rank(ranked: list[str], sets: list[frozenset[str]]) -> float | None:
    if not sets:
        return None
    rel = frozenset().union(*sets)
    return next((1 / i for i, c in enumerate(ranked, 1) if c in rel), 0.0)


def ndcg_at_k(ranked: list[str], sets: list[frozenset[str]], k: int) -> float | None:
    """Binary gains: a passage is relevant if it overlaps any quote. The ideal ranking puts min(#relevant, k) of them first."""
    if not sets:
        return None
    rel = frozenset().union(*sets)
    if not rel:
        return 0.0
    dcg = sum(1 / math.log2(i + 1) for i, c in enumerate(ranked[:k], 1) if c in rel)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / ideal


def auc(positive: list[float], negative: list[float]) -> float | None:
    """Chance that a random positive scores above a random negative (ties count half). 0.5 means no separation."""
    if not positive or not negative:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def rank_by_bm25(query: str, passages: list[Passage], k: int) -> list[str]:
    scores = BM25([p.context() for p in passages]).scores(query)
    return [passages[i].cid for i in sorted(range(len(passages)), key=lambda i: (-scores[i], passages[i].cid))[:k]]


def run_questions(questions: list[Question], corpus: Corpus, reranker, config: RankConfig, *, deadline: float | None = None) -> dict[str, RankResult]:
    return {q.id: rank_passages(q.question, corpus.passages, corpus.sources, reranker, config, time_sensitive=q.time_sensitive,
                                today=date(2026, 12, 1), deadline=deadline) for q in questions}


def summarize(questions: list[Question], ranked: dict[str, list[str]], corpus: Corpus, *, split: str | None = None, k: int = 12) -> dict:
    """Mean recall, nDCG and MRR over the questions that carry evidence (optionally one split). `all_quotes_found`: the share of
    those questions whose every quote has a passage in the first k."""
    rec, ndcg, mrr, full = [], [], [], []
    for q in questions:
        if not q.evidence or (split and q.split != split):
            continue
        sets = evidence_sets(q, corpus)
        r = recall_at_k(ranked[q.id], sets, k)
        rec.append(r)
        ndcg.append(ndcg_at_k(ranked[q.id], sets, k))
        mrr.append(reciprocal_rank(ranked[q.id], sets))
        full.append(r == 1.0)
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    return {"questions": len(rec), f"recall@{k}": mean(rec), f"ndcg@{k}": mean(ndcg), "mrr": mean(mrr), "all_quotes_found": mean(full)}


def gate_sweep(questions: list[Question], runs: dict[str, RankResult], grid: list[tuple[float, float]],
               base: Thresholds | None = None) -> list[dict]:
    """For each (strong, weak) pair: the share of each category the gate would pass. `unanswerable_wrongly_passed` pools the
    on-topic unanswerable and the off-topic questions: those are the ones that must NOT reach an answer call. `base` supplies
    every other setting (margin mode, min_scored, fallback_median); without it the logits are read as absolute."""
    rows = []
    for strong, weak in grid:
        th = replace(base, strong=strong, weak=weak) if base is not None else Thresholds(strong, weak)
        passed = {q.id: gate(runs[q.id], th, hits=1, docs=1).passed for q in questions}

        def rate(*cats):
            ids = [q.id for q in questions if q.category in cats]
            return sum(passed[i] for i in ids) / len(ids) if ids else None
        rows.append({"strong": strong, "weak": weak, "answerable_passed": rate("answerable"), "unanswerable_passed": rate("unanswerable"),
                     "off_topic_passed": rate("off_topic"), "false_premise_passed": rate("false_premise"),
                     "unanswerable_wrongly_passed": rate("unanswerable", "off_topic")})
    return rows
