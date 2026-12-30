"""The Phase E harness: the golden set is well formed, labels map to passages, the metrics are right. No network, no model."""
import json
import math

from dataclasses import replace

import pytest

from research_assistant.web.chunk import Passage
from research_assistant.web.evaluate import (
    GOLDEN_DIR, QUESTIONS_PATH, auc, build_corpus, evidence_sets, gate_sweep, load_pages, load_questions, ndcg_at_k, rank_by_bm25,
    recall_at_k, reciprocal_rank, run_questions, summarize)
from research_assistant.web.rank import RankConfig, RankResult, RankTrace

PAGES = load_pages()
QUESTIONS = load_questions()
CORPUS = build_corpus(PAGES)


# ---- the golden set itself --------------------------------------------------------------------------------------
def test_the_set_has_the_planned_shape():
    by = {}
    for q in QUESTIONS:
        by.setdefault(q.category, []).append(q)
    assert {k: len(v) for k, v in by.items()} == {"answerable": 34, "unanswerable": 10, "off_topic": 3, "false_premise": 3}
    assert len(QUESTIONS) >= 40
    assert len({q.id for q in QUESTIONS}) == len(QUESTIONS) and len({q.question for q in QUESTIONS}) == len(QUESTIONS)


def test_each_category_is_split_in_half_between_tuning_and_held_out():
    for cat in ("answerable", "unanswerable", "off_topic", "false_premise"):
        n = [sum(q.split == s for q in QUESTIONS if q.category == cat) for s in ("tune", "heldout")]
        assert abs(n[0] - n[1]) <= 1 and sum(n) == sum(q.category == cat for q in QUESTIONS)
    assert {q.split for q in QUESTIONS} == {"tune", "heldout"}


def test_only_questions_with_an_answer_or_a_contradiction_carry_evidence():
    for q in QUESTIONS:
        assert bool(q.evidence) == (q.category in ("answerable", "false_premise")), q.id


def test_every_quote_is_in_its_page_exactly_once_and_names_a_known_page():
    for q in QUESTIONS:
        for page, quote in q.evidence:
            assert page in PAGES, (q.id, page)
            assert PAGES[page].text.count(quote) == 1, (q.id, quote[:50])


def test_pages_are_what_the_manifest_says_and_each_has_a_licence():
    import hashlib
    for p in PAGES.values():
        assert hashlib.sha256(p.text.encode("utf-8")).hexdigest() == p.text_sha256
        assert p.licence and "public domain" in p.licence and p.retrieved_at and p.url.startswith("https://")
    assert len(PAGES) >= 20


def test_re_extracting_the_saved_html_gives_the_saved_text():
    """If an extractor upgrade changes the text, the labels would drift: this fails first."""
    again = build_corpus(PAGES, filtered=True, reextract=True)
    assert {k: v for k, v in again.texts.items()} == {k: v.text for k, v in PAGES.items()}


def test_switching_the_section_filter_off_really_keeps_the_reference_list(tmp_path):
    """The golden pages have no reference sections, so only a page that does can show the ablation switch works."""
    import gzip
    from research_assistant.web.evaluate import Page
    from web_fixtures import article_html
    html = tmp_path / "a.html.gz"
    html.write_bytes(gzip.compress(article_html().encode("utf-8")))
    page = Page("a", "https://example.org/delta", None, "", 1.0, "public domain", "2026-12-01T00:00:00Z", "", html, "utf-8")
    on, off = build_corpus({"a": page}, filtered=True, reextract=True).texts["a"], build_corpus({"a": page}, filtered=False).texts["a"]
    assert "References" not in on and "References" in off and len(off) > len(on)


def test_unfiltered_extraction_keeps_everything_filtered_extraction_keeps_and_every_quote_still_resolves():
    raw = build_corpus(PAGES, filtered=False)
    for pid, text in raw.texts.items():
        assert len(text) >= len(PAGES[pid].text)
    for q in QUESTIONS:
        for page, quote in q.evidence:
            assert raw.texts[page].count(quote) >= 1


# ---- passages and labels ------------------------------------------------------------------------------------------
def test_every_passage_is_an_exact_slice_of_its_page_text_and_cids_are_unique():
    for p in CORPUS.passages:
        assert CORPUS.texts[p.source_id][p.start:p.end] == p.text
    assert len({p.cid for p in CORPUS.passages}) == len(CORPUS.passages) > 100


def test_sources_carry_the_publisher_tier_and_quality():
    s = CORPUS.sources["mars"]
    assert s.domain == "nasa.gov" and s.tier.tier == "A" and s.extraction_quality == PAGES["mars"].quality
    assert s.published is None


def test_every_evidence_quote_lands_in_at_least_one_passage_and_only_that_pages_passages():
    for q in QUESTIONS:
        sets = evidence_sets(q, CORPUS)
        assert len(sets) == len(q.evidence)
        for (page, _), cids in zip(q.evidence, sets):
            assert cids and all(c.startswith("c-") for c in cids)
            assert {p.source_id for p in CORPUS.passages if p.cid in cids} == {page}


def test_evidence_sets_follow_span_overlap_not_text_equality():
    pg = Passage("c-1", "x", (), 10, 20, "0123456789")
    other = Passage("c-2", "x", (), 20, 30, "0123456789")
    from research_assistant.web.evaluate import Corpus, Question
    corpus = Corpus({}, [pg, other], {}, {"x": "." * 10 + "0123456789" + "abcdefghij"})
    q = Question("q", "?", "answerable", "tune", False, (("x", "89abc"),))
    assert evidence_sets(q, corpus) == [frozenset({"c-1", "c-2"})]               # the quote straddles the boundary
    q2 = Question("q", "?", "answerable", "tune", False, (("x", "012"),))
    assert evidence_sets(q2, corpus) == [frozenset({"c-1"})]
    q_end = Question("q", "?", "answerable", "tune", False, (("x", "56789"),))     # ends exactly where the first passage ends
    q_start = Question("q", "?", "answerable", "tune", False, (("x", "abcde"),))   # starts exactly where the second passage starts
    assert evidence_sets(q_end, corpus) == [frozenset({"c-1"})]
    assert evidence_sets(q_start, corpus) == [frozenset({"c-2"})]               # touching a passage's edge is not overlapping it
    q3 = Question("q", "?", "answerable", "tune", False, (("x", "not there"),))
    assert evidence_sets(q3, corpus) == [frozenset()]                            # unresolvable quotes are visible, never guessed


# ---- metrics --------------------------------------------------------------------------------------------------
def test_recall_counts_the_quotes_covered_in_the_top_k():
    sets = [frozenset({"a", "b"}), frozenset({"c"})]
    assert recall_at_k(["x", "a", "c"], sets, 3) == 1.0
    assert recall_at_k(["x", "a", "c"], sets, 2) == 0.5
    assert recall_at_k(["x", "y"], sets, 12) == 0.0
    assert recall_at_k(["a"], [], 3) is None                                      # nothing to find: not scored


def test_reciprocal_rank_is_one_over_the_first_relevant_position():
    sets = [frozenset({"a"}), frozenset({"b"})]
    assert reciprocal_rank(["x", "b", "a"], sets) == 0.5
    assert reciprocal_rank(["a"], sets) == 1.0
    assert reciprocal_rank(["x"], sets) == 0.0
    assert reciprocal_rank(["a"], []) is None


def test_ndcg_is_one_for_a_perfect_ranking_and_discounts_late_hits():
    sets = [frozenset({"a"}), frozenset({"b"})]
    assert ndcg_at_k(["a", "b", "x"], sets, 12) == pytest.approx(1.0)
    worse = ndcg_at_k(["x", "a", "b"], sets, 12)
    assert worse == pytest.approx((1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))
    assert ndcg_at_k(["x", "y"], sets, 12) == 0.0
    assert ndcg_at_k(["a"], [], 12) is None


def test_ndcg_ideal_is_capped_at_k_so_a_full_top_k_of_relevant_passages_scores_one():
    ids = [f"r{i}" for i in range(15)]
    assert ndcg_at_k(ids[:12], [frozenset(ids)], 12) == pytest.approx(1.0)


def test_ndcg_only_looks_at_the_first_k_and_never_exceeds_one():
    sets = [frozenset({"a", "b", "c"})]
    assert ndcg_at_k(["a", "b", "c"], sets, 12) <= 1.0
    assert ndcg_at_k(["x"] * 12 + ["a"], sets, 12) == 0.0


def test_auc_is_the_chance_a_positive_outscores_a_negative_with_ties_half():
    assert auc([3, 4], [1, 2]) == 1.0
    assert auc([1, 2], [3, 4]) == 0.0
    assert auc([1], [1]) == 0.5
    assert auc([2, 0], [1]) == 0.5
    assert auc([], [1]) is None and auc([1], []) is None


# ---- running the ranker over the golden set -------------------------------------------------------------------------
class Oracle:
    """Scores 10 for the passages the labels say are relevant to the question being asked, else 0."""
    name = "oracle"

    def __init__(self, relevant_texts):
        self.relevant = relevant_texts

    def score(self, query, texts, *, deadline=None):
        return [10.0 if t in self.relevant.get(query, ()) else 0.0 for t in texts]


def oracle_for(corpus):
    by_cid = {p.cid: p for p in corpus.passages}
    rel = {}
    for q in QUESTIONS:
        ids = set().union(*evidence_sets(q, corpus)) if q.evidence else set()
        rel[q.question] = {by_cid[c].context() for c in ids}
    return Oracle(rel)


def test_an_oracle_reranker_scores_perfectly_so_labels_passages_and_selection_agree():
    # No prefilter limit here: this test is about labels and selection agreeing. What the real prefilter loses is measured by the report
    # (a question sharing no word with its answer, h10, is scored 0 by BM25 and falls outside the top 200).
    runs = run_questions(QUESTIONS, CORPUS, oracle_for(CORPUS), replace(RankConfig.hosted(), prefilter_n=10_000, per_source_prefilter=10_000))
    ranked = {qid: [t.cid for t in r.selected] for qid, r in runs.items()}
    s = summarize(QUESTIONS, ranked, CORPUS)
    assert s["recall@12"] == pytest.approx(1.0) and s["mrr"] == pytest.approx(1.0) and s["ndcg@12"] > 0.99
    assert s["questions"] == 37                                                     # answerable + false premise carry evidence


def test_running_is_deterministic_and_calls_the_reranker_once_per_question():
    class Counting(Oracle):
        calls = 0

        def score(self, query, texts, *, deadline=None):
            Counting.calls += 1
            return super().score(query, texts)
    a = run_questions(QUESTIONS, CORPUS, Counting(oracle_for(CORPUS).relevant), RankConfig.hosted())
    assert Counting.calls == len(QUESTIONS)
    b = run_questions(QUESTIONS, CORPUS, oracle_for(CORPUS), RankConfig.hosted())
    assert a == b


def test_bm25_alone_ranks_a_lexical_match_first_and_is_deterministic():
    q = next(q for q in QUESTIONS if q.id == "a01")
    ids = rank_by_bm25(q.question, CORPUS.passages, 12)
    assert len(ids) == 12 and ids == rank_by_bm25(q.question, list(reversed(CORPUS.passages)), 12)
    assert any(c in set().union(*evidence_sets(q, CORPUS)) for c in ids)


def test_summaries_can_be_restricted_to_one_half():
    # No prefilter limit here: this test is about labels and selection agreeing. What the real prefilter loses is measured by the report
    # (a question sharing no word with its answer, h10, is scored 0 by BM25 and falls outside the top 200).
    runs = run_questions(QUESTIONS, CORPUS, oracle_for(CORPUS), replace(RankConfig.hosted(), prefilter_n=10_000, per_source_prefilter=10_000))
    ranked = {qid: [t.cid for t in r.selected] for qid, r in runs.items()}
    a, b = summarize(QUESTIONS, ranked, CORPUS, split="tune"), summarize(QUESTIONS, ranked, CORPUS, split="heldout")
    assert a["questions"] + b["questions"] == 37 and a["questions"] > 0 and b["questions"] > 0


# ---- the gate sweep ------------------------------------------------------------------------------------------------
def trace(logit, domain="a.example", cid=None):
    return RankTrace(cid=cid or f"c-{logit}-{domain}", source_id="S", domain=domain, decision="selected", why="", authority=1.0,
                     extraction_quality=1.0, ce_logit=logit, relevance=0.5, final=0.5, rank=1)


def result(*logits):
    ts = tuple(trace(lg, f"d{i}.example", f"c{i}") for i, lg in enumerate(logits))
    return RankResult(ts, ts, (), {}, "fake", len(ts))


def test_gate_sweep_counts_passes_per_category():
    qs = [q for q in QUESTIONS if q.id in ("a01", "a02", "u01", "u02", "o01", "f01")]
    runs = {"a01": result(5.0), "a02": result(0.5), "u01": result(2.0), "u02": result(-3.0), "o01": result(-8.0), "f01": result(4.0)}
    rows = gate_sweep(qs, runs, [(3.0, 1.0), (0.4, 0.0), (10.0, 10.0)])
    by = {(r["strong"], r["weak"]): r for r in rows}
    assert by[(3.0, 1.0)] == {"strong": 3.0, "weak": 1.0, "answerable_passed": 0.5, "unanswerable_passed": 0.0, "off_topic_passed": 0.0, "false_premise_passed": 1.0,
                              "unanswerable_wrongly_passed": 0.0}
    assert by[(0.4, 0.0)]["answerable_passed"] == 1.0 and by[(0.4, 0.0)]["unanswerable_wrongly_passed"] == pytest.approx(1 / 3)
    assert by[(10.0, 10.0)]["answerable_passed"] == 0.0


def test_gate_sweep_wrongly_passed_pools_on_topic_and_off_topic_unanswerables():
    qs = [q for q in QUESTIONS if q.id in ("u01", "u02", "o01", "o02")]
    runs = {"u01": result(9.0), "u02": result(-9.0), "o01": result(9.0), "o02": result(-9.0)}
    (row,) = gate_sweep(qs, runs, [(1.0, 0.0)])
    assert row["unanswerable_wrongly_passed"] == 0.5 and row["unanswerable_passed"] == 0.5 and row["off_topic_passed"] == 0.5


def test_the_golden_files_live_where_the_docs_say():
    assert QUESTIONS_PATH.name == "golden.jsonl" and GOLDEN_DIR.name == "golden_pages"
    first = json.loads(QUESTIONS_PATH.read_text().splitlines()[0])
    assert set(first) == {"id", "question", "category", "split", "time_sensitive", "evidence"}


def test_no_page_is_mostly_lost_in_chunking():
    """Real pages put prose in odd places (a single table row, for one). Passages together must cover most of every page."""
    by_page = {}
    for p in CORPUS.passages:
        by_page[p.source_id] = by_page.get(p.source_id, 0) + len(p.text)
    for pid, page in PAGES.items():
        assert by_page.get(pid, 0) >= 0.6 * len(page.text), (pid, by_page.get(pid, 0), len(page.text))
