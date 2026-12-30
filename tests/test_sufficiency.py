import pytest

from research_assistant.web.rank import RankResult, RankTrace
from research_assistant.web.sufficiency import GateNotCalibrated, Thresholds, gate, thresholds_for

TH = Thresholds(strong=1.0, weak=0.0)


def tr(logit, domain="a.example", cid=None, decision="selected"):
    return RankTrace(cid=cid or f"c-{logit}-{domain}", source_id="S1", domain=domain, decision=decision, why="", bm25=1.0, bm25_rank=1,
                     ce_logit=logit, relevance=0.5, authority=0.5, freshness=None, extraction_quality=1.0, final=0.5, rank=1)


def res(*traces, extra=()):
    sel = tuple(t for t in traces if t.decision == "selected")
    return RankResult(tuple(traces) + tuple(extra), sel, (), {}, "fake", len(traces))


def test_one_strong_passage_is_enough():
    g = gate(res(tr(1.5)), TH, hits=5, docs=3)
    assert g.passed and g.basis == "strong" and g.best_logit == 1.5 and g.reason is None


def test_three_weak_passages_from_two_domains_corroborate():
    g = gate(res(tr(0.4, "a.example", "c1"), tr(0.2, "a.example", "c2"), tr(0.1, "b.example", "c3")), TH, hits=5, docs=3)
    assert g.passed and g.basis == "corroborated"


def test_three_weak_passages_from_one_domain_do_not():
    g = gate(res(tr(0.4, "a.example", "c1"), tr(0.2, "a.example", "c2"), tr(0.1, "a.example", "c3")), TH, hits=5, docs=3)
    assert not g.passed and g.reason == "nothing_relevant" and g.basis is None


def test_two_weak_passages_are_not_enough():
    assert not gate(res(tr(0.4, "a.example", "c1"), tr(0.2, "b.example", "c2")), TH, hits=5, docs=3).passed


def test_weak_means_at_or_above_the_weak_threshold():
    assert gate(res(tr(0.0, "a.example", "c1"), tr(0.0, "b.example", "c2"), tr(0.0, "b.example", "c3")), TH, hits=1, docs=1).passed
    assert not gate(res(tr(-0.01, "a.example", "c1"), tr(-0.01, "b.example", "c2"), tr(-0.01, "b.example", "c3")), TH, hits=1, docs=1).passed


def test_strong_means_at_or_above_the_strong_threshold():
    assert gate(res(tr(1.0)), TH, hits=1, docs=1).passed
    assert not gate(res(tr(0.99)), TH, hits=1, docs=1).passed


def test_the_gate_judges_what_the_answerer_will_see_not_rejected_candidates():
    below = tr(9.0, decision="below_relevance")
    g = gate(res(below, tr(0.5)), TH, hits=3, docs=2)
    assert not g.passed and g.best_logit == 9.0      # reported for diagnostics, but it cannot rescue the gate


def test_failure_reasons_say_where_the_evidence_ran_out():
    empty = res()
    assert gate(empty, TH, hits=0, docs=0).reason == "no_results"
    assert gate(empty, TH, hits=6, docs=0).reason == "all_blocked"
    assert gate(empty, TH, hits=6, docs=4).reason == "nothing_relevant"
    g = gate(empty, TH, hits=0, docs=0)
    assert not g.passed and g.best_logit is None


def test_a_reranker_without_calibrated_thresholds_may_rank_but_may_not_gate():
    with pytest.raises(GateNotCalibrated):
        gate(res(tr(5.0)), None, hits=1, docs=1)


def test_thresholds_are_validated():
    with pytest.raises(ValueError):
        Thresholds(strong=0.0, weak=1.0)           # weak above strong makes no sense
    with pytest.raises(ValueError):
        Thresholds(strong=1.0, weak=0.0, min_passages=0)


# ---- margin mode (Phase E): the hosted reranker's logits sit in a narrow band, so the gate asks how far the best passage stands
# ---- out from the median of everything that was scored for this sub-question, not how high its raw logit is.

REL = Thresholds(strong=1.0, weak=1.0, relative=True, min_scored=3, fallback_median=-4.0)


def background(*logits):
    return tuple(tr(lg, cid=f"c-bg-{i}", decision="not_selected") for i, lg in enumerate(logits))


def test_margin_mode_passes_a_passage_that_stands_out_from_the_median():
    g = gate(res(tr(-2.0), extra=background(-3.5, -3.2, -3.0, -3.1)), REL, hits=5, docs=3)
    assert g.passed and g.basis == "strong" and g.baseline == pytest.approx(-3.1) and g.margin == pytest.approx(1.1)


def test_margin_mode_fails_a_high_logit_that_does_not_stand_out():
    g = gate(res(tr(-1.0), extra=background(-1.5, -1.2, -1.4, -1.6)), REL, hits=5, docs=3)
    assert not g.passed and g.reason == "nothing_relevant" and g.margin == pytest.approx(-1.0 - -1.4)


def test_the_median_is_over_every_scored_candidate_not_only_the_selected_ones():
    sel = (tr(-2.0, cid="c-s1"), tr(-2.1, cid="c-s2", domain="b.example"))
    g = gate(res(*sel, extra=background(-4.0, -4.0, -4.0)), REL, hits=5, docs=3)
    assert g.baseline == pytest.approx(-4.0)
    unscored = RankTrace(cid="c-x", source_id="S9", domain="c.example", decision="not_in_prefilter", why="", bm25=0.0, bm25_rank=300,
                         ce_logit=None, relevance=None, authority=1.0, freshness=None, extraction_quality=1.0, final=None, rank=None)
    assert gate(res(*sel, extra=background(-4.0, -4.0, -4.0) + (unscored,)), REL, hits=5, docs=3).baseline == pytest.approx(-4.0)


def test_with_too_few_scored_candidates_the_measured_background_median_is_used():
    g = gate(res(tr(-2.9), extra=background(-2.95)), REL, hits=1, docs=1)        # 2 scored < min_scored 3: their own median means nothing
    assert g.baseline == pytest.approx(-4.0) and g.passed


def test_corroboration_in_margin_mode_uses_margins_too():
    th = Thresholds(strong=3.0, weak=1.0, relative=True, min_scored=3, fallback_median=-4.0)
    sel = (tr(-2.5, cid="c-1"), tr(-2.6, cid="c-2", domain="b.example"), tr(-2.7, cid="c-3"))
    assert gate(res(*sel, extra=background(-4.0, -4.0, -4.0, -4.0)), th, hits=5, docs=3).basis == "corroborated"
    assert not gate(res(*sel, extra=background(-3.0, -3.0, -3.0, -3.0)), th, hits=5, docs=3).passed


def test_margin_mode_needs_a_fallback_median():
    with pytest.raises(ValueError):
        Thresholds(strong=1.0, weak=1.0, relative=True)
    with pytest.raises(ValueError):
        Thresholds(strong=1.0, weak=1.0, relative=True, fallback_median=-4.0, min_scored=0)


def test_absolute_mode_reports_no_margin():
    g = gate(res(tr(1.5)), TH, hits=5, docs=3)
    assert g.margin is None and g.baseline is None


def test_only_the_hosted_reranker_has_calibrated_thresholds():
    th = thresholds_for("nvidia/nemotron-3.5-rerank-8b")
    assert th is not None and th.relative and th.strong == pytest.approx(1.30) and th.weak == th.strong
    assert th.fallback_median == pytest.approx(-3.88) and th.min_scored == 30
    assert thresholds_for("local/Xenova/ms-marco-MiniLM-L-6-v2") is None and thresholds_for("anything else") is None
    with pytest.raises(GateNotCalibrated):
        gate(res(tr(1.5)), thresholds_for("anything else"), hits=1, docs=1)
