"""The gate: is the evidence strong enough to be worth an answer call? Decided by code, BEFORE any LLM is asked (I4).

A sub-question passes if the answerer will be shown
  * one passage at or above the reranker's STRONG logit, or
  * at least `min_passages` passages (default 3) at or above its WEAK logit, from at least `min_domains` (default 2) different
    sites. Copies of one page on other sites were removed by dedupe and do not count as corroboration.

Thresholds belong to ONE reranker (logits from different models are not comparable) and come from Phase E. A reranker whose
logits do not separate answerable from unanswerable questions gets no thresholds: it may still rank, but gate() then refuses to
run instead of guessing, so nothing passes or fails by an uncalibrated number (I8).

The gate is only the first filter; the answer's own verdict and the verifier catch what it lets through. When in doubt prefer
passing a borderline case over discarding a real answer.

Two ways to read a logit (`Thresholds.relative`):
  * absolute: the logit itself is compared with `strong` / `weak` (a reranker whose scale means the same for every query).
  * margin: logit minus the MEDIAN logit of every candidate scored for this sub-question. The hosted Nemotron reranker puts
    almost every score between -4.2 and -0.6 whatever the query, so the raw best logit separated answerable from unanswerable
    poorly (AUC 0.80, 50 golden questions) while "how far the best passage stands out" separated them well (0.93 tune, 0.89
    held-out; unchanged when only 30 candidates were scored). With fewer than `min_scored` scored candidates their own median
    means little, so the reranker's measured background median (`fallback_median`) is used instead.

Calibrated thresholds live in `CALIBRATED`, keyed by reranker name; `thresholds_for()` returns None for any other reranker, and
gate() then raises.
"""
import statistics
from dataclasses import dataclass

from research_assistant.web.rank import RankResult


class GateNotCalibrated(Exception):
    """gate() was called without thresholds. Phase E fits them; until then this reranker may rank but not gate."""


@dataclass(frozen=True)
class Thresholds:
    strong: float
    weak: float
    min_passages: int = 3
    min_domains: int = 2
    relative: bool = False                 # compare logit - median of the scored candidates, not the logit
    min_scored: int = 30                   # margin mode: fewer scored candidates than this -> use fallback_median as the median
    fallback_median: float | None = None   # margin mode: the reranker's typical median logit, measured in Phase E

    def __post_init__(self):
        if self.weak > self.strong:
            raise ValueError("weak must not be above strong")
        if self.min_passages < 1 or self.min_domains < 1:
            raise ValueError("min_passages and min_domains must be at least 1")
        if self.relative and (self.fallback_median is None or self.min_scored < 1):
            raise ValueError("margin mode needs fallback_median and a min_scored of at least 1")


# Phase E, 2026-12-02, 50 golden questions (tests/fixtures/golden.jsonl), fitted on the tune half only. Rule (blueprint): pass as
# many answerable questions as possible while at most 20% of the unanswerable + off-topic ones pass. Tune: answerable 94%,
# false premise 100%, unanswerable pooled 14%. Held-out: answerable 94%, false premise 100%, off-topic 0%, on-topic unanswerable
# 80% -> the gate stops off-topic searches but NOT questions whose page is right and whose detail is missing; that is left to the
# answerer's `insufficient` verdict and the verifier (Phase F). weak = strong: no looser weak threshold helped, and corroboration
# across domains could not be tested (one site per topic). fallback_median = median of all 10,272 hosted scores observed.
CALIBRATED: dict[str, Thresholds] = {
    "nvidia/nemotron-3.5-rerank-8b": Thresholds(strong=1.30, weak=1.30, relative=True, min_scored=30, fallback_median=-3.88),
}


def thresholds_for(reranker_name: str) -> Thresholds | None:
    return CALIBRATED.get(reranker_name)


@dataclass(frozen=True)
class GateResult:
    passed: bool
    basis: str | None          # "strong" | "corroborated" when passed
    reason: str | None         # when not passed: no_results | all_blocked | nothing_relevant
    best_logit: float | None   # best reranker score of any candidate, for the report (it may belong to a passage that was not selected)
    margin: float | None = None    # margin mode: best SELECTED logit minus the baseline
    baseline: float | None = None  # margin mode: the median the logits were compared against


def gate(result: RankResult, thresholds: Thresholds | None, *, hits: int, docs: int) -> GateResult:
    """`hits`: search results found for this sub-question; `docs`: how many of them yielded a usable document. They only
    decide the WORDING of a failure (nothing found, everything blocked, or found but not relevant)."""
    if thresholds is None:
        raise GateNotCalibrated("this reranker has no fitted thresholds, so it cannot gate (run the Phase E evaluation)")
    scored = [t.ce_logit for t in result.traces if t.ce_logit is not None]
    best = max(scored) if scored else None
    baseline = None
    if thresholds.relative:
        baseline = statistics.median(scored) if len(scored) >= thresholds.min_scored else thresholds.fallback_median
    shift = baseline if baseline is not None else 0.0
    logits = [(t.ce_logit - shift, t.domain) for t in result.selected if t.ce_logit is not None]
    margin = max((lg for lg, _ in logits), default=None) if thresholds.relative else None
    if any(lg >= thresholds.strong for lg, _ in logits):
        return GateResult(True, "strong", None, best, margin, baseline)
    weak = [(lg, d) for lg, d in logits if lg >= thresholds.weak]
    if len(weak) >= thresholds.min_passages and len({d for _, d in weak}) >= thresholds.min_domains:
        return GateResult(True, "corroborated", None, best, margin, baseline)
    reason = "no_results" if hits <= 0 else "all_blocked" if docs <= 0 else "nothing_relevant"
    return GateResult(False, None, reason, best, margin, baseline)
