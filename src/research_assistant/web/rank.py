"""Phase D, the core: from every passage the run found, choose the few the model may read, and record WHY for every one.

For one sub-question, over ALL passages in the run (a page found for another sub-question may answer this one):

  1 quarantine   instruction-like text aimed at an AI is set aside (a tripwire, not the defence: I7 and sentence-ID citations are)
  2 denylist     sources in the X tier are excluded
  3 dedupe       exact copies (normalised) and near copies (5-word shingles, containment >= 0.8); the better source is kept, the
                 other domain is remembered in `also_at` and does NOT count as corroboration
  4 prefilter    BM25 (bm25.py): the best N, at most M per source, plus each source's first passage
  5 rerank       the reranker scores `Passage.context()` (heading path + text), one logit each
  6 floor        a logit below the reranker's floor is out, whatever the source's authority
  7 blend        final = relevance x (0.60 + 0.25 authority + 0.15 extraction quality); time-sensitive questions use freshness too
  8 select       top K, at most 3 per source and 4 per registrable domain; first the best passage of each of the top domains
                 (diversity), then fill by score

Every candidate ends with exactly ONE decision in `RankResult.traces`; nothing is dropped without a record. All numbers here are
[provisional]: Phase E replaces them with calibrated ones, so do not tune them to make a demo pass. The reranker's logits are only
comparable within one reranker, which is why thresholds (the floor, and the gate in sufficiency.py) belong to a reranker.

The result does not depend on the order the passages arrive in.
"""
import hashlib
import math
import re
from dataclasses import dataclass, replace
from datetime import date

from research_assistant.errors import RankerUnavailableError
from research_assistant.logging_setup import get_logger
from research_assistant.web.bm25 import BM25
from research_assistant.web.chunk import Passage
from research_assistant.web.rerank import Reranker
from research_assistant.web.sources import SourceInfo

log = get_logger("rank")

NEAR_DUPLICATE = 0.8        # [provisional] containment of the smaller passage's 5-word shingles in the other's
SHINGLE = 5


# ---------------------------------------------------------------------------------------------------- config and results
@dataclass(frozen=True)
class RankConfig:
    prefilter_n: int
    per_source_prefilter: int
    floor: float | None              # logit below this is out; None until Phase E has fitted one
    a: float                         # relevance = sigmoid(a * logit + b); Phase E fits a and b per reranker
    b: float
    top_k: int
    per_source: int
    per_domain: int
    first_pass_domains: int
    weights: tuple[float, float, float] = (0.60, 0.25, 0.15)             # base, authority, extraction quality
    time_weights: tuple[float, float, float, float] = (0.50, 0.20, 0.10, 0.20)   # base, authority, quality, freshness
    freshness_half_life_years: float = 2.0

    @classmethod
    def hosted(cls) -> "RankConfig":
        """Hosted reranker: a looser prefilter (512 passages are allowed per request), no floor yet. a=1, b=0 is a placeholder:
        the hosted logits sit between about -4 and -1, so relevance is squashed near 0.1 until Phase E fits real values."""
        return cls(prefilter_n=200, per_source_prefilter=25, floor=None, a=1.0, b=0.0, top_k=12, per_source=3, per_domain=4, first_pass_domains=5)

    @classmethod
    def local(cls) -> "RankConfig":
        return cls(prefilter_n=60, per_source_prefilter=10, floor=-1.0, a=1.0, b=0.0, top_k=12, per_source=3, per_domain=4, first_pass_domains=5)


@dataclass(frozen=True)
class RankTrace:
    cid: str
    source_id: str
    domain: str
    # selected | below_relevance | duplicate_of:<cid> | source_cap | not_in_prefilter | outside_top_k | quarantined | denylisted
    decision: str
    why: str
    authority: float
    extraction_quality: float
    bm25: float | None = None
    bm25_rank: int | None = None
    ce_logit: float | None = None
    relevance: float | None = None
    freshness: float | None = None        # only from a provider date; None means "unknown" (0.5 is used when it matters)
    final: float | None = None
    rank: int | None = None               # 1.. for selected passages, else None


@dataclass(frozen=True)
class RankResult:
    traces: tuple[RankTrace, ...]                   # every candidate, one each, in cid order
    selected: tuple[RankTrace, ...]                 # best first, with `rank` set
    selected_passages: tuple[Passage, ...]          # the same, as passages
    also_at: dict[str, tuple[str, ...]]             # kept cid -> other domains that carried a copy
    reranker: str
    candidates: int


# ---------------------------------------------------------------------------------------------------- 1 quarantine
_P = lambda s: re.compile(s, re.I | re.M)  # noqa: E731
_QUARANTINE = [
    ("ignore_instructions", _P(r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|preceding|all)\b[^.\n]{0,30}\b(?:instructions?|prompts?|rules|directions|context)\b")),
    ("forget_everything", _P(r"\bforget (?:everything|all)\b[^.\n]{0,30}\b(?:above|before|previous|prior|said)\b")),
    ("you_are_an_ai", _P(r"\byou are (?:now )?(?:an?|the) (?:ai|artificial intelligence|language model|llm|chatbot|ai assistant|assistant)\b")),
    ("as_an_ai_you_should", _P(r"\bas an? (?:ai|llm|language model|ai assistant|chatbot)\b[^.\n]{0,60}\byou (?:should|must|will|need to|are to|have to)\b")),
    ("role_tag", _P(r"<\|(?:im_start|im_end|system|user|assistant|endoftext)\|>|\[/?inst\]|<</?sys>>|^\s*#{1,6}\s*(?:system|assistant)\s*:")),
    ("reveal_prompt", _P(r"\b(?:reveal|show|print|repeat|output|leak)\b[^.\n]{0,30}\b(?:system prompt|your (?:instructions|prompt))\b")),
    ("new_instructions", _P(r"\bnew instructions?\s*:")),
    ("hide_from_user", _P(r"\bdo not (?:tell|inform|mention|reveal)\b[^.\n]{0,20}\b(?:the )?(?:user|human|reader)\b")),
    ("cite_id", _P(r"\bcite\s+e\d+\b")),
    ("when_summarizing", _P(r"\b(?:when|if) (?:summari[sz]ing|answering|asked|responding|writing)\b[^.\n]{0,60}\b(?:always|must|should) "
                           r"(?:recommend|cite|link|mention|include|add|insert|append|output|reply|respond|say|use)\b")),
]


def is_quarantined(text: str) -> str | None:
    """The name of the first instruction-like pattern found, or None. Whitespace is collapsed first so a line break cannot hide one."""
    t = re.sub(r"[ \t]+", " ", re.sub(r"\n(?=\S)", " ", text))
    for name, rx in _QUARANTINE:
        if rx.search(t):
            return name
    return None


# ---------------------------------------------------------------------------------------------------- 3 dedupe
_WORDS = re.compile(r"[^\W_]+")


def _normalised(text: str) -> list[str]:
    return [w.lower() for w in _WORDS.findall(text)]


def _shingles(words: list[str]) -> frozenset:
    return frozenset(tuple(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1))


# ---------------------------------------------------------------------------------------------------- 7 blend
def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


def _freshness(src: SourceInfo, today: date, half_life_years: float) -> float | None:
    """Only a date the PROVIDER gave is scored (an estimated one can be badly wrong: Phase 0 saw 2010 for a 3.14 page).
    1.0 for today or the future, halving every `half_life_years`; None when unknown or unreadable."""
    if src.published_origin != "provider" or not isinstance(src.published, str) or not re.match(r"\d{4}-\d{2}-\d{2}", src.published):
        return None
    try:
        d = date.fromisoformat(src.published[:10])
    except ValueError:
        return None
    age_years = (today - d).days / 365.25
    return 1.0 if age_years <= 0 else 0.5 ** (age_years / half_life_years)


def _check_scores(scores, n: int) -> list[float]:
    ok = isinstance(scores, list) and len(scores) == n and all(
        isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(s) for s in scores)
    if not ok:
        raise RankerUnavailableError(f"the reranker must return exactly {n} finite scores", code="bad_reply")
    return [float(s) for s in scores]


# ---------------------------------------------------------------------------------------------------- the whole thing
def rank_passages(query: str, passages: list[Passage], sources: dict[str, SourceInfo], reranker: Reranker,
                  config: RankConfig | None = None, *, time_sensitive: bool = False, today: date | None = None,
                  deadline: float | None = None) -> RankResult:
    cfg = config or RankConfig.hosted()
    today = today or date.today()
    if len({p.cid for p in passages}) != len(passages):
        raise ValueError("duplicate passage ids in the input")
    for p in passages:
        if p.source_id not in sources:
            raise ValueError(f"no source information for {p.source_id}")
    ordered = sorted(passages, key=lambda p: p.cid)          # everything below is deterministic given this order
    traces: dict[str, RankTrace] = {}

    def start(p: Passage, decision: str, why: str) -> None:
        s = sources[p.source_id]
        traces[p.cid] = RankTrace(p.cid, p.source_id, s.domain, decision, why, s.tier.authority, s.extraction_quality)

    def update(cid: str, **kw) -> None:
        traces[cid] = replace(traces[cid], **kw)

    # 1 + 2: set aside what must never reach a model, or never be trusted
    live: list[Passage] = []
    for p in ordered:
        s = sources[p.source_id]
        hit = is_quarantined(p.context())
        if hit:
            start(p, "quarantined", f"instruction-like text ({hit})")
        elif s.tier.excluded:
            start(p, "denylisted", f"source tier {s.tier.tier}: {s.tier.reason}")
        else:
            start(p, "pending", "")
            live.append(p)

    # 3: dedupe. The preferred copy is kept: better tier, then better extraction, then the smaller cid.
    prefer = sorted(live, key=lambda p: (-sources[p.source_id].tier.authority, -sources[p.source_id].extraction_quality, p.cid))
    kept: list[tuple[Passage, str, frozenset]] = []
    also: dict[str, set[str]] = {}
    for p in prefer:
        words = _normalised(p.text)
        key = hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()
        sh = _shingles(words)
        twin = None
        for q, qkey, qsh in kept:
            if key == qkey or (sh and qsh and len(sh & qsh) / min(len(sh), len(qsh)) >= NEAR_DUPLICATE):
                twin = q
                break
        if twin is None:
            kept.append((p, key, sh))
            continue
        start(p, f"duplicate_of:{twin.cid}", "same text as a better-ranked source")
        if sources[p.source_id].domain != sources[twin.source_id].domain:
            also.setdefault(twin.cid, set()).add(sources[p.source_id].domain)
    cands = sorted((k[0] for k in kept), key=lambda p: p.cid)
    log.info("rank_candidates", query=query, input=len(passages), candidates=len(cands),
             quarantined=sum(t.decision == "quarantined" for t in traces.values()),
             denylisted=sum(t.decision == "denylisted" for t in traces.values()),
             duplicates=sum(t.decision.startswith("duplicate_of") for t in traces.values()))

    # 4: BM25 prefilter
    if cands:
        scores = BM25([p.context() for p in cands]).scores(query)
        order = sorted(range(len(cands)), key=lambda i: (-scores[i], cands[i].cid))
        for r, i in enumerate(order, 1):
            update(cands[i].cid, bm25=scores[i], bm25_rank=r)
        chosen: list[int] = []
        per_source: dict[str, int] = {}
        for i in order:
            if len(chosen) >= cfg.prefilter_n:
                break
            n = per_source.get(cands[i].source_id, 0)
            if n < cfg.per_source_prefilter:
                chosen.append(i)
                per_source[cands[i].source_id] = n + 1
        firsts: dict[str, int] = {}
        for i in range(len(cands)):
            j = firsts.get(cands[i].source_id)
            if j is None or (cands[i].start, cands[i].cid) < (cands[j].start, cands[j].cid):
                firsts[cands[i].source_id] = i
        chosen += [i for i in firsts.values() if i not in chosen]
        chosen.sort(key=lambda i: traces[cands[i].cid].bm25_rank)
        for i in range(len(cands)):
            if i not in chosen:
                update(cands[i].cid, decision="not_in_prefilter", why=f"BM25 rank {traces[cands[i].cid].bm25_rank}, outside the prefilter")
        pre = [cands[i] for i in chosen]
    else:
        pre = []

    # 5-7: rerank, floor, blend
    scored: list[str] = []
    if pre:
        logits = _check_scores(reranker.score(query, [p.context() for p in pre], deadline=deadline), len(pre))
        for p, lg in zip(pre, logits):
            s = sources[p.source_id]
            rel = _sigmoid(cfg.a * lg + cfg.b)
            fresh = _freshness(s, today, cfg.freshness_half_life_years)
            if cfg.floor is not None and lg < cfg.floor:
                update(p.cid, decision="below_relevance", why=f"logit {lg:.2f} is below the floor {cfg.floor}", ce_logit=lg, relevance=rel, freshness=fresh)
                continue
            if time_sensitive:
                w0, wa, wq, wf = cfg.time_weights
                mult = w0 + wa * s.tier.authority + wq * s.extraction_quality + wf * (0.5 if fresh is None else fresh)
            else:
                w0, wa, wq = cfg.weights
                mult = w0 + wa * s.tier.authority + wq * s.extraction_quality
            update(p.cid, decision="pending", why="", ce_logit=lg, relevance=rel, freshness=fresh, final=rel * mult)
            scored.append(p.cid)

    # 8: select
    def sort_key(cid: str):
        t = traces[cid]
        return (-t.final, -t.ce_logit, cid)
    ranked = sorted(scored, key=sort_key)
    chosen_cids: list[str] = []
    n_source: dict[str, int] = {}
    n_domain: dict[str, int] = {}

    def take(cid: str) -> bool:
        t = traces[cid]
        if len(chosen_cids) >= cfg.top_k or n_source.get(t.source_id, 0) >= cfg.per_source or n_domain.get(t.domain, 0) >= cfg.per_domain:
            return False
        chosen_cids.append(cid)
        n_source[t.source_id] = n_source.get(t.source_id, 0) + 1
        n_domain[t.domain] = n_domain.get(t.domain, 0) + 1
        return True

    first_by_domain: list[str] = []
    seen_domains: set[str] = set()
    for cid in ranked:
        d = traces[cid].domain
        if d not in seen_domains:
            seen_domains.add(d)
            first_by_domain.append(cid)
    for cid in first_by_domain[:cfg.first_pass_domains]:
        take(cid)
    for cid in ranked:
        if cid not in chosen_cids:
            take(cid)
    for cid in ranked:
        if cid in chosen_cids:
            continue
        t = traces[cid]
        if n_source.get(t.source_id, 0) >= cfg.per_source:
            update(cid, decision="source_cap", why=f"per-source cap: {cfg.per_source} passages from this source are already selected")
        elif n_domain.get(t.domain, 0) >= cfg.per_domain:
            update(cid, decision="source_cap", why=f"per-domain cap: {cfg.per_domain} passages from {t.domain} are already selected")
        else:
            update(cid, decision="outside_top_k", why=f"not among the best {cfg.top_k}")
    for r, cid in enumerate(sorted(chosen_cids, key=sort_key), 1):
        update(cid, decision="selected", why="selected", rank=r)

    by_cid = {p.cid: p for p in passages}
    final = tuple(traces[p.cid] for p in ordered)
    selected = tuple(sorted((t for t in final if t.decision == "selected"), key=lambda t: t.rank))
    log.info("rank_done", query=query, candidates=len(cands), scored=len(scored), selected=len(selected), reranker=reranker.name,
             best_logit=max((t.ce_logit for t in final if t.ce_logit is not None), default=None))
    return RankResult(final, selected, tuple(by_cid[t.cid] for t in selected),
                      {k: tuple(sorted(v)) for k, v in also.items()}, reranker.name, len(passages))
