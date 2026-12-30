"""Grounded answering: the model answers ONLY from the evidence, code checks every citation, a second model verifies.

  answer_question()  one call to the answerer (with the repair loop); `check_answer` is the grounding check the loop runs on
                     every schema-valid reply. After the repairs are spent, claims that still fail are REMOVED (I5) and kept
                     in `rejected` with the reason; if none survive the verdict becomes `insufficient`.
  verify_claims()    one call to the verifier (a different model) per sub-question, in a fresh conversation without the
                     answer's reasoning. Each claim is shown with its cited sentences and one neighbour each side. The reply
                     must label EXACTLY the claim IDs given. Only `supported` survives. If the verifier fails (after its own
                     retries and repairs) every claim is `unverified`: kept, confidence low, and the failure is disclosed (I8).
                     A PermanentError (bad key, unknown model) is not a verifier failure: it aborts, as everywhere else.
  confidence()       decided by code from the label and the cited sources, never by a model.

The grounding check is mechanical, not semantic:
  * every citation is a sentence ID (`E3.2`, not `E3`) that was SHOWN for this sub-question;
  * no URL, DOI, email address or markdown link in the claim text (I2: links are written by code);
  * every number in the claim appears in a cited sentence (thousands separators ignored, `12%` = `12 percent`, `1.80` = `1.8`;
    rounding is NOT a match). A number that is also in the question is not exempt. Citation markers (`^12`) do not count;
  * at least one content word of the claim (stemmed, stop words ignored) appears in the cited sentences.
Phase 0 saw both models write a correct claim whose year sat in the neighbouring, uncited sentence, so the number message names
the number and offers both fixes; a claim that fails ONLY that check after the repairs is rejected as `number_uncited`.
"""
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import Field, model_validator

from research_assistant import errors as E
from research_assistant.config import Settings
from research_assistant.logging_setup import get_logger
from research_assistant.prompts import load_prompt, wrap_untrusted
from research_assistant.schemas import Strict
from research_assistant.structured import StructuredOutputError, generate_structured
from research_assistant.web.bm25 import CITATION_MARKER, stem, tokenize
from research_assistant.web.evidence import Evidence, SENTENCE_ID, clean_line, render, sentence_index, with_neighbours

log = get_logger(__name__)

Verdict = Literal["answered", "partial", "insufficient"]
Label = Literal["supported", "partially_supported", "not_supported", "contradicted"]
MAX_CLAIMS = 8


# ---------------------------------------------------------------------------------------------------- what the models return
class GroundedClaim(Strict):
    text: str = Field(min_length=5)
    citations: list[str] = Field(min_length=1, max_length=4)


class GroundedAnswer(Strict):
    verdict: Verdict
    claims: list[GroundedClaim] = Field(max_length=MAX_CLAIMS)
    missing: list[str]

    @model_validator(mode="after")
    def _consistent(self):
        if self.verdict == "insufficient" and self.claims:
            raise ValueError("verdict 'insufficient' must have no claims (use 'partial' if some of it is answered)")
        if self.verdict != "insufficient" and not self.claims:
            raise ValueError(f"verdict '{self.verdict}' needs at least one claim (use 'insufficient' if nothing is answered)")
        if self.verdict in ("partial", "insufficient") and not [m for m in self.missing if m.strip()]:
            raise ValueError(f"verdict '{self.verdict}' must say in 'missing' what the evidence does not give")
        return self


class VerdictItem(Strict):
    claim_id: str
    label: Label
    reason: str = Field(min_length=1)


class VerifyOut(Strict):
    results: list[VerdictItem]


# ---------------------------------------------------------------------------------------------------- the grounding check
_LINK = re.compile(r"https?://|\bwww\.|\bdoi:\s*10\.|\b10\.\d{4,9}/\S|[\w.+-]+@[\w-]+\.[A-Za-z]{2,}|\[[^\]]*\]\([^)]*\)", re.I)
_ID_IN_TEXT = re.compile(r"\bE\d+(?:\.\d+)?\b")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_BARE_ID = re.compile(r"E\d+")


def numbers_in(text: str) -> set[str]:
    """The numbers a reader would see, normalised: 1,000 -> 1000, 1.80 -> 1.8. Digits inside words (H2O, CO2) and citation
    markers (^12) are not numbers here; evidence IDs written into claim text (E3.2) are ignored too."""
    t = CITATION_MARKER.sub(" ", text)
    t = _ID_IN_TEXT.sub(" ", t)
    t = _THOUSANDS.sub("", t)
    out = set()
    for n in _NUMBER.findall(t):
        whole, _, frac = n.partition(".")
        whole, frac = whole.lstrip("0") or "0", frac.rstrip("0")
        out.add(f"{whole}.{frac}" if frac else whole)
    return out


def _content(text: str) -> set[str]:
    return {stem(w) for w in tokenize(text) if any(c.isalpha() for c in w)}


@dataclass(frozen=True)
class Problem:
    code: str          # bare_id | unknown_id | link | number_uncited | no_overlap
    message: str       # what the model is told in the repair message


def claim_problems(claim: GroundedClaim, shown: dict) -> list[Problem]:
    """`shown`: sentence ID -> Sentence, for the evidence shown for THIS sub-question."""
    out: list[Problem] = []
    for c in claim.citations:
        if _BARE_ID.fullmatch(c):
            out.append(Problem("bare_id", f"'{c}' is an evidence ID; cite its sentences instead, such as '{c}.1'"))
        elif not SENTENCE_ID.fullmatch(c) or c not in shown:
            out.append(Problem("unknown_id", f"'{c}' is not a sentence ID shown in the evidence for this question"))
    if _LINK.search(claim.text):
        out.append(Problem("link", "claim text must not contain a URL, link, DOI or email address"))
    cited = " ".join(shown[c].text for c in claim.citations if c in shown)
    if cited:
        for n in sorted(numbers_in(claim.text) - numbers_in(cited)):
            out.append(Problem("number_uncited", f"the number {n} is not in the cited sentences "
                                                 f"({', '.join(claim.citations)}): cite the sentence that states it, or drop the number"))
        if not _content(claim.text) & _content(cited):
            out.append(Problem("no_overlap", "the claim shares no words with the sentences it cites: cite the sentences that state it"))
    return out


def check_answer(shown: dict):
    """The `check` given to generate_structured: a list of messages, one per problem, naming the claim."""
    def check(ans: GroundedAnswer) -> list[str]:
        return [f"claims[{i}]: {p.message}" for i, c in enumerate(ans.claims) for p in claim_problems(c, shown)]
    return check


# ---------------------------------------------------------------------------------------------------- answering
@dataclass(frozen=True)
class RejectedClaim:
    text: str
    citations: tuple[str, ...]
    reason: str                       # number_uncited | failed_grounding | <verification label>
    problems: tuple[str, ...] = ()


@dataclass
class AnswerOutcome:
    verdict: Verdict
    claims: list[GroundedClaim]
    missing: list[str]
    rejected: list[RejectedClaim] = field(default_factory=list)
    repairs_exhausted: bool = False


def answer_messages(question: str, evidence: list[Evidence]) -> list[dict]:
    return [{"role": "system", "content": load_prompt("web_answer_system")},
            {"role": "user", "content": wrap_untrusted("question", question) + "\n" + render(evidence)}]


def answer_question(llm, settings: Settings, question: str, evidence: list[Evidence]) -> AnswerOutcome:
    """Call only for a sub-question that passed the gate: with no evidence there is nothing to answer from (I4)."""
    if not evidence:
        raise ValueError("answer_question needs evidence; a sub-question with none is insufficient without an LLM call")
    shown = sentence_index(evidence)
    try:
        ans = generate_structured(llm, settings, answer_messages(question, evidence), GroundedAnswer, check=check_answer(shown))
        return AnswerOutcome(ans.verdict, list(ans.claims), list(ans.missing))
    except StructuredOutputError as e:
        if not isinstance(e.last_obj, GroundedAnswer):
            raise                                    # never schema-valid: a failed sub-question, handled like any LLM failure
        return _drop_failing(e.last_obj, shown)


def _drop_failing(ans: GroundedAnswer, shown: dict) -> AnswerOutcome:
    kept, rejected = [], []
    for c in ans.claims:
        probs = claim_problems(c, shown)
        if not probs:
            kept.append(c)
            continue
        reason = "number_uncited" if {p.code for p in probs} == {"number_uncited"} else "failed_grounding"
        rejected.append(RejectedClaim(c.text, tuple(c.citations), reason, tuple(p.message for p in probs)))
    log.warning("grounding_claims_dropped", kept=len(kept), rejected=len(rejected), reasons=[r.reason for r in rejected])
    if not kept:
        missing = list(ans.missing) or ["no claim passed the citation checks"]
        return AnswerOutcome("insufficient", [], missing, rejected, repairs_exhausted=True)
    return AnswerOutcome(ans.verdict, kept, list(ans.missing), rejected, repairs_exhausted=True)


# ---------------------------------------------------------------------------------------------------- verification
@dataclass
class VerifyOutcome:
    labels: dict[str, str]            # claim ID -> a Label, or "unverified" when the verifier failed
    reasons: dict[str, str]
    error: str | None = None          # set when the verifier failed; the report must disclose it (I8)

    @property
    def verified(self) -> bool:
        return self.error is None


def verify_messages(claims: dict[str, GroundedClaim], evidence: list[Evidence]) -> list[dict]:
    cited = {c for cl in claims.values() for c in cl.citations}
    lines = ["<claims>"] + [f'<claim id="{cid}" cites="{", ".join(cl.citations)}">{clean_line(cl.text)}</claim>' for cid, cl in claims.items()]
    lines.append("</claims>")
    return [{"role": "system", "content": load_prompt("web_verify_system")},
            {"role": "user", "content": "\n".join(lines) + "\n" + render(evidence, with_neighbours(evidence, cited))}]


def _exactly(ids: list[str]):
    def check(out: VerifyOut) -> list[str]:
        got = [r.claim_id for r in out.results]
        probs = [f"missing a result for claim {i}" for i in ids if i not in got]
        probs += [f"claim {i} was not given; remove it" for i in dict.fromkeys(got) if i not in ids]
        probs += [f"claim {i} has more than one result" for i in dict.fromkeys(got) if got.count(i) > 1]
        return probs
    return check


def verify_claims(llm, settings: Settings, claims: dict[str, GroundedClaim], evidence: list[Evidence]) -> VerifyOutcome:
    """`claims`: claim ID -> claim (IDs are given by the caller, run-unique). `llm` should be the VERIFIER model."""
    if not claims:
        return VerifyOutcome({}, {})
    ids = list(claims)
    try:
        out = generate_structured(llm, settings, verify_messages(claims, evidence), VerifyOut, check=_exactly(ids))
    except E.PermanentError:
        raise
    except E.LLMError as e:                         # includes StructuredOutputError (a ModelOutputError)
        log.warning("verifier_failed", error=type(e).__name__, message=str(e), claims=len(ids))
        return VerifyOutcome({i: "unverified" for i in ids}, {}, error=f"{type(e).__name__}: {e}")
    return VerifyOutcome({r.claim_id: r.label for r in out.results}, {r.claim_id: r.reason for r in out.results})


def split_by_verification(claims: dict[str, GroundedClaim], outcome: VerifyOutcome) -> tuple[dict[str, GroundedClaim], list[RejectedClaim]]:
    """Only `supported` (or `unverified`, when the verifier failed) survives; the rest are removed with their label (I5)."""
    kept, rejected = {}, []
    for cid, cl in claims.items():
        label = outcome.labels.get(cid, "not_supported")
        if label in ("supported", "unverified"):
            kept[cid] = cl
        else:
            rejected.append(RejectedClaim(cl.text, tuple(cl.citations), label, (outcome.reasons.get(cid, ""),)))
    return kept, rejected


# ---------------------------------------------------------------------------------------------------- confidence
def cited_evidence(claim: GroundedClaim, evidence: list[Evidence]) -> list[Evidence]:
    ids = {SENTENCE_ID.fullmatch(c).group(1) for c in claim.citations if SENTENCE_ID.fullmatch(c)}
    return [ev for ev in evidence if ev.id[1:] in ids]


def confidence(label: str, cited: list[Evidence]) -> Literal["high", "medium", "low"]:
    """For a SURVIVING claim. high: supported, at least 2 independent sources (different registrable domains; copies were
    already collapsed by ranking) and one of them tier A or B. medium: supported with one tier A/B source, or 2+ independent
    others. low: anything else, and always when the claim is unverified."""
    if label == "unverified":
        return "low"
    if label != "supported":
        raise ValueError(f"only supported or unverified claims survive; got {label!r}")
    domains = {ev.domain for ev in cited}
    good = any(ev.tier in ("A", "B") for ev in cited)
    if len(domains) >= 2 and good:
        return "high"
    if good or len(domains) >= 2:
        return "medium"
    return "low"
