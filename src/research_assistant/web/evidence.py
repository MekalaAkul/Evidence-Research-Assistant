"""Evidence: the passages a model is shown, with IDs it can cite. Rendered by CODE (blueprint invariant I2).

  * An evidence ID (`E1`, `E2`, ...) is unique within a run and given in the order passages are first selected. A passage
    selected for two sub-questions keeps ONE ID (`EvidenceRegistry.add` returns the existing one).
  * Each sentence has an ID (`E3.2`) and is an exact slice of the stored document: `doc.text[s.start:s.end] == s.text` (I6),
    because the passage is one and the sentence spans come from `split_sentences` over it.
  * Everything that came from a page (title, heading path, table header, sentences) is untrusted: copies of our own delimiter
    tags are neutralised before it is shown to a model, so a page cannot close the <evidence> block and speak as us.
"""
import re
from dataclasses import dataclass

from research_assistant.prompts import neutralise
from research_assistant.web.chunk import Passage, split_sentences
from research_assistant.web.sources import SourceInfo

DOT = " " + chr(0xB7) + " "                      # the separator in an evidence header line
SENTENCE_ID = re.compile(r"E(\d+)\.(\d+)")


@dataclass(frozen=True)
class Sentence:
    id: str                    # "E3.2"
    start: int                 # offsets in the DOCUMENT text, like the passage's
    end: int
    text: str


@dataclass(frozen=True)
class Evidence:
    id: str                    # "E3"
    source_id: str
    title: str
    domain: str                # registrable domain
    tier: str                  # "A" ... "D"
    passage: Passage
    sentences: tuple[Sentence, ...]

    @property
    def section(self) -> str:
        return " > ".join(self.passage.heading_path)


def clean_line(text: str) -> str:
    """Untrusted text as one line, with our delimiters neutralised."""
    return neutralise(" ".join(text.split()))


def sentences_of(passage: Passage, evidence_id: str) -> tuple[Sentence, ...]:
    out = []
    for s, e in split_sentences(passage.text):
        out.append(Sentence(f"{evidence_id}.{len(out) + 1}", passage.start + s, passage.start + e, passage.text[s:e]))
    return tuple(out)


class EvidenceRegistry:
    """Hands out run-unique evidence IDs. `add` is idempotent per passage (keyed by cid)."""

    def __init__(self):
        self._by_cid: dict[str, Evidence] = {}
        self._order: list[Evidence] = []

    def add(self, passage: Passage, source: SourceInfo, title: str) -> Evidence:
        if passage.cid in self._by_cid:
            return self._by_cid[passage.cid]
        eid = f"E{len(self._order) + 1}"
        ev = Evidence(eid, source.id, title, source.domain, source.tier.tier, passage, sentences_of(passage, eid))
        self._by_cid[passage.cid] = ev
        self._order.append(ev)
        return ev

    def all(self) -> tuple[Evidence, ...]:
        return tuple(self._order)


def sentence_index(evidence: list[Evidence] | tuple[Evidence, ...]) -> dict[str, Sentence]:
    """Every sentence ID that was SHOWN, mapped to its sentence. Grounding checks accept only these."""
    return {s.id: s for ev in evidence for s in ev.sentences}


def render(evidence: list[Evidence] | tuple[Evidence, ...], keep: set[str] | None = None) -> str:
    """The <evidence> block. `keep` limits the sentences shown (the verifier sees cited sentences and their neighbours)."""
    out = ["<evidence>"]
    for ev in evidence:
        sents = [s for s in ev.sentences if keep is None or s.id in keep]
        if not sents:
            continue
        head = f'[{ev.id}] source {ev.source_id}{DOT}"{clean_line(ev.title)}"{DOT}{ev.domain}{DOT}tier {ev.tier}'
        if ev.section:
            head += f"{DOT}section: {clean_line(ev.section)}"
        out.append(head)
        if ev.passage.header:
            out.append(f"(table header, not citable: {clean_line(ev.passage.header)})")
        out += [f"{s.id} {clean_line(s.text)}" for s in sents]
    out.append("</evidence>")
    return "\n".join(out)


def with_neighbours(evidence: list[Evidence] | tuple[Evidence, ...], cited: set[str]) -> set[str]:
    """The cited sentence IDs plus one sentence either side of each, within the same passage."""
    keep: set[str] = set()
    for ev in evidence:
        ids = [s.id for s in ev.sentences]
        for i, sid in enumerate(ids):
            if sid in cited:
                keep.update(ids[max(0, i - 1): i + 2])
    return keep
