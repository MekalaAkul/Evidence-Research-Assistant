"""Cut a document into passages: the units that get ranked, shown to the model and cited.

Every passage is an EXACT slice of the document text (`doc.text[start:end] == passage.text`, blueprint invariant I6), so a quote can
always be checked against the stored document and a citation can never point at text that was not there. Rules:

  * Never cross a heading. A heading is context (shown to the ranker and the model, `heading_path`), not quotable text.
  * Paragraphs are the unit when they fit (up to 220 words). Only a longer paragraph is cut, at sentence boundaries, and ONLY then
    do consecutive passages share a sentence (one sentence of overlap, so a fact split across the cut is whole in one of them).
  * Passages aim for 120 to 180 words and never exceed 220. Smaller leftovers are merged within the section; a whole section that
    is smaller than 25 words is kept as it is, not thrown away.
  * A table is one unit if it fits. A bigger table is cut between rows; the header rows are shown with every part (`header`) but
    are not part of the quotable text, which is just the rows. Only a table with a separator row (`|---|`) HAS a header: a one-row
    "table" is a page layout trick (a whole page of prose in one cell, seen on National Park Service pages) and is chunked like prose,
    cut at sentence boundaries, without the cell's outer pipes.
"""
import hashlib
import re
from dataclasses import dataclass

from research_assistant.web.extract import HEADING, ExtractedDoc

TARGET_MIN, TARGET_MAX, HARD_MAX, MIN_WORDS = 120, 180, 220, 25

# Abbreviations that never end a sentence ("Dr. Smith"), and ones that do not when a number follows ("Fig. 3", "Jan. 5", "No. 5").
_ALWAYS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "cf", "approx", "viz", "al", "inc", "ltd", "co", "corp", "dept",
           "gen", "gov", "hon", "rev", "sen", "rep", "lt", "col", "capt", "sgt", "mt", "ft", "ed", "eds", "e.g", "i.e", "a.m", "p.m"}
_BEFORE_DIGIT = {"no", "nos", "fig", "figs", "vol", "vols", "pp", "p", "eq", "eqs", "sec", "ch", "ca", "est",
                 "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
_TERMINATOR = re.compile(r"(?P<t>\.+|[!?]+|\u2026)(?P<close>[\"'\u201d\u2019)\]]*(?:\[\d+(?:[,\u2013-]\s*\d+)*\])*)(?=\s|$)")
_WORD_BEFORE = re.compile(r"[A-Za-z][A-Za-z.]*$")


def count_words(text: str) -> int:
    """Words as the size limits count them: whitespace-separated pieces that contain a letter or digit, so a table's pipes and its
    separator row are not words."""
    return sum(1 for t in text.split() if any(c.isalnum() for c in t))


def split_sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence, exact and tight. A newline always ends a sentence (list items, wrapped PDF lines that ended a
    sentence). Handles Dr./e.g./et al./initials/decimals/years, closing quotes and citation markers such as `.[12]`."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for line in text.split("\n"):
        base, stripped = pos, line.rstrip()
        pos += len(line) + 1
        s = len(line) - len(line.lstrip())
        if s >= len(stripped):
            continue
        for m in _TERMINATOR.finditer(stripped):
            j = m.end()
            if j >= len(stripped):
                break
            k = j
            while k < len(stripped) and stripped[k] in " \t":
                k += 1
            if stripped[k].islower():
                continue
            if m.group("t") == ".":
                before = stripped[s:m.start()]
                tok = _WORD_BEFORE.search(before)
                if tok:
                    w = tok.group(0).lower()
                    if w in _ALWAYS or (w in _BEFORE_DIGIT and stripped[k].isdigit()) or re.fullmatch(r"[a-z](?:\.[a-z])*", w):
                        continue
                elif re.fullmatch(r"\d{1,2}", before):      # "1. First item": list numbering at the start of a sentence
                    continue
            spans.append((base + s, base + j))
            s = k
        spans.append((base + s, base + len(stripped)))
    return spans


@dataclass(frozen=True)
class Passage:
    cid: str                       # "c-" + 10 hex of sha256(canonical_url|start|end|text): stable across runs and source numbering
    source_id: str
    heading_path: tuple[str, ...]
    start: int
    end: int
    text: str                      # == doc.text[start:end]
    header: str = ""               # a split table's header rows: displayed with the passage, NOT part of `text`

    @property
    def words(self) -> int:
        return count_words(self.text)

    def context(self) -> str:
        """What the ranker and the model are shown: where in the page this is, then the table header if any, then the quotable text."""
        parts = [" > ".join(self.heading_path)] if self.heading_path else []
        if self.header:
            parts.append(self.header)
        return "\n".join(parts + [self.text])


@dataclass
class _Unit:
    start: int
    end: int
    words: int
    para: int                      # which paragraph or table it came from
    group: str                     # "prose" | "table:<n>": rows of one table are never mixed with anything else


def _blocks(text: str):
    """(kind, start, end, line) with kind heading | para | table; paragraphs and tables are runs of lines with no blank line between."""
    out, pos, cur = [], 0, None
    for line in text.split("\n"):
        start, end = pos, pos + len(line)
        pos = end + 1
        if not line.strip():
            cur = None
        elif HEADING.match(line):
            out.append(["heading", start, end, line])
            cur = None
        else:
            kind = "table" if line.startswith("|") else "para"
            if cur is not None and cur[0] == kind:
                cur[2] = end
            else:
                cur = [kind, start, end, line]
                out.append(cur)
    return out


def _word_pieces(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """A single run longer than the hard maximum (a huge sentence, a wide table row) cut at word boundaries."""
    spans = [(start + m.start(), start + m.end()) for m in re.finditer(r"\S+", text[start:end])]
    return [(spans[i][0], spans[min(i + TARGET_MAX, len(spans)) - 1][1]) for i in range(0, len(spans), TARGET_MAX)]


def _units(text: str, kind: str, start: int, end: int, para: int, table_no: int) -> list[_Unit]:
    n = count_words(text[start:end])
    if kind == "para":
        if n <= HARD_MAX:
            return [_Unit(start, end, n, para, "prose")]
        pieces = [(start + s, start + e) for s, e in split_sentences(text[start:end])]
        group = "prose"
    else:
        if n <= HARD_MAX:
            return [_Unit(start, end, n, para, "prose")]                      # a table that fits is just a unit
        pieces, pos = [], start
        for line in text[start:end].split("\n"):
            pieces.append((pos, pos + len(line)))
            pos += len(line) + 1
        group = f"table:{table_no}"
    out = []
    for s, e in pieces:
        w = count_words(text[s:e])
        if w <= HARD_MAX:
            out.append(_Unit(s, e, w, para, group))
            continue
        spans = [(s, e)]
        if kind == "table":                                   # one huge row: cut it like prose, minus the cell's outer pipes
            a, b = _inside_pipes(text, s, e)
            spans = [(a + x, a + y) for x, y in split_sentences(text[a:b])] or spans
        for x, y in spans:
            if count_words(text[x:y]) <= HARD_MAX:
                out.append(_Unit(x, y, count_words(text[x:y]), para, group))
            else:
                out += [_Unit(a, b, count_words(text[a:b]), para, group) for a, b in _word_pieces(text, x, y)]
    return out


def _inside_pipes(text: str, start: int, end: int) -> tuple[int, int]:
    """The span of a table row without its leading `|` and trailing `|` (and the spaces next to them)."""
    a, b = start, end                                  # a line never starts or ends with spaces: normalize_text strips them
    if a < b and text[a] == "|":
        a += 1
    if b > a and text[b - 1] == "|":
        b -= 1
    while a < b and text[a] in " \t":
        a += 1
    while b > a and text[b - 1] in " \t":
        b -= 1
    return a, b


def _pack(units: list[_Unit]) -> list[list[_Unit]]:
    groups: list[list[_Unit]] = []
    cur: list[_Unit] = []
    cur_w = 0
    for u in units:
        if cur and (cur[-1].group != u.group or cur_w + u.words > HARD_MAX or (cur_w >= TARGET_MIN and cur_w + u.words > TARGET_MAX)):
            groups.append(cur)
            last = cur[-1]
            # a paragraph that had to be cut: the next part starts with the last sentence of this one
            carry = [last] if (len(cur) > 1 and last.para == u.para and last.group == u.group == "prose") else []
            cur = carry if carry and carry[0].words + u.words <= HARD_MAX else []
            cur_w = sum(x.words for x in cur)
        cur.append(u)
        cur_w += u.words
    if cur:
        groups.append(cur)
    return groups


def _header_of(text: str, start: int, end: int) -> str:
    """The header rows of a markdown table: the first line and its separator row. A block with no separator row has no header."""
    lines = text[start:end].split("\n")
    return "\n".join(lines[:2]) if len(lines) > 2 and re.match(r"^\|?\s*:?-{2,}", lines[1]) else ""


def chunk_document(doc: ExtractedDoc, canonical_url: str, source_id: str = "") -> list[Passage]:
    text = doc.text
    passages: list[Passage] = []
    path: list[tuple[int, str]] = []
    section: list[_Unit] = []
    headers: dict[str, str] = {}
    para_no = table_no = 0

    def flush(heading_path: tuple[str, ...]) -> None:
        spans = [(g[0].start, g[-1].end, g[0].group) for g in _pack(section)]
        merged: list[list] = []
        for s, e, grp in spans:
            merged.append([s, e, grp])
        i = 0
        while i < len(merged):                                                  # merge leftovers under the minimum, within the section
            s, e, grp = merged[i]
            if count_words(text[s:e]) < MIN_WORDS and grp == "prose":
                prev_ok = i > 0 and merged[i - 1][2] == "prose" and count_words(text[merged[i - 1][0]:e]) <= HARD_MAX
                next_ok = i + 1 < len(merged) and merged[i + 1][2] == "prose" and count_words(text[s:merged[i + 1][1]]) <= HARD_MAX
                if prev_ok:
                    merged[i - 1][1] = max(merged[i - 1][1], e)
                    del merged[i]
                    continue
                if next_ok:
                    merged[i + 1][0] = s
                    del merged[i]
                    continue
            i += 1
        for s, e, grp in merged:
            body = text[s:e]
            cid = "c-" + hashlib.sha256(f"{canonical_url}|{s}|{e}|{body}".encode("utf-8")).hexdigest()[:10]
            passages.append(Passage(cid, source_id, heading_path, s, e, body, headers.get(grp, "") if grp != "prose" else ""))
        section.clear()

    here: tuple[str, ...] = ()
    for kind, start, end, line in _blocks(text):
        if kind == "heading":
            flush(here)
            m = HEADING.match(line)
            level, label = len(m.group(1)), re.sub(r"[*_`]+", "", m.group(2)).strip()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, label))
            here = tuple(p[1] for p in path)
            continue
        para_no += 1
        if kind == "table" and count_words(text[start:end]) > HARD_MAX:
            table_no += 1
            headers[f"table:{table_no}"] = _header_of(text, start, end)
            hdr_lines = headers[f"table:{table_no}"].count("\n") + 1 if headers[f"table:{table_no}"] else 0
            body_start = start + sum(len(l) + 1 for l in text[start:end].split("\n")[:hdr_lines])
            section += _units(text, kind, body_start, end, para_no, table_no)
        else:
            section += _units(text, kind, start, end, para_no, table_no)
    flush(here)
    return passages
