"""From fetched bytes (or a search provider's markdown) to ONE clean document, or to a specific reason there is none.

The document's `text` is the only thing later phases may quote: passages are slices of it, citations point into it, and a verifier
checks claims against it. So this module is about what must NOT be in that text as much as what must:

  * text a reader cannot see (hidden elements, comments, scripts, zero-width and bidirectional characters, "tag" characters)
    is how page authors smuggle instructions to a language model, so it is removed before anything else sees it;
  * reference lists, "related articles", comment sections and the like are removed, because a ranker will happily pick a
    bibliography as the best match for a question about the thing it cites (seen in Phase 0);
  * pages that are not pages (challenge screens, paywalls, link soup, near-empty bodies) are refused with a reason.

Steps, in order (the numbers are the blueprint's): 1 decode, 2 prune hidden nodes, 3 extract, 4 normalise, 5 drop sections, 6 detect
blocks, 7 score quality, 8 fall back to the provider's text. Everything the provider hands over goes through steps 4 to 7 as well.

Known gaps: only inline styles are understood as "hidden" (a class hidden by an external stylesheet cannot be); invisible-character
removal also removes joiners that matter in some non-Latin scripts (the project is English-only for now); PDFs get no layout analysis.
"""
import codecs
import hashlib
import re
import unicodedata
import warnings
from dataclasses import dataclass, replace

import lxml.html
from lxml import etree

from research_assistant.checks import repetition_ratio
from research_assistant.logging_setup import get_logger
from research_assistant.web.fetch import FetchFailure, FetchResult
from research_assistant.web.pdf import PdfFailure, extract_pdf
from research_assistant.web.search import SearchHit
from research_assistant.web.urls import redact_url

with warnings.catch_warnings():  # urllib3 (pulled in by trafilatura) warns about an optional SOCKS dependency we never use
    warnings.simplefilter("ignore")
    import trafilatura

log = get_logger("extract")

MIN_CHARS = 400                  # shorter than this is not a document
PAYWALL_MAX_CHARS = 1500         # a paywall message on a page this short is the page
CHALLENGE_MAX_CHARS = 2500       # a bot-check screen has almost no text; a long article that mentions CAPTCHAs is not one
MIN_QUALITY = 0.4
CHALLENGE = ("just a moment", "enable javascript", "access denied", "verify you are human", "captcha", "attention required",
             "checking your browser", "are you a robot", "unusual traffic", "please wait while we check")
PAYWALL = ("subscribe to continue", "subscribe to read", "sign in to continue", "log in to continue", "create a free account to",
           "this content is for subscribers", "already a subscriber", "to continue reading", "unlock this article",
           "become a member to read", "register to read", "subscribers only")
HEADING = re.compile(r"^(#{1,6})\s+(\S.*?)\s*#*\s*$")
SENTENCE_END = re.compile(r"[.!?][\"')\]\u201d\u2019]*(?:\s|$)")


# ---------------------------------------------------------------------------------------------------- result types
@dataclass(frozen=True)
class Dropped:
    kind: str       # "section" (a heading and everything under it) | "bibliography" (citation-shaped lines with no heading)
    label: str
    chars: int


@dataclass(frozen=True)
class ExtractedDoc:
    url: str
    text: str                              # normalised markdown-ish text; every passage is an exact slice of THIS
    title: str | None
    author: str | None
    published: str | None
    published_origin: str | None           # "provider" | "estimated" | None. An estimate is shown as such and never scored
    extraction: str                        # direct_html | direct_pdf | direct_text | provider_text
    quality: float                         # 0 to 1; below MIN_QUALITY a document is refused, not returned
    quality_notes: tuple[str, ...]
    dropped: tuple[Dropped, ...]
    pages: int | None                      # PDF page count
    text_sha256: str
    attempts: tuple[tuple[str, str], ...]  # what else was tried and why it was not used: (extraction, reason)


@dataclass(frozen=True)
class ExtractionFailure:
    reason: str                            # challenge_page paywalled thin low_quality bad_encoding no_text parse_error pdf_* no_content
    detail: str | None
    attempts: tuple[tuple[str, str], ...]


@dataclass
class _Meta:
    title: str | None = None
    author: str | None = None
    date: str | None = None


# ---------------------------------------------------------------------------------------------------- step 4: normalise
def _invisible(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat == "Cf" or (cat == "Cc" and ch not in "\n\t")   # Cf covers zero-width, bidi, soft hyphen and the tag block


_LIGATURES = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st"})


def normalize_text(text: str) -> str:
    """NFC (plus the seven typographic ligatures, not full NFKC); one kind of newline; every space-like character a plain space; format and control characters removed (except newline);
    spaces collapsed; no trailing spaces; at most one blank line in a row. Idempotent. Runs BEFORE offsets exist."""
    t = unicodedata.normalize("NFC", text).translate(_LIGATURES)
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n\n")
    t = t.replace("\x85", "\n").replace("\x0b", "\n").replace("\x0c", "\n")
    t = "".join(" " if unicodedata.category(c) == "Zs" else c for c in t if not _invisible(c))
    t = re.sub(r"[ \t]+", " ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", t).strip()


_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)")
_ITALIC = re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])")


def _strip_emphasis(text: str) -> str:
    """Bold and italic markers are noise in a quote; headings, list items and table pipes are structure and stay."""
    return _ITALIC.sub(r"\1", _BOLD.sub(lambda m: m.group(1) or m.group(2), text))


_SUP_NUM = re.compile(r"<sup>\s*([0-9][0-9,\u2013\-\s]*)\s*</sup>", re.I)
_TAG = re.compile(r"</?(?:sup|sub|br|span|em|strong|b|i|u|small|a|abbr|cite|code|mark|kbd|var|time|font|center|p|div)\b[^>]*>", re.I)
_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!<>~])")
_QUOTE = re.compile(r"^(?:>[ \t]?)+", re.M)


def clean_markup(text: str) -> str:
    """Leftover inline markup from the extractor or the provider. A numeric superscript becomes ^N (so 10<sup>6</sup> keeps its meaning
    and a citation marker stays recognisable); other superscripts and all subscripts just lose their tags (5th, H2O); known inline tags go;
    markdown backslash-escapes are undone (an escaped pipe in a table cell stays escaped); a leading > (blockquote) is dropped."""
    t = _SUP_NUM.sub(lambda m: "^" + re.sub(r"\s+", "", m.group(1)), text)
    t = re.sub(r"<br\s*/?>", " ", t, flags=re.I)
    t = _TAG.sub("", t)
    t = _ESCAPE.sub(r"\1", t)
    return _QUOTE.sub("", t)


_MD_LINK = re.compile(r"!?\[([^\]]*)\]\(([^)\s]*)(?:\s+\"[^\"]*\")?\)")


# ---------------------------------------------------------------------------------------------------- step 5: boilerplate
_NUMBERING = re.compile(r"^\d+(?:\.\d+)*\.?\s+")
DROP_HEADINGS = re.compile(
    r"references?|bibliography|notes?|footnotes?|endnotes?|citations?|works cited|further reading|see also|external links|"
    r"acknowledg(?:e)?ments?|funding|author information|competing interests?|rights and permissions|cite this article|"
    r"about this article|similar content.*|"
    r"related (?:articles?|content|links|posts|stories|topics|reading|coverage|news|videos|pages|searches|resources|publications)|"
    r"comments?|\d+ comments?|newsletters?.*|"
    r"ethics declarations|peer review(?: information)?|additional information|supplementary information|"
    r"extended data figures? and tables?|reporting summary", re.I)   # the last two lines were seen on Nature pages in Phase 0


def _clean_heading(h: str) -> str:
    """"7. **References** [edit]:" -> "References", so headings match however the page decorated them."""
    h = re.sub(r"[*_`]+", "", h)
    h = re.sub(r"\[\s*edit\s*\]", "", h, flags=re.I)
    h = re.sub(r"\s+", " ", h).strip().rstrip(":").strip()
    return _NUMBERING.sub("", h)


def _drop_sections(text: str) -> tuple[str, list[Dropped]]:
    lines, out, dropped, i = text.split("\n"), [], [], 0
    while i < len(lines):
        m = HEADING.match(lines[i])
        label = _clean_heading(m.group(2)) if m else ""
        if m and DROP_HEADINGS.fullmatch(label):
            level, j = len(m.group(1)), i + 1
            while j < len(lines):
                nxt = HEADING.match(lines[j])
                if nxt and len(nxt.group(1)) <= level:
                    break
                j += 1
            dropped.append(Dropped("section", label, len("\n".join(lines[i:j]))))
            i = j
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out), dropped


_YEAR_IN_PARENS = re.compile(r"\(\s*(?:1[5-9]\d\d|20\d\d)[a-z]?\s*\)")
_INITIALS = re.compile(r"(?:^|[\s,(&])[A-Z]\.(?=[\s,)&.]|$)")
_DOI = re.compile(r"\b10\.\d{4,9}/\S+")


def _is_citation(line: str) -> bool:
    return len(line) <= 400 and bool(_YEAR_IN_PARENS.search(line)) and bool(_INITIALS.search(line) or _DOI.search(line))


def _drop_bibliography(text: str) -> tuple[str, list[Dropped]]:
    """Three or more citation-shaped lines in a row (blank lines between them do not break the run) are a reference list that lost
    its heading on the way here."""
    lines = text.split("\n")
    idx = [i for i, l in enumerate(lines) if l.strip()]
    kill, dropped, run = set(), [], []
    for i in idx + [None]:
        if i is not None and _is_citation(lines[i]):
            run.append(i)
            continue
        if len(run) >= 3:
            kill.update(range(run[0], run[-1] + 1))
            dropped.append(Dropped("bibliography", f"{len(run)} citation lines", sum(len(lines[k]) for k in run)))
        run = []
    return "\n".join(l for k, l in enumerate(lines) if k not in kill), dropped


# ---------------------------------------------------------------------------------------------------- steps 6 and 7
def _blocked(title: str | None, text: str) -> tuple[str, str] | None:
    low = f"{title or ''} {text[:500]}".lower()
    if len(text) < CHALLENGE_MAX_CHARS and any(p in low for p in CHALLENGE):
        return "challenge_page", "a bot-check or error screen, not the page"
    if len(text) < PAYWALL_MAX_CHARS and any(p in text.lower() for p in PAYWALL):
        return "paywalled", "the page asks for a subscription or login"
    if len(text) < MIN_CHARS:
        return "thin", f"only {len(text)} characters of text (need {MIN_CHARS})"
    return None


def score_quality(text: str, *, link_density: float = 0.0) -> tuple[float, list[str]]:
    """Start at 1.0, subtract for each sign of junk, return (score, names of the signs). All numbers are provisional (Phase E)."""
    score, notes = 1.0, []
    body = [l for l in text.split("\n") if l.strip() and not HEADING.match(l) and not l.lstrip().startswith("|")]
    if body and sum(len(l.strip()) < 40 for l in body) / len(body) > 0.4:
        score -= 0.3
        notes.append("short_lines")
    if link_density > 0.7:        # almost all links: a menu or a list of headlines, not a page about anything
        score -= 0.5
        notes.append("link_soup")
    elif link_density > 0.3:
        score -= 0.2
        notes.append("link_dense")
    if repetition_ratio(text) > 0.3:
        score -= 0.3
        notes.append("repetitive")
    if text.count("\ufffd") / max(len(text), 1) > 0.002:
        score -= 0.2
        notes.append("replacement_chars")
    if not SENTENCE_END.search(text):
        score -= 0.2
        notes.append("no_sentence_punctuation")
    return round(max(score, 0.0), 2), notes


def _finish(raw: str, *, extraction: str, url: str, title: str | None, link_density: float, pages: int | None = None,
            pre_notes: tuple[str, ...] = (), markdown: bool = True) -> ExtractedDoc | ExtractionFailure:
    """Steps 4 to 7 on text that has already been decoded and (for HTML) extracted."""
    text = normalize_text(clean_markup(_strip_emphasis(raw)) if markdown else raw)
    text, sections = _drop_sections(text)
    text, bibliography = _drop_bibliography(text)
    text = normalize_text(text)
    dropped = tuple(sections + bibliography)
    blocked = _blocked(title, text)
    if blocked:
        return ExtractionFailure(blocked[0], blocked[1], ((extraction, blocked[0]),))
    score, notes = score_quality(text, link_density=link_density)
    if sections:
        notes.append(f"dropped_sections:{len(sections)}")
    if bibliography:
        notes.append(f"dropped_bibliography:{len(bibliography)}")
    notes = list(pre_notes) + notes
    if score < MIN_QUALITY:
        return ExtractionFailure("low_quality", f"quality {score}: " + ", ".join(notes), ((extraction, "low_quality"),))
    return ExtractedDoc(url, text, title, None, None, None, extraction, score, tuple(notes), dropped, pages,
                        hashlib.sha256(text.encode("utf-8")).hexdigest(), ())


# ---------------------------------------------------------------------------------------------------- step 1: decode
_META_CHARSET = re.compile(rb"<meta[^>]+?charset\s*=\s*[\"']?\s*([A-Za-z0-9_.:\-]+)", re.I)
_WHATWG = {"iso-8859-1": "cp1252", "latin1": "cp1252", "latin-1": "cp1252", "l1": "cp1252", "iso8859-1": "cp1252",
           "ascii": "cp1252", "us-ascii": "cp1252", "windows-1252": "cp1252"}   # browsers treat these as windows-1252, so do we


def _decode(content: bytes, header_charset: str | None) -> str:
    """The charset in the header, then the one in the page, then utf-8; the first that decodes WITHOUT errors wins. If none does, utf-8
    with replacement characters, which the quality check then counts (it never guesses a legacy encoding: a wrong guess looks fine)."""
    names: list[str] = []
    if content.startswith(codecs.BOM_UTF8):
        names.append("utf-8-sig")
    elif content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        names.append("utf-16")
    if header_charset:
        names.append(header_charset)
    m = _META_CHARSET.search(content[:4096])
    if m:
        names.append(m.group(1).decode("ascii", "ignore"))
    names.append("utf-8")
    for name in names:
        n = _WHATWG.get(name.lower().strip(), name.lower().strip())
        try:
            codecs.lookup(n)
            return content.decode(n)
        except (LookupError, UnicodeDecodeError):
            continue
    return content.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------------------------------- step 2: hidden nodes
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?:\.0+)?(?:px|pt|em|rem|%|ex|ch)?\s*(?:;|$)|"
                           r"opacity\s*:\s*0(?:\.0+)?\s*(?:;|$)")
_NEVER_TEXT = {"script", "style", "noscript", "template"}


def _drop(el) -> None:
    """Remove an element but keep the text that follows it (lxml keeps that in `tail`)."""
    parent = el.getparent()
    if parent is None:
        return
    if el.tail:
        prev = el.getprevious()
        if prev is not None:
            prev.tail = (prev.tail or "") + el.tail
        else:
            parent.text = (parent.text or "") + el.tail
    parent.remove(el)


def prune_hidden(root) -> None:
    """Drop what a reader never sees. Raw trafilatura already drops display:none, aria-hidden, visibility:hidden, comments and
    <noscript>, but it KEEPS the `hidden` attribute, font-size:0 and opacity:0 (measured in Phase 0), so this does all of it."""
    for el in list(root.iter()):
        if not isinstance(el.tag, str):                                  # comments, processing instructions
            _drop(el)
            continue
        style = (el.get("style") or "").lower().replace("!important", "")
        if (el.tag.lower() in _NEVER_TEXT or el.get("hidden") is not None or (el.get("aria-hidden") or "").strip().lower() == "true"
                or (style and _HIDDEN_STYLE.search(style))):
            _drop(el)


def _real_title(root, guess: str | None) -> str | None:
    """trafilatura falls back to the first heading it finds when a page has no title, so a section heading can come back as "the title".
    Accept its answer only if it matches the <title>, an og:title or an <h1>; otherwise use the <title> text, or nothing."""
    og = root.xpath('//meta[@property="og:title"]/@content')
    tag = (root.findtext(".//title") or "").strip()
    real = [t.strip() for t in [tag, *og, *(h.text_content() for h in root.iter("h1"))] if t and t.strip()]
    if guess and any(guess.lower() in t.lower() for t in real):
        return guess
    return (normalize_text(tag).replace("\n", " ") or None) if tag else None


def _link_density(root) -> float:
    main = root.find(".//article")
    if main is None:
        main = root.find(".//main")
    scope = main if main is not None else root
    total = len("".join(scope.itertext()).strip())
    links = sum(len("".join(a.itertext())) for a in scope.iter("a"))
    return links / total if total else 0.0


# ---------------------------------------------------------------------------------------------------- the three direct paths
def _html_meta(html: str, url: str) -> _Meta:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = trafilatura.extract_metadata(html, default_url=url, extensive=False)   # markup only: no guessing a date from body text
    except Exception:
        return _Meta()
    if m is None:
        return _Meta()
    clean = lambda v: (normalize_text(v).replace("\n", " ") or None) if isinstance(v, str) else None  # noqa: E731
    return _Meta(clean(m.title), clean(m.author), clean(m.date))


def _from_html(f: FetchResult) -> tuple[ExtractedDoc | ExtractionFailure, _Meta]:
    html = _decode(f.content, f.charset)
    if html.count("\ufffd") / max(len(html), 1) > 0.01:
        return ExtractionFailure("bad_encoding", f"{html.count(chr(0xfffd))} characters could not be decoded", (("direct_html", "bad_encoding"),)), _Meta()
    meta = _html_meta(html, f.final_url)
    html_for_parser = "".join(c for c in re.sub(r"^\s*<\?xml[^>]*\?>", "", html) if c in "\n\t\r" or unicodedata.category(c) != "Cc")
    try:
        root = lxml.html.document_fromstring(html_for_parser)
    except (etree.ParserError, etree.XMLSyntaxError, ValueError):
        return ExtractionFailure("parse_error", "the HTML could not be parsed", (("direct_html", "parse_error"),)), meta
    meta.title = _real_title(root, meta.title)
    prune_hidden(root)
    density = _link_density(root)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            body = trafilatura.extract(lxml.html.tostring(root, encoding="unicode"), url=f.final_url, output_format="markdown",
                                       include_tables=True, include_comments=False, include_links=False, include_formatting=True)
    except Exception as e:
        return ExtractionFailure("parse_error", type(e).__name__, (("direct_html", "parse_error"),)), meta
    if not body or not body.strip():
        blocked = _blocked(meta.title, "")
        reason, detail = (blocked[0], blocked[1]) if blocked and blocked[0] == "challenge_page" else ("no_text", "no main text was found")
        return ExtractionFailure(reason, detail, (("direct_html", reason),)), meta
    return _finish(body, extraction="direct_html", url=f.url, title=meta.title, link_density=density), meta


def _from_text(f: FetchResult) -> tuple[ExtractedDoc | ExtractionFailure, _Meta]:
    text = _decode(f.content, f.charset)
    if text.count("\ufffd") / max(len(text), 1) > 0.01:
        return ExtractionFailure("bad_encoding", "too many undecodable characters", (("direct_text", "bad_encoding"),)), _Meta()
    return _finish(text, extraction="direct_text", url=f.url, title=None, link_density=0.0, markdown=False), _Meta()


def _from_pdf(f: FetchResult) -> tuple[ExtractedDoc | ExtractionFailure, _Meta]:
    r = extract_pdf(f.content)
    if isinstance(r, PdfFailure):
        return ExtractionFailure(r.reason, r.detail, (("direct_pdf", r.reason),)), _Meta()
    notes = (f"pdf_pages_truncated:{r.used}/{r.pages}",) if r.used < r.pages else ()
    meta = _Meta(r.title, r.author, r.created)
    return _finish(r.text, extraction="direct_pdf", url=f.url, title=r.title, link_density=0.0, pages=r.pages, pre_notes=notes,
                   markdown=False), meta


def _from_provider(h: SearchHit) -> ExtractedDoc | ExtractionFailure:
    raw = h.raw_content or ""
    text = normalize_text(raw)
    link_chars = sum(len(m.group(0)) for m in _MD_LINK.finditer(text))
    plain = _MD_LINK.sub(lambda m: m.group(1) if not m.group(0).startswith("!") else "", text)
    return _finish(plain, extraction="provider_text", url=h.url, title=h.title or None, link_density=link_chars / max(len(text), 1))


# ---------------------------------------------------------------------------------------------------- step 8: choose
def choose(direct: ExtractedDoc | ExtractionFailure | None, provider: ExtractedDoc | ExtractionFailure | None, url: str):
    """Keep the higher quality of the two usable documents; a tie goes to our own fetch. Whatever was not used is recorded in
    `attempts`, so nothing is dropped silently (invariant I8)."""
    cands = [c for c in (direct, provider) if c is not None]
    docs = [c for c in cands if isinstance(c, ExtractedDoc)]
    if docs:
        best = docs[0]
        for d in docs[1:]:
            if d.quality > best.quality:
                best = d
        extra: list[tuple[str, str]] = []
        for c in cands:
            if c is best:
                continue
            extra += [(c.extraction, f"not_used:quality={c.quality:.2f} (kept {best.extraction} at {best.quality:.2f})")] \
                if isinstance(c, ExtractedDoc) else list(c.attempts)
        return replace(best, attempts=best.attempts + tuple(extra))
    attempts = tuple(a for c in cands for a in c.attempts)
    real = [c for c in cands if c.reason != "fetch_failed"]
    if real:
        return ExtractionFailure(real[0].reason, real[0].detail, attempts)
    return ExtractionFailure("no_content", cands[0].detail if cands else None, attempts)


def extract_document(fetched: FetchResult | FetchFailure | None, hit: SearchHit | None = None) -> ExtractedDoc | ExtractionFailure:
    """Our own fetch and the provider's text are BOTH processed when both exist, and the better one is kept (tie: ours).
    Never raises: every problem is an ExtractionFailure with a reason."""
    url = hit.url if hit is not None else (fetched.url if isinstance(fetched, (FetchResult, FetchFailure)) else "")
    direct: ExtractedDoc | ExtractionFailure | None = None
    meta = _Meta()
    try:
        if isinstance(fetched, FetchResult):
            fn = {"html": _from_html, "pdf": _from_pdf, "text": _from_text}[fetched.kind]
            direct, meta = fn(fetched)
        elif isinstance(fetched, FetchFailure):
            direct = ExtractionFailure("fetch_failed", fetched.reason, (("direct", f"fetch_failed:{fetched.reason}"),))
        provider = _from_provider(hit) if hit is not None and hit.raw_content else None
    except Exception as e:  # a bug in OUR code costs one page, loudly
        log.error("extract_internal_error", url=redact_url(url), error_type=type(e).__name__, exc_info=True)
        return ExtractionFailure("internal_error", type(e).__name__, ())
    out = choose(direct, provider, url)
    if isinstance(out, ExtractedDoc):
        published, origin = (hit.published, "provider") if hit is not None and hit.published else \
            ((meta.date, "estimated") if meta.date else (None, None))
        out = replace(out, url=url, title=meta.title or out.title or (hit.title if hit and hit.title else None),
                      author=meta.author or out.author, published=published, published_origin=origin)
        log.info("extract_ok", url=redact_url(url), extraction=out.extraction, quality=out.quality, chars=len(out.text), notes=list(out.quality_notes),
                 dropped=[(d.kind, d.label, d.chars) for d in out.dropped])
    else:
        log.info("extract_failed", url=redact_url(url), reason=out.reason, detail=out.detail, attempts=[list(a) for a in out.attempts])
    return out
