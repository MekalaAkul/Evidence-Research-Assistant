"""PDF text, extracted in a CHILD PROCESS.

A PDF is untrusted input handed to a large parser. Parsers hang on crafted files, blow up memory on compression bombs, and have
had memory-safety and code-execution bugs. So the parser never runs in our process: it runs in a fresh interpreter that

  * can be killed on a timeout (subprocess.run kills the child, which an in-process thread could never be),
  * is memory-limited (RLIMIT_AS, where the platform supports it),
  * starts with an EMPTY environment, so even a parser exploit finds no API key to read,
  * returns nothing but one small JSON document on stdout, which we validate.

Only the first 60 pages are read. Output is text with hard-wrapped lines re-joined; layout (columns, tables, headers and footers)
is not understood, so a two-column PDF may interleave its columns. That is a known gap, recorded in docs/FAILURES.md.
"""
import json
import re
import subprocess
import sys
from dataclasses import dataclass

MAX_PAGES = 60
MAX_TEXT_CHARS = 3_000_000
CHILD_ENV = {"LC_ALL": "C.UTF-8"}  # nothing else: no keys, no PATH, no proxies
REASONS = {"pdf_encrypted", "pdf_no_text", "pdf_unreadable", "pdf_timeout"}

WORKER = r'''
import io, json, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1536 * 1024 * 1024, 1536 * 1024 * 1024))
except Exception:
    pass


def out(**kw):
    sys.stdout.write(json.dumps(kw))
    sys.stdout.flush()


try:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(sys.stdin.buffer.read()))
    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")      # many "encrypted" files only restrict permissions and open with no password
        except Exception:
            unlocked = 0
        if not unlocked:
            out(ok=False, reason="pdf_encrypted", detail="the file is password protected")
            raise SystemExit(0)
    total = len(reader.pages)
    used = min(total, int(sys.argv[1]))
    texts = []
    for i in range(used):
        try:
            texts.append(reader.pages[i].extract_text() or "")
        except Exception:
            texts.append("")
    meta = reader.metadata
    def field(name):
        try:
            v = meta.get(name) if meta else None
            return str(v)[:200] if v else None
        except Exception:
            return None
    out(ok=True, pages=total, used=used, texts=texts, title=field("/Title"), author=field("/Author"), created=field("/CreationDate"))
except SystemExit:
    raise
except BaseException as e:
    out(ok=False, reason="pdf_unreadable", detail=type(e).__name__ + ": " + str(e)[:150])
'''


@dataclass(frozen=True)
class PdfText:
    pages: int                  # pages in the file
    used: int                   # pages read (at most MAX_PAGES)
    text: str
    title: str | None
    author: str | None
    created: str | None         # "YYYY-MM-DD" from the file's own creation date: an estimate, never a publication date


@dataclass(frozen=True)
class PdfFailure:
    reason: str                 # pdf_encrypted | pdf_no_text | pdf_unreadable | pdf_timeout
    detail: str | None = None


_ITEM = re.compile(r"^(?:[-*\u2022\u00b7]|\d{1,3}[.)])\s+")
_END = re.compile(r"[.!?:][\"')\]\u201d\u2019]*$")


def reflow(text: str) -> str:
    """PDFs break lines where the page ends, not where sentences or paragraphs do. Re-join lines inside a paragraph and keep list items,
    sentence-ending lines and blank-line paragraph breaks. A line that ends in a hyphen is joined to the next WITHOUT a space and the
    hyphen is KEPT ("esti-mated", "post-war"): without a dictionary there is no telling a split word from a real compound, and
    silently deleting characters from a source is worse than leaving a visible hyphen."""
    blocks = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        if not lines:
            continue
        out = [lines[0]]
        for ln in lines[1:]:
            prev = out[-1]
            if _ITEM.match(ln):
                out.append(ln)                                              # a new list item
            elif prev.endswith("-") and len(prev) > 1 and prev[-2].isalpha():
                out[-1] = prev + ln                                         # esti- / mated  ->  esti-mated
            elif _END.search(prev) and not ln[0].islower():
                out.append(ln)                                              # a sentence ended on this line
            else:
                out[-1] = prev + " " + ln                                   # an ordinary wrapped line
        blocks.append("\n".join(out))
    return "\n\n".join(blocks)


def _date(raw: str | None) -> str | None:
    m = re.match(r"D?:?(\d{4})(\d{2})?(\d{2})?", raw or "")
    if not m:
        return None
    y, mo, d = m.groups()
    return "-".join(p for p in (y, mo, d) if p) if mo and d else y


def extract_pdf(data: bytes, *, timeout_s: float = 20.0, max_pages: int = MAX_PAGES, worker_code: str | None = None) -> PdfText | PdfFailure:
    """`worker_code` exists for tests (a hanging or lying worker); production always uses WORKER."""
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", worker_code or WORKER, str(max_pages)], input=data, capture_output=True,
                              timeout=timeout_s, env=CHILD_ENV, check=False)
    except subprocess.TimeoutExpired:
        return PdfFailure("pdf_timeout", f"the PDF reader did not finish within {timeout_s:g}s and was killed")
    except OSError as e:
        return PdfFailure("pdf_unreadable", f"could not start the PDF reader: {type(e).__name__}")
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
        return PdfFailure("pdf_unreadable", f"the PDF reader exited with code {proc.returncode}: {tail[0][:150]}")
    try:
        msg = json.loads(proc.stdout)
    except ValueError:
        return PdfFailure("pdf_unreadable", "the PDF reader returned something that was not JSON")
    if not isinstance(msg, dict):
        return PdfFailure("pdf_unreadable", "the PDF reader returned an unexpected shape")
    if not msg.get("ok"):
        reason = msg.get("reason")
        return PdfFailure(reason if reason in REASONS else "pdf_unreadable", str(msg.get("detail") or "")[:200] or None)
    texts, pages, used = msg.get("texts"), msg.get("pages"), msg.get("used")
    if not (isinstance(texts, list) and all(isinstance(t, str) for t in texts) and isinstance(pages, int) and isinstance(used, int)):
        return PdfFailure("pdf_unreadable", "the PDF reader returned an unexpected shape")
    text = reflow("\n\n".join(t for t in texts if t.strip()))[:MAX_TEXT_CHARS]
    if not text.strip():
        return PdfFailure("pdf_no_text", f"{pages} page(s), none with a text layer (scanned images?)")
    str_or_none = lambda v: v if isinstance(v, str) and v.strip() else None  # noqa: E731
    return PdfText(pages, used, text, str_or_none(msg.get("title")), str_or_none(msg.get("author")), _date(str_or_none(msg.get("created"))))
