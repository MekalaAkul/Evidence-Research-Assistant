"""PDF text extraction. The parser runs in a child process: PDFs are untrusted, parsers hang and crash on them, and a parser bug
must not be able to read our API keys, so the child is killable, memory-limited and started with an empty environment."""
import textwrap
import time

import pytest

from research_assistant.web.extract import ExtractedDoc, ExtractionFailure, extract_document
from research_assistant.web.pdf import PdfFailure, PdfText, extract_pdf, reflow
from web_fixtures import PARAS, fetched, hit, make_pdf, markdown_article


def wrap(p, width=78):
    return textwrap.wrap(p, width)


def squash(s):
    return " ".join(s.split())


@pytest.fixture(scope="module")
def two_page_pdf():
    return make_pdf([wrap(PARAS[0]) + wrap(PARAS[1]), wrap(PARAS[2]) + wrap(PARAS[3])])


def test_a_real_pdf_is_read_page_by_page(two_page_pdf):
    r = extract_pdf(two_page_pdf)
    assert isinstance(r, PdfText) and (r.pages, r.used) == (2, 2)
    assert all(squash(PARAS[i]) in squash(r.text) for i in range(4))
    assert r.text.index(PARAS[1][:30]) < r.text.index(PARAS[2][:30])             # pages stay in order


def test_a_blank_pdf_has_no_text():
    r = extract_pdf(make_pdf([[]]))
    assert isinstance(r, PdfFailure) and r.reason == "pdf_no_text"


def test_a_password_protected_pdf_is_refused():
    r = extract_pdf(make_pdf([["Secret words on the only page of this file."]], encrypt="hunter2"))
    assert isinstance(r, PdfFailure) and r.reason == "pdf_encrypted"


@pytest.mark.parametrize("data", [b"%PDF-1.7\nthis is not really a pdf at all", b"plain old bytes", b"", b"%PDF-" + b"\x00" * 500])
def test_a_broken_pdf_is_a_failure_not_a_crash(data):
    r = extract_pdf(data)
    assert isinstance(r, PdfFailure) and r.reason in ("pdf_unreadable", "pdf_no_text")


def test_only_the_first_sixty_pages_are_read():
    r = extract_pdf(make_pdf([[f"Page {i} carries its own distinct sentence about the delta."] for i in range(1, 66)]))
    assert isinstance(r, PdfText) and (r.pages, r.used) == (65, 60)
    assert "Page 60 carries" in r.text and "Page 61 carries" not in r.text


def test_a_parser_that_hangs_is_killed_on_time():
    t0 = time.perf_counter()
    r = extract_pdf(b"%PDF-1.4", timeout_s=0.5, worker_code="import time\ntime.sleep(60)")
    assert isinstance(r, PdfFailure) and r.reason == "pdf_timeout" and time.perf_counter() - t0 < 10


@pytest.mark.parametrize("code", ["import sys\nsys.exit(3)", "print('not json')", "print('[1, 2, 3]')", "raise RuntimeError('boom')"])
def test_a_parser_that_crashes_or_lies_is_a_failure(code):
    r = extract_pdf(b"%PDF-1.4", worker_code=code)
    assert isinstance(r, PdfFailure) and r.reason == "pdf_unreadable"


def test_the_parser_starts_with_an_empty_environment_so_it_cannot_read_our_keys(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-" + "s" * 40)
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-" + "s" * 40)
    code = ("import os, json\nprint(json.dumps({'ok': True, 'pages': 1, 'used': 1, 'texts': ['ENV:' + ','.join(os.environ)], "
            "'title': None, 'author': None, 'created': None}))")
    r = extract_pdf(b"%PDF-1.4", worker_code=code)
    assert isinstance(r, PdfText) and r.text.startswith("ENV:")
    names = set(r.text[4:].split(",")) - {""}
    assert names <= {"LC_ALL", "LC_CTYPE"} and not any("KEY" in n or "NVIDIA" in n or "TAVILY" in n for n in names)


# ---- reflow: PDFs are hard-wrapped, and a hard-wrapped line is not a paragraph -----------------------------------------------------
def test_reflow_joins_wrapped_lines_and_keeps_paragraph_breaks():
    assert reflow("The drought was long and\nsevere across the whole delta\n\nA second paragraph starts here.") == \
        "The drought was long and severe across the whole delta\n\nA second paragraph starts here."


def test_reflow_joins_a_word_split_at_a_hyphen_but_never_deletes_the_hyphen():
    """Without a dictionary a split word (esti-mated) cannot be told from a real compound (post-war), so no character is removed."""
    assert reflow("grain yields fell by an esti-\nmated third in that year") == "grain yields fell by an esti-mated third in that year"
    assert reflow("the post-\nwar years and the Orsolya-\nDelta region") == "the post-war years and the Orsolya-Delta region"


def test_reflow_does_not_treat_a_spaced_dash_as_a_split_word():
    assert reflow("the harvest fell -\nand then recovered") == "the harvest fell - and then recovered"


def test_reflow_keeps_one_sentence_per_line_when_a_line_ends_a_sentence():
    assert reflow("The first sentence ends here.\nThe second begins on a new line") == "The first sentence ends here.\nThe second begins on a new line"


def test_reflow_keeps_list_items_on_their_own_lines():
    assert reflow("- Dry years cut the harvest\n- New pumps raised yields\n1. A numbered point\n2. Another") == \
        "- Dry years cut the harvest\n- New pumps raised yields\n1. A numbered point\n2. Another"


# ---- through extract_document ---------------------------------------------------------------------------------------------------------
def test_a_fetched_pdf_becomes_a_document(two_page_pdf):
    d = extract_document(fetched(two_page_pdf, kind="pdf"))
    assert isinstance(d, ExtractedDoc) and d.extraction == "direct_pdf" and d.pages == 2 and d.quality >= 0.7
    assert squash(PARAS[2]) in squash(d.text) and "\x00" not in d.text


def test_a_pdf_with_no_text_falls_back_to_the_providers_text_and_says_why():
    d = extract_document(fetched(make_pdf([[]]), kind="pdf"), hit(raw_content=markdown_article()))
    assert isinstance(d, ExtractedDoc) and d.extraction == "provider_text" and ("direct_pdf", "pdf_no_text") in d.attempts


def test_a_scanned_pdf_with_nothing_else_to_use_is_a_clear_failure():
    r = extract_document(fetched(make_pdf([[]]), kind="pdf"))
    assert isinstance(r, ExtractionFailure) and r.reason == "pdf_no_text"


def test_truncation_to_sixty_pages_is_recorded_in_the_notes():
    pdf = make_pdf([wrap(PARAS[i % 10] + f" Page marker {i}.") for i in range(65)])
    d = extract_document(fetched(pdf, kind="pdf"))
    assert isinstance(d, ExtractedDoc) and d.pages == 65 and "pdf_pages_truncated:60/65" in d.quality_notes
