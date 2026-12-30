"""Chunking: an ExtractedDoc becomes passages, each an exact slice of the document (blueprint invariant I6) that never crosses
a heading. Passages are what gets ranked and quoted, so what matters here is that nothing is lost, nothing is invented, and the
sizes are sane."""
import functools
import re
import textwrap

import pytest

from research_assistant.web.chunk import (HARD_MAX, MIN_WORDS, TARGET_MAX, TARGET_MIN, Passage, chunk_document, count_words,
                                         split_sentences)
from research_assistant.web.extract import ExtractedDoc, extract_document
from web_fixtures import PARAS, article_html, fetched, hit, make_pdf, markdown_article, sha

URL = "https://example.org/delta"
HEADING = re.compile(r"^#{1,6}\s+\S")


def doc_of(text: str) -> ExtractedDoc:
    return ExtractedDoc(URL, text, None, None, None, None, "provider_text", 1.0, (), (), None, sha(text), ())


words = count_words      # the chunker's own measure: pipes and separator rows of a table do not count as words


def sentence(i: int) -> str:
    """19 words, different for every i."""
    return f"Gauge {i} logged {10 + i} readings near the eastern channel and the crew noted {20 + i} unusual changes in the water."


def para(n_sentences: int, start: int = 0) -> str:
    return " ".join(sentence(start + i) for i in range(n_sentences))


# ---- sentences ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("Dr. Smith arrived late. He left early.", ["Dr. Smith arrived late.", "He left early."]),
    ("The tools (e.g. a saw) were old. They broke.", ["The tools (e.g. a saw) were old.", "They broke."]),
    ("Smith et al. found a 3.5 percent rise. Jones disagreed.", ["Smith et al. found a 3.5 percent rise.", "Jones disagreed."]),
    ("J. R. R. Tolkien wrote it. It sold well.", ["J. R. R. Tolkien wrote it.", "It sold well."]),
    ("The war ended in 1999. The peace lasted.", ["The war ended in 1999.", "The peace lasted."]),
    ("See Fig. 3 for details. The effect is small.", ["See Fig. 3 for details.", "The effect is small."]),
    ("It cost approx. 5 million. Nobody paid.", ["It cost approx. 5 million.", "Nobody paid."]),
    ('He said "stop." Then he left.', ['He said "stop."', "Then he left."]),
    ("Is it true? Yes! It is.", ["Is it true?", "Yes!", "It is."]),
    ("The collapse followed.[12] Later came recovery.[13][14] Done.", ["The collapse followed.[12]", "Later came recovery.[13][14]", "Done."]),
    ("Wait... Then it began.", ["Wait...", "Then it began."]),
    ("The U.S. Army arrived. It stayed.", ["The U.S. Army arrived.", "It stayed."]),
    ("Prof. Lee and Mr. Kim met Mrs. Zhao on Jan. 5 in St. Louis. They talked.",
     ["Prof. Lee and Mr. Kim met Mrs. Zhao on Jan. 5 in St. Louis.", "They talked."]),
    ("- Pollen cores show drying\n- Lake levels fell", ["- Pollen cores show drying", "- Lake levels fell"]),
    ("1. First item here\n2. Second item here", ["1. First item here", "2. Second item here"]),
    ("No terminal punctuation at all", ["No terminal punctuation at all"]),
    ("The value rose to 3.5 and fell. Then it held.", ["The value rose to 3.5 and fell.", "Then it held."]),
    ("We bought bread, butter, etc. and left. Next day came.", ["We bought bread, butter, etc. and left.", "Next day came."]),
    ("He paused... and then spoke. It worked.", ["He paused... and then spoke.", "It worked."]),
    ("Prices rose vs. last year. Costs fell.", ["Prices rose vs. last year.", "Costs fell."]),
    ("   Leading and trailing space.   Next one.  ", ["Leading and trailing space.", "Next one."]),
])
def test_sentence_splitting(text, expected):
    got = split_sentences(text)
    assert [text[s:e] for s, e in got] == expected


@pytest.mark.parametrize("text", ["", "   ", "\n\n", "One.", "A. B. C. D. E.", "x" * 300, "Trailing newline.\n", "e.g. i.e. et al. etc."])
def test_sentence_offsets_are_exact_and_cover_all_the_non_blank_text(text):
    spans = split_sentences(text)
    assert all(0 <= s < e <= len(text) and text[s:e] == text[s:e].strip() for s, e in spans)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert "".join(text[s:e] for s, e in spans).replace(" ", "").replace("\n", "") == text.replace(" ", "").replace("\n", "")


# ---- shape ---------------------------------------------------------------------------------------------------------------------------
def test_nothing_in_nothing_out():
    assert chunk_document(doc_of(""), URL) == []
    assert chunk_document(doc_of("# Only a heading\n\n## And another"), URL) == []


def test_a_passage_is_an_exact_slice_and_carries_its_context():
    text = "# Delta\n\n## Salt\n\n" + para(8)
    ps = chunk_document(doc_of(text), URL, source_id="S4")
    assert ps and all(isinstance(p, Passage) and text[p.start:p.end] == p.text and p.source_id == "S4" for p in ps)
    assert ps[0].heading_path == ("Delta", "Salt")
    assert ps[0].context().startswith("Delta > Salt\n") and ps[0].context().endswith(ps[0].text)
    assert "Salt" not in ps[0].text                       # the heading is context, never quotable text


def test_heading_paths_follow_the_nesting():
    text = "\n\n".join(["Intro text before any heading is fine and long enough to stand alone as a passage here today.",
                        "# A", para(2), "## B", para(2, 5), "### C", para(2, 9), "## D", para(2, 13), "# E", para(2, 17)])
    paths = [p.heading_path for p in chunk_document(doc_of(text), URL)]
    assert paths == [(), ("A",), ("A", "B"), ("A", "B", "C"), ("A", "D"), ("E",)]


def test_a_passage_never_crosses_a_heading_even_when_the_sections_are_tiny():
    text = "\n\n".join(["# A", "Short one here.", "# B", "Short two here.", "# C", "Short three here."])
    ps = chunk_document(doc_of(text), URL)
    assert [p.text for p in ps] == ["Short one here.", "Short two here.", "Short three here."]


def test_small_paragraphs_in_one_section_are_merged_up_to_the_minimum():
    text = "# A\n\n" + "\n\n".join(f"This is short paragraph number {i} with a few more words." for i in range(4))
    ps = chunk_document(doc_of(text), URL)
    assert len(ps) == 1 and words(ps[0].text) >= MIN_WORDS and ps[0].text.count("\n\n") == 3


def test_a_tiny_section_is_kept_not_thrown_away():
    ps = chunk_document(doc_of("# A\n\nThe reservoir holds 8 million cubic metres."), URL)
    assert [p.text for p in ps] == ["The reservoir holds 8 million cubic metres."] and words(ps[0].text) < MIN_WORDS


def test_sizes_stay_inside_the_limits():
    text = "# T\n\n" + "\n\n".join(para(3, 3 * i) for i in range(20))
    ps = chunk_document(doc_of(text), URL)
    sizes = [words(p.text) for p in ps]
    assert max(sizes) <= HARD_MAX and all(s >= TARGET_MIN - 20 for s in sizes[:-1])
    assert sorted(sizes)[len(sizes) // 2] <= TARGET_MAX + 20 and len(ps) >= 5


def test_a_leftover_under_the_minimum_joins_the_previous_passage_when_it_fits():
    text = "# T\n\n" + para(9) + "\n\n" + "A closing remark that adds just twelve more words to it."   # 171 words, then 11
    ps = chunk_document(doc_of(text), URL)
    assert len(ps) == 1 and ps[0].text.endswith("to it.") and words(ps[0].text) == 182    # 182 > 180, so it was a leftover, then merged back


def test_a_paragraph_that_has_to_be_split_overlaps_by_exactly_one_sentence():
    text = "# T\n\n" + para(40)
    ps = chunk_document(doc_of(text), URL)
    assert len(ps) >= 3
    for a, b in zip(ps, ps[1:]):
        sa, sb = split_sentences(a.text), split_sentences(b.text)
        last_of_a = a.text[sa[-1][0]:sa[-1][1]]
        assert b.text[sb[0][0]:sb[0][1]] == last_of_a                   # the overlap sentence
        assert b.text[sb[1][0]:sb[1][1]] != a.text[sa[-2][0]:sa[-2][1]]  # and only that one


def test_passages_split_at_a_paragraph_boundary_do_not_overlap():
    text = "# T\n\n" + "\n\n".join(para(5, 5 * i) for i in range(3))     # three paragraphs of ~105 words
    ps = chunk_document(doc_of(text), URL)
    assert len(ps) >= 2 and all(a.end <= b.start for a, b in zip(ps, ps[1:]))


def test_one_enormous_sentence_is_cut_at_word_boundaries_into_exact_slices():
    big = " ".join(f"word{i}" for i in range(500))
    text = "# T\n\n" + big
    ps = chunk_document(doc_of(text), URL)
    assert len(ps) >= 3 and all(words(p.text) <= HARD_MAX and text[p.start:p.end] == p.text for p in ps)
    assert [w for p in ps for w in p.text.split()] == big.split()          # every word, once, in order: a hard cut does not overlap


# ---- tables ---------------------------------------------------------------------------------------------------------------------------
def table(n_rows: int) -> str:
    return "| Station | Salt (g/l) | Month |\n|---|---|---|\n" + "\n".join(f"| Gauge {i} | {1 + i / 10:.1f} | month {i % 12 + 1} |" for i in range(n_rows))


def test_a_small_table_stays_whole_header_and_all():
    text = "# T\n\n" + para(2) + "\n\n" + table(4)
    ps = chunk_document(doc_of(text), URL)
    assert len(ps) == 1 and "| Station | Salt (g/l) | Month |" in ps[0].text and ps[0].text.endswith("| Gauge 3 | 1.3 | month 4 |") and ps[0].header == ""


def test_a_table_is_measured_in_words_not_in_pipes():
    """35 rows of 5 words are 175 words but 315 whitespace-separated tokens (the pipes). It fits, so it stays whole."""
    text = "# T\n\n" + table(35)
    ps = chunk_document(doc_of(text), URL)
    assert len(ps) == 1 and ps[0].words == 4 + 35 * 5 and len(ps[0].text.split()) > HARD_MAX


def test_a_big_table_splits_on_rows_with_the_header_shown_but_not_quoted():
    text = "# T\n\n" + table(120)
    ps = chunk_document(doc_of(text), URL)
    assert len(ps) >= 3 and all(words(p.text) <= HARD_MAX for p in ps)
    assert all(p.header == "| Station | Salt (g/l) | Month |\n|---|---|---|" for p in ps)
    assert all("| Station |" not in p.text and "|---|" not in p.text for p in ps)        # the header is display-only
    assert all(p.context().startswith("T\n") and p.context().endswith(p.header + "\n" + p.text) for p in ps)
    rows = [l for p in ps for l in p.text.split("\n")]
    assert rows == [f"| Gauge {i} | {1 + i / 10:.1f} | month {i % 12 + 1} |" for i in range(120)]          # every row exactly once, in order


def test_table_rows_are_never_merged_with_prose():
    text = "# T\n\n" + table(120) + "\n\n" + "Afterwards the survey team wrote up the result in a short note for the district office."
    ps = chunk_document(doc_of(text), URL)
    assert not any("| Gauge" in p.text and "Afterwards" in p.text for p in ps)


# A web page can put ALL its prose in one table cell (found on National Park Service pages in Phase E: the whole page became a "header",
# which is displayed but never quoted, so the page vanished and only "Last updated" survived).
def one_row_table(n_sentences: int) -> str:
    return "| " + para(n_sentences) + " |"


def test_a_one_row_table_of_prose_is_chunked_like_prose_and_nothing_is_lost():
    text = "# T\n\n" + one_row_table(40) + "\n\nLast updated: May 7, 2018"
    ps = chunk_document(doc_of(text), URL)
    assert all(p.header == "" for p in ps)                                      # no separator row means no header
    assert all(words(p.text) <= HARD_MAX for p in ps) and len(ps) >= 4
    for i in range(40):
        assert any(sentence(i) in p.text for p in ps), i                         # every sentence is quotable, whole
    cut = [p for p in ps if "Gauge" in p.text]
    assert all(p.text.rstrip().endswith((".", "|")) for p in cut)                # cut between sentences, not mid-sentence
    assert not any(p.text.startswith("|") for p in cut) and not any(p.text.rstrip().endswith(" |") for p in cut)   # the cell's outer pipes are not text
    assert all(text[p.start:p.end] == p.text for p in ps)


def test_a_table_without_a_separator_row_has_no_header_to_hide():
    rows = "\n".join(f"| {sentence(i)} | note {i} |" for i in range(40))
    ps = chunk_document(doc_of("# T\n\n" + rows), URL)
    assert all(p.header == "" for p in ps) and sum(sentence(i) in p.text for p in ps for i in range(40)) >= 40


def test_one_row_table_with_one_enormous_sentence_falls_back_to_word_pieces():
    big = "| " + " ".join(f"word{i}" for i in range(500)) + ". |"
    ps = chunk_document(doc_of("# T\n\n" + big), URL)
    assert len(ps) >= 3 and all(words(p.text) <= HARD_MAX for p in ps)
    assert "word0" in ps[0].text and "word499" in ps[-1].text


def test_a_header_only_table_whose_cells_hold_the_prose_is_not_swallowed_as_its_own_header():
    text = "# T\n\n" + one_row_table(40) + "\n|---|"
    ps = chunk_document(doc_of(text), URL)
    assert all(p.header == "" for p in ps) and all(sentence(i) in "".join(p.text for p in ps) for i in range(40))


# ---- identity -------------------------------------------------------------------------------------------------------------------------
def test_cid_is_short_stable_and_depends_on_where_and_what():
    text = "# T\n\n" + para(8)
    a, b = chunk_document(doc_of(text), URL)[0], chunk_document(doc_of(text), URL)[0]
    other_url = chunk_document(doc_of(text), "https://other.example/x")[0]
    shifted = chunk_document(doc_of("# T\n\nExtra opening paragraph here. \n\n" + para(8)), URL)
    assert re.fullmatch(r"c-[0-9a-f]{10}", a.cid) and a.cid == b.cid and a.cid != other_url.cid
    assert a.cid not in {p.cid for p in shifted}


def test_the_source_id_does_not_change_the_fingerprint():
    text = "# T\n\n" + para(8)
    assert chunk_document(doc_of(text), URL, source_id="S1")[0].cid == chunk_document(doc_of(text), URL, source_id="S9")[0].cid


# ---- properties over real extracted documents ----------------------------------------------------------------------------------------
@functools.cache
def real_docs() -> tuple[ExtractedDoc, ...]:
    pdf = make_pdf([[line for p in PARAS[:5] for line in textwrap.wrap(p, 78)]])
    big_table_md = "# Survey\n\n" + PARAS[0] + "\n\n## Data\n\n" + table(90) + "\n\n" + PARAS[1] + "\n\n" + table(5) + "\n\n" + PARAS[2]
    sources = [extract_document(fetched(article_html())), extract_document(fetched(article_html(references=False))),
               extract_document(None, hit(raw_content=markdown_article())), extract_document(None, hit(raw_content=big_table_md)),
               extract_document(fetched("\n\n".join(PARAS), kind="text")), extract_document(fetched(pdf, kind="pdf"))]
    assert all(isinstance(d, ExtractedDoc) for d in sources), sources
    return tuple(sources)


@pytest.mark.parametrize("i", range(6))
def test_every_passage_of_every_real_document_obeys_the_invariants(i):
    d = real_docs()[i]
    ps = chunk_document(d, URL)
    assert ps and len({p.cid for p in ps}) == len(ps)
    assert [p.start for p in ps] == sorted(p.start for p in ps)
    for p in ps:
        assert d.text[p.start:p.end] == p.text and p.text == p.text.strip() and words(p.text) <= HARD_MAX            # I6
        assert not any(HEADING.match(line) for line in p.text.split("\n")), p.text[:80]                           # never crosses a heading
    assert ps == chunk_document(d, URL)                                                                              # deterministic


@pytest.mark.parametrize("i", range(6))
def test_no_content_is_lost_in_chunking(i):
    d = real_docs()[i]
    covered = bytearray(len(d.text))
    ps = chunk_document(d, URL)
    shown_not_quoted = {l for p in ps for l in p.header.split("\n") if l}      # a split table's header: displayed with every part, quoted by none
    for p in ps:
        covered[p.start:p.end] = b"\x01" * (p.end - p.start)
    pos = 0
    for line in d.text.split("\n"):
        if line.strip() and not HEADING.match(line) and line not in shown_not_quoted:
            assert all(covered[pos + k] or c == " " for k, c in enumerate(line)), f"lost: {line[:60]}"
        pos += len(line) + 1
