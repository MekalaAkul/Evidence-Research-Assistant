from research_assistant.checks import looks_repetitive, repetition_ratio, visible_ratio
from helpers import FIXTURES


def test_real_repetition_loop_is_detected():
    t = (FIXTURES / "repetition_loop.txt").read_text()
    assert repetition_ratio(t) > 0.9 and looks_repetitive(t)


def test_real_honest_refusal_is_not_flagged():
    assert not looks_repetitive((FIXTURES / "normal_citations.txt").read_text())


def test_real_generated_report_is_not_flagged():
    t = (FIXTURES / "real_report.json").read_text()
    assert len(t.split()) > 200 and not looks_repetitive(t)


def test_short_texts_are_never_judged():
    assert repetition_ratio("K. " * 10) == 0.0 and repetition_ratio("") == 0.0


def test_all_distinct_words_score_zero():
    assert repetition_ratio(" ".join(f"w{i}" for i in range(200))) == 0.0


def test_a_hundred_identical_words_is_repetitive():
    assert looks_repetitive("blah " * 100)


def test_templated_but_legitimate_text_is_not_flagged():
    """Boundary guard: lists and reports legitimately reuse phrasing (these score ~0.5). A threshold set too
    low would withhold token budget from a perfectly good long answer."""
    numbered = "\n".join(f"{i}. The city of site-{i} was destroyed around 1200 BCE, according to the findings."
                         for i in range(1, 9))
    assert 0.3 < repetition_ratio(numbered) < 0.8 and not looks_repetitive(numbered)


def test_a_clear_but_not_extreme_loop_is_still_flagged():
    """Boundary guard the other way: a 20-word block repeated 10x (ratio ~0.9) must be caught, so the
    threshold cannot drift up to where only the most extreme loops count."""
    block = " ".join(f"word{i}" for i in range(20))
    text = " ".join([block] * 10)
    assert 0.85 < repetition_ratio(text) < 0.95 and looks_repetitive(text)


# ---- Phase 0: Super VL once emitted ~1,950 U+200E/U+200F marks. They are not whitespace, so the whole flood is
# ---- one "word" and the old ratio scored it 0.0. -------------------------------------------------------------------
FLOOD = (FIXTURES / "invisible_flood.txt").read_text(encoding="utf-8")


def test_the_real_invisible_flood_is_detected():
    assert len(FLOOD.split()) < 30 and repetition_ratio(FLOOD) == 0.0     # the old blind spot, stated plainly
    assert visible_ratio(FLOOD) < 0.2 and looks_repetitive(FLOOD)


def test_visible_ratio_basics():
    assert visible_ratio("") == 1.0 and visible_ratio("hello world") == 1.0
    assert visible_ratio("ab\u200b\u200b") == 0.5 and visible_ratio("\x00\x01") == 0.0
    assert visible_ratio("tab\tand\nnewline kept") == 1.0         # layout whitespace is not "invisible"


def test_invisible_characters_do_not_hide_a_real_word_loop():
    """100 copies of "blah", each wearing a DIFFERENT pair of invisible characters, so as raw text every word is distinct
    and only stripping them reveals the loop. (Suffixes are short enough that the text is still mostly visible.)"""
    cf = [chr(c) for c in (0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064,
                           0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069)]
    looped = " ".join("blah" + cf[i % 19] + cf[(i // 19) % 19] for i in range(100))
    assert len(set(looped.split())) == 100 and visible_ratio(looped) > 0.5   # distinct as raw words; not an invisible flood
    assert repetition_ratio(looped) > 0.9 and looks_repetitive(looped)


def test_invisible_characters_do_not_inflate_the_score_of_normal_prose():
    prose = " ".join(f"w\u200d{i}" for i in range(200))
    assert repetition_ratio(prose) == 0.0 and not looks_repetitive(prose)


def test_a_short_burst_of_invisible_characters_is_not_judged():
    assert not looks_repetitive("\u200e" * 150)      # under 200 characters: too little to call


def test_text_with_some_invisible_characters_is_fine_but_mostly_invisible_is_not():
    some = " ".join(f"family{i}\u200d\U0001f468\u200d\U0001f469" for i in range(60))   # emoji joined by ZWJ, all distinct
    assert 0.5 < visible_ratio(some) < 1.0 and not looks_repetitive(some)
    mostly = "x" + "\u200f" * 300
    assert looks_repetitive(mostly)
