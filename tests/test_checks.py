from research_assistant.checks import looks_repetitive, repetition_ratio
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
