"""Cheap, dependency-free checks on model output text."""
import unicodedata

MIN_WORDS = 30          # too short to judge
REPEAT_THRESHOLD = 0.8  # real loop scored 0.99, prose ~0.02; templated-but-legit text scored ~0.5, so stay well above that
MIN_CHARS_FOR_VISIBLE = 200   # shorter than this, a few stray invisible characters prove nothing
MIN_VISIBLE_RATIO = 0.5       # a long reply that is mostly invisible characters is a runaway, not an answer


def _invisible(ch: str) -> bool:
    """Format characters (zero-width joiners, direction marks...) and control characters. Layout whitespace is NOT invisible."""
    cat = unicodedata.category(ch)
    return cat == "Cf" or (cat == "Cc" and ch not in "\n\r\t")


def visible_text(text: str) -> str:
    return "".join(ch for ch in text if not _invisible(ch))


def visible_ratio(text: str) -> float:
    """Fraction of characters that are not format/control characters. 1.0 for ordinary text and for the empty string."""
    if not text:
        return 1.0
    return sum(not _invisible(ch) for ch in text) / len(text)


def repetition_ratio(text: str) -> float:
    """Fraction of word 3-grams that duplicate an earlier one. ~0 for prose; ~0.9 for 'K. K. K. K. ...'.
    Invisible characters are stripped first, so they can neither hide a loop nor make distinct words look different."""
    words = visible_text(text).split()
    grams = list(zip(words, words[1:], words[2:]))
    if len(words) < MIN_WORDS or not grams:
        return 0.0
    return 1 - len(set(grams)) / len(grams)


def looks_repetitive(text: str) -> bool:
    """A word loop, or (Phase 0, Super VL: ~1,950 U+200E/U+200F marks, 70 s) a long reply that is mostly invisible
    characters. The second case is one giant 'word' to split(), so the first test alone scores it 0.0."""
    if len(text) >= MIN_CHARS_FOR_VISIBLE and visible_ratio(text) < MIN_VISIBLE_RATIO:
        return True
    return repetition_ratio(text) > REPEAT_THRESHOLD
