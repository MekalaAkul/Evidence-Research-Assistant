"""Cheap, dependency-free checks on model output text."""

MIN_WORDS = 30          # too short to judge
REPEAT_THRESHOLD = 0.8  # real loop scored 0.99, prose ~0.02; templated-but-legit text scored ~0.5, so stay well above that


def repetition_ratio(text: str) -> float:
    """Fraction of word 3-grams that duplicate an earlier one. ~0 for prose; ~0.9 for 'K. K. K. K. ...'."""
    words = text.split()
    grams = list(zip(words, words[1:], words[2:]))
    if len(words) < MIN_WORDS or not grams:
        return 0.0
    return 1 - len(set(grams)) / len(grams)


def looks_repetitive(text: str) -> bool:
    return repetition_ratio(text) > REPEAT_THRESHOLD
