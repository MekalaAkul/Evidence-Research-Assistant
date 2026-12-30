"""BM25: the cheap lexical score that decides which passages are worth the reranker's time.

Hand-written (blueprint decision) so every number can be read. It is only a PREFILTER: it knows nothing about meaning, so a
paraphrase scores low. That is why the prefilter is generous (the reranker, not BM25, decides what is relevant).

  score(q, d) = sum over distinct query terms t of  idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avglen))
  idf(t)      = ln(1 + (N - n + 0.5) / (n + 0.5))      never negative, even for a word that is in every document

Tokens: lower-case words and numbers (1.8 and 2020 stay), a light stop-word list (negations are kept: "not" changes a meaning).
`tokenize` returns whole words; BM25 matches on `stem()` of each, a light suffix-stripper (scavenging, scavenger and scavenged
meet at "scaveng"), because a paraphrase often uses another form of the same word. It is crude on purpose and only a prefilter
step: a wrong merge costs a little ranking noise, and the reranker still decides relevance. Citation markers such as ^12 or ^3,4 are removed first (Phase C note): they are in the stored passage but are
not content.
"""
import math
import re
from collections import Counter

STOPWORDS = frozenset(
    "a an and are as at be been but by for from had has have he her his i if in into is it its of on or our she so than that the "
    "their them then there these they this those to was we were what when where which who whom why will with you your".split())

_MARKER = re.compile(r"\^\d[\d,\u2013\-]*")
CITATION_MARKER = _MARKER                         # public: ground.py ignores these markers when it compares numbers
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_POSSESSIVE = re.compile(r"['\u2019]s\b")
_TOKEN = re.compile(r"[^\W_]+(?:\.[0-9]+)*")


def tokenize(text: str) -> list[str]:
    t = _MARKER.sub(" ", text.lower())
    t = _THOUSANDS.sub("", t)                         # 1,000 and 1000 are the same number
    t = _POSSESSIVE.sub("", t).replace("'", "").replace("\u2019", "")
    return [w for w in _TOKEN.findall(t) if w not in STOPWORDS]


_UNSTEMMED = frozenset({"never", "neither", "nor", "without", "cannot"})      # negations stay as written


def _has_vowel(w: str) -> bool:
    return any(c in "aeiouy" for c in w)


def stem(word: str) -> str:
    """A light suffix-stripper: plurals, -ing, -ed, -er(s) and a final -e, so forms of one word share a stem. Numbers (anything with
    a digit), negations and words of 3 letters or fewer are returned unchanged; words ending -ss, -us or -is are not treated as plurals."""
    w = word
    if len(w) <= 3 or w in _UNSTEMMED or any(c.isdigit() for c in w):
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("sses", "xes", "zes", "ches", "shes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    for suffix in ("ing", "ed", "ers", "er"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3 and _has_vowel(w[:-len(suffix)]):
            w = w[:-len(suffix)]
            if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":      # running -> run, stopped -> stop
                w = w[:-1]
            break
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self._tf = [Counter(map(stem, tokenize(d))) for d in docs]
        self._len = [sum(c.values()) for c in self._tf]
        self._avg = (sum(self._len) / len(docs)) if docs else 0.0
        df: Counter = Counter()
        for c in self._tf:
            df.update(c.keys())
        n_docs = len(docs)
        self._idf = {t: math.log(1 + (n_docs - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: str) -> list[float]:
        """One score per document, in input order. 0.0 when nothing matches. Repeating a word in the query does not count twice."""
        terms = [t for t in dict.fromkeys(map(stem, tokenize(query))) if t in self._idf]
        out = []
        for tf, dl in zip(self._tf, self._len):
            norm = self.k1 * (1 - self.b + self.b * dl / self._avg) if self._avg else self.k1
            out.append(sum(self._idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in terms if t in tf))
        return out
