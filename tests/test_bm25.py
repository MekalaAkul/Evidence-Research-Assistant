import pytest
import math

from research_assistant.web.bm25 import BM25, STOPWORDS, stem, tokenize


def test_tokenize_lowercases_and_drops_stopwords_but_keeps_numbers():
    assert tokenize("The Glacier retreated by 1.8 km in 2020") == ["glacier", "retreated", "1.8", "km", "2020"]


def test_citation_markers_are_not_tokens():
    # Phase C note: "^12", "^3,4" and "^5-7" are superscript citation markers, not content
    assert tokenize("drought struck^12 and famine^3,4 followed^5-7 soon") == ["drought", "struck", "famine", "followed", "soon"]
    assert tokenize("10^6 people") == ["10", "people"]   # an exponent looks like a marker and goes too: rare, and harmless for ranking


def test_punctuation_splits_words_and_apostrophes_do_not_make_new_words():
    assert tokenize("river-delta, (silt) -- flood's end") == ["river", "delta", "silt", "flood", "end"]


def test_stopwords_are_light():
    assert "the" in STOPWORDS and "of" in STOPWORDS
    assert "not" not in STOPWORDS and "no" not in STOPWORDS     # negation changes meaning, keep it
    assert len(STOPWORDS) < 80


def test_a_matching_document_outscores_a_non_matching_one():
    docs = ["silt carried by the river builds the delta", "volcanic ash covered the island", "tea is grown in the hills"]
    s = BM25(docs).scores("river delta silt")
    assert s[0] > 0 and s[1] == 0 and s[2] == 0


def test_rare_terms_weigh_more_than_common_ones():
    docs = ["delta delta delta flood", "delta flood", "delta flood", "delta flood", "silt"]
    idx = BM25(docs)
    assert idx.scores("silt")[4] > idx.scores("delta")[1]


def test_term_frequency_saturates_and_length_is_normalised():
    short = "river"
    long_ = "river " + "word " * 200
    repeated = "river " * 5
    s = BM25([short, long_, repeated, "other text entirely"]).scores("river")
    assert s[0] > s[1]                    # same one occurrence, but the longer document is diluted
    assert s[2] > s[0] and s[2] < 5 * s[0]  # more occurrences help, with diminishing returns


def test_exact_formula_for_one_term():
    # N=2, n=1: idf = ln(1 + (2-1+0.5)/(1+0.5)) = ln 2 ; avgdl=(2+2)/2=2 ; tf=1, dl=avgdl -> tf*(k1+1)/(tf+k1)
    s = BM25(["alpha beta", "gamma delta"], k1=1.2, b=0.75).scores("alpha")
    assert math.isclose(s[0], math.log(2) * 2.2 / 2.2, rel_tol=1e-9) and s[1] == 0


def test_query_words_count_once_and_unknown_or_empty_queries_score_zero():
    idx = BM25(["alpha beta", "gamma"])
    assert idx.scores("alpha alpha alpha") == idx.scores("alpha")
    assert idx.scores("zzz") == [0.0, 0.0]
    assert idx.scores("the of") == [0.0, 0.0]      # only stopwords
    assert BM25([]).scores("alpha") == []


def test_scores_never_negative_even_for_a_term_in_every_document():
    assert all(x >= 0 for x in BM25(["alpha", "alpha", "alpha"]).scores("alpha"))


# ---- stemming (Phase E: a question word and the passage's form of it must meet) ----

@pytest.mark.parametrize("forms", [
    ["scavenge", "scavenger", "scavengers", "scavenging", "scavenged"],
    ["hunt", "hunter", "hunters", "hunting", "hunted"],
    ["bird", "birds"],
    ["study", "studies"],
    ["run", "running"],
    ["box", "boxes"],
])
def test_forms_of_one_word_share_a_stem(forms):
    assert len({stem(w) for w in forms}) == 1, {w: stem(w) for w in forms}


@pytest.mark.parametrize("word", ["1.8", "2020", "669.6", "h2o", "gas", "its", "mass", "virus", "analysis", "not", "no", "never", "neither", "without", "us"])
def test_numbers_short_words_and_ss_us_is_endings_are_left_alone(word):
    assert stem(word) == word


def test_unrelated_words_keep_different_stems():
    for a, b in [("moon", "mood"), ("cure", "cause"), ("virus", "vitamin"), ("polio", "police")]:
        assert stem(a) != stem(b), (a, b)


def test_tokenize_itself_does_not_stem():
    assert tokenize("Scavenging birds") == ["scavenging", "birds"]


def test_bm25_matches_a_question_word_to_another_form_of_it():
    docs = ["Use non-lead ammunition because a scavenger can be poisoned.", "Volcanoes erupt on Mars."]
    s = BM25(docs).scores("What protects scavenging birds?")
    assert s[0] > 0 and s[1] == 0.0


def test_stemming_does_not_make_a_number_match_a_word():
    s = BM25(["In 1982 only 23 survived.", "survive survived survives"]).scores("1982")
    assert s[0] > 0 and s[1] == 0.0
