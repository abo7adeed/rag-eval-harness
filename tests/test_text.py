from rag_eval.text import index_tokens, normalize, stem, tokenize


def test_normalize_lowercases_and_strips_accents():
    assert normalize("Café  Ünïcode!") == "cafe unicode"


def test_normalize_collapses_punctuation_to_spaces():
    assert normalize("a,b;c--d") == "a b c d"


def test_tokenize_keeps_numbers_and_contractions():
    assert tokenize("It's 1970s data") == ["it's", "1970s", "data"]


def test_stem_plural():
    assert stem("runners") == "runner"


def test_stem_ies_to_y():
    assert stem("cities") == "city"


def test_stem_leaves_short_tokens_alone():
    assert stem("as") == "as"


def test_stem_leaves_digits_alone():
    assert stem("1999") == "1999"


def test_index_tokens_drops_stopwords_by_default():
    assert "the" not in index_tokens("the team of the year")


def test_index_tokens_can_keep_stopwords():
    assert "the" in index_tokens("the team", drop_stopwords=False)


def test_index_tokens_stemming_toggle():
    assert index_tokens("running") != index_tokens("running", use_stemming=False)
