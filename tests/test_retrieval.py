import pytest

from rag_eval.bm25 import BM25
from rag_eval.tfidf import TfidfRetriever

DOCS = [
    ["denver", "broncos", "super", "bowl"],
    ["carolina", "panthers", "super", "bowl"],
    ["denver", "weather", "snow"],
]


def test_bm25_ranks_matching_document_first():
    index = BM25(DOCS)
    ranked = index.search(["denver"], k=3)
    assert ranked[0][0] in {0, 2}
    assert ranked[0][1] > 0


def test_bm25_scores_are_ordered():
    index = BM25(DOCS)
    scores = [score for _, score in index.search(["broncos", "snow"], k=3)]
    assert scores == sorted(scores, reverse=True)


def test_bm25_unknown_term_returns_nothing():
    assert BM25(DOCS).search(["zebra"], k=3) == []


def test_bm25_respects_k():
    assert len(BM25(DOCS).search(["super"], k=1)) == 1


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError):
        BM25([])


def test_bm25_score_matches_search_score():
    index = BM25(DOCS)
    ranked = dict(index.search(["denver"], k=3))
    assert index.score(["denver"], 0) == pytest.approx(ranked[0])


def test_tfidf_ranks_matching_document_first():
    ranked = TfidfRetriever(DOCS).search(["panthers"], k=3)
    assert ranked[0][0] == 1


def test_tfidf_identical_documents_tie():
    ranked = TfidfRetriever([["a", "b"], ["a", "b"]]).search(["a"], k=2)
    assert ranked[0][1] == pytest.approx(ranked[1][1])


def test_tfidf_unknown_term_returns_nothing():
    assert TfidfRetriever(DOCS).search(["zebra"], k=3) == []
