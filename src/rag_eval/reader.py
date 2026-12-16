"""A lexical extractive reader: the honest floor under any answer metric.

No model is called. The reader picks the sentence of the retrieved paragraph
that best covers the question, then the token window inside it that best covers
the question. Answer quality from this baseline is low, and that is the point:
it shows how much of a RAG score is retrieval and how much is the generator.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from .rerank import split_sentences
from .text import index_tokens

MAX_SPAN = 6

MONTHS = frozenset(
    "january february march april may june july august september october november december".split()
)
NUMBER_TYPES = ("how many", "how much", "how old", "how long", "how far", "what percentage")
DATE_TYPES = ("when", "what year", "which year", "what date", "what month", "in what year")
PERSON_TYPES = ("who", "whom", "whose")


def question_type(question: str) -> str:
    """Coarse expected answer type, enough to steer span selection."""
    lowered = question.lower().strip()
    if any(lowered.startswith(prefix) for prefix in NUMBER_TYPES):
        return "number"
    if any(lowered.startswith(prefix) for prefix in DATE_TYPES):
        return "date"
    if any(lowered.startswith(prefix) for prefix in PERSON_TYPES):
        return "person"
    if lowered.startswith("where"):
        return "place"
    return "other"


def _type_bonus(span_words: list[str], expected: str) -> float:
    """Reward spans whose surface form looks like the answer type asked for."""
    lowered = [w.lower().strip(".,;:()") for w in span_words]
    has_number = any(w.replace(",", "").replace(".", "").isdigit() for w in lowered)
    has_year = any(w.isdigit() and len(w) == 4 and 1000 <= int(w) <= 2100 for w in lowered)
    has_month = any(w in MONTHS for w in lowered)
    capitalised = sum(1 for w in span_words if w[:1].isupper()) / len(span_words)
    if expected == "number":
        return 1.6 if has_number else 0.8
    if expected == "date":
        return 1.6 if (has_year or has_month) else 0.8
    if expected == "person":
        return 1.4 if capitalised == 1.0 else 0.9
    if expected == "place":
        return 1.3 if capitalised == 1.0 else 0.9
    return 1.0 + 0.2 * capitalised


def _best_window(
    sentence: str, query_terms: set[str], term_idf: dict[str, float], expected: str = "other"
) -> str:
    """Pick the span of the sentence least like the question, nearest to it.

    Answers almost never contain the question's own words, so candidate spans
    are the runs of tokens between matched question terms; the score rewards the
    expected answer type, rare words and closeness to a matched question term.
    """
    words = sentence.split()
    if not words or not query_terms:
        return ""
    from .text import STOPWORDS

    is_query = [bool(set(index_tokens(word)) & query_terms) for word in words]
    is_stop = [all(token in STOPWORDS for token in index_tokens(word)) or not index_tokens(word) for word in words]
    if all(is_query):
        return ""
    best_score = 0.0
    best_span = ""
    for start in range(len(words)):
        if is_query[start] or is_stop[start]:
            continue
        for size in range(1, MAX_SPAN + 1):
            end = start + size
            if end > len(words) or is_query[end - 1] or is_stop[end - 1]:
                break
            span_words = words[start:end]
            span_terms = set()
            for word in span_words:
                span_terms.update(index_tokens(word))
            if not span_terms:
                continue
            idf_sum = sum(term_idf.get(term, 1.0) for term in span_terms)
            distance = min(
                (abs(start - i) for i, flag in enumerate(is_query) if flag), default=len(words)
            )
            proximity = 1.0 / (1.0 + 0.12 * distance)
            score = idf_sum * proximity * _type_bonus(span_words, expected)
            if score > best_score:
                best_score = score
                best_span = " ".join(span_words)
    return best_span


@lru_cache(maxsize=4096)
def _sentence_terms(paragraph: str) -> tuple[tuple[str, frozenset[str]], ...]:
    """Sentences of a paragraph with their index tokens, cached across queries."""
    return tuple(
        (sentence, frozenset(index_tokens(sentence))) for sentence in split_sentences(paragraph)
    )


def extract_answer(
    question: str, paragraph: str, term_idf: dict[str, float] | None = None
) -> str:
    """Return the lexical best guess for the answer span inside a paragraph."""
    term_idf = term_idf or {}
    query_terms = set(index_tokens(question))
    best_sentence = ""
    best_sentence_score = -1.0
    for sentence, sentence_terms in _sentence_terms(paragraph):
        shared = query_terms & sentence_terms
        score = sum(term_idf.get(t, 1.0) for t in shared) / (1 + 0.02 * len(sentence_terms))
        if score > best_sentence_score:
            best_sentence_score = score
            best_sentence = sentence
    return _best_window(best_sentence, query_terms, term_idf, question_type(question))
