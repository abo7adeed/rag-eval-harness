"""A lexical second stage that reranks retrieved paragraphs by sentence overlap.

This is the cheap reranker an engineer reaches for before paying for a cross
encoder: it asks whether one sentence of the paragraph actually looks like the
question, which a bag-of-words score over a long paragraph cannot see.
"""

from __future__ import annotations

import re
from typing import Sequence

from .text import index_tokens

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()]


class SentenceReranker:
    def __init__(self, term_idf: dict[str, float], use_stemming: bool = True):
        if not term_idf:
            raise ValueError("reranker needs term idf weights")
        self.term_idf = term_idf
        self.use_stemming = use_stemming
        self._sentence_cache: dict[str, list[set[str]]] = {}

    def _sentences(self, paragraph: str) -> list[set[str]]:
        cached = self._sentence_cache.get(paragraph)
        if cached is None:
            cached = [
                set(index_tokens(sentence, use_stemming=self.use_stemming))
                for sentence in split_sentences(paragraph)
            ]
            self._sentence_cache[paragraph] = cached
        return cached

    def score(self, question: str, paragraph: str) -> float:
        """Best idf-weighted overlap between the question and one sentence."""
        query_terms = set(index_tokens(question, use_stemming=self.use_stemming))
        if not query_terms:
            return 0.0
        total_idf = sum(self.term_idf.get(t, 1.0) for t in query_terms)
        best = 0.0
        for sentence_terms in self._sentences(paragraph):
            shared = query_terms & sentence_terms
            if not shared:
                continue
            covered = sum(self.term_idf.get(t, 1.0) for t in shared) / total_idf
            length_penalty = 1.0 + 0.01 * max(0, len(sentence_terms) - 30)
            best = max(best, covered / length_penalty)
        return best

    def rerank(
        self, question: str, candidates: Sequence[tuple[int, float]], paragraphs: Sequence[str]
    ) -> list[tuple[int, float]]:
        """Order candidates by reranker score, keeping the first stage as tiebreak."""
        scored = [
            (doc_index, self.score(question, paragraphs[doc_index]), first_stage)
            for doc_index, first_stage in candidates
        ]
        scored.sort(key=lambda row: (-row[1], -row[2], row[0]))
        return [(doc_index, score) for doc_index, score, _ in scored]
