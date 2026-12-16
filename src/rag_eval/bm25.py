"""Okapi BM25 with an inverted index, in pure Python."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


class BM25:
    """Rank documents for a query using Okapi BM25.

    The index is a dict of term to {doc_index: term_frequency}, so scoring a
    query only touches documents that contain at least one query term.
    """

    def __init__(self, tokenized_docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        if not tokenized_docs:
            raise ValueError("BM25 needs at least one document")
        self.k1 = k1
        self.b = b
        self.doc_ids = list(range(len(tokenized_docs)))
        self.doc_len = [len(doc) for doc in tokenized_docs]
        self.avg_len = sum(self.doc_len) / len(self.doc_len) or 1.0
        self.length_norm = [
            self.k1 * (1 - self.b + self.b * length / self.avg_len) for length in self.doc_len
        ]
        self.term_freqs = [Counter(doc) for doc in tokenized_docs]
        self.postings: dict[str, dict[int, int]] = {}
        for doc_index, freqs in enumerate(self.term_freqs):
            for term, freq in freqs.items():
                self.postings.setdefault(term, {})[doc_index] = freq
        total = len(tokenized_docs)
        self.idf = {
            term: math.log(1 + (total - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, docs in self.postings.items()
        }

    def score(self, query_tokens: Sequence[str], doc_index: int) -> float:
        length_norm = self.length_norm[doc_index]
        total = 0.0
        for term in set(query_tokens):
            freq = self.term_freqs[doc_index].get(term)
            if not freq:
                continue
            total += self.idf[term] * (freq * (self.k1 + 1)) / (freq + length_norm)
        return total

    def search(self, query_tokens: Sequence[str], k: int = 10) -> list[tuple[int, float]]:
        """Return up to k (doc_index, score) pairs, best first."""
        scores: dict[int, float] = {}
        for term in set(query_tokens):
            docs = self.postings.get(term)
            if not docs:
                continue
            idf = self.idf[term]
            for doc_index, freq in docs.items():
                scores[doc_index] = scores.get(doc_index, 0.0) + idf * (
                    freq * (self.k1 + 1)
                ) / (freq + self.length_norm[doc_index])
        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        return ranked[:k]
