"""TF-IDF cosine similarity with sparse inverted postings."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


class TfidfRetriever:
    """TF-IDF with sublinear term frequency, l2-normalised document vectors."""

    def __init__(self, tokenized_docs: Sequence[Sequence[str]]):
        if not tokenized_docs:
            raise ValueError("TF-IDF needs at least one document")
        total = len(tokenized_docs)
        doc_freq: Counter[str] = Counter()
        for doc in tokenized_docs:
            doc_freq.update(set(doc))
        self.idf = {term: math.log((1 + total) / (1 + freq)) + 1.0 for term, freq in doc_freq.items()}
        self.doc_norm: list[float] = []
        self.postings: dict[str, dict[int, float]] = {}
        for doc_index, doc in enumerate(tokenized_docs):
            weights = self._weigh(doc)
            norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
            self.doc_norm.append(norm)
            for term, weight in weights.items():
                self.postings.setdefault(term, {})[doc_index] = weight / norm

    def _weigh(self, tokens: Sequence[str]) -> dict[str, float]:
        counts = Counter(tokens)
        return {term: (1 + math.log(count)) * self.idf.get(term, 0.0) for term, count in counts.items()}

    def search(self, query_tokens: Sequence[str], k: int = 10) -> list[tuple[int, float]]:
        query_weights = self._weigh(query_tokens)
        norm = math.sqrt(sum(w * w for w in query_weights.values())) or 1.0
        scores: dict[int, float] = {}
        for term, weight in query_weights.items():
            for doc_index, doc_weight in self.postings.get(term, {}).items():
                scores[doc_index] = scores.get(doc_index, 0.0) + (weight / norm) * doc_weight
        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        return ranked[:k]
