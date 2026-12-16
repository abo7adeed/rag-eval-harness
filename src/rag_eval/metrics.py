"""Ranking and answer metrics."""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Iterable, Sequence


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    """1.0 when any relevant id is inside the first k results."""
    return 1.0 if set(ranked_ids[:k]) & relevant else 0.0


def mrr_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    """Reciprocal rank of the first relevant result, zero past k."""
    for position, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG, with the ideal ranking capped at one hit."""
    dcg = 0.0
    for position, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(position + 1)
            break
    return dcg


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def normalize_answer(text: str) -> str:
    """SQuAD-style answer normalisation: lowercase, drop punctuation and articles."""
    import re
    import string

    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, golds: Sequence[str]) -> float:
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def token_f1(prediction: str, golds: Sequence[str]) -> float:
    """Best token-overlap F1 across the gold answers."""
    pred_tokens = normalize_answer(prediction).split()
    best = 0.0
    for gold in golds:
        gold_tokens = normalize_answer(gold).split()
        if not pred_tokens or not gold_tokens:
            best = max(best, float(pred_tokens == gold_tokens))
            continue
        overlap = Counter(pred_tokens) & Counter(gold_tokens)
        shared = sum(overlap.values())
        if shared == 0:
            continue
        precision = shared / len(pred_tokens)
        recall = shared / len(gold_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def _numpy():
    try:
        import numpy

        return numpy
    except ImportError:  # pragma: no cover - numpy is a declared dependency
        return None


def bootstrap_ci(
    values: Sequence[float], iterations: int = 2000, alpha: float = 0.05, seed: int = 13
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean."""
    if not values:
        return (0.0, 0.0)
    np = _numpy()
    if np is not None:
        array = np.asarray(list(values), dtype=float)
        generator = np.random.default_rng(seed)
        sample = array[generator.integers(0, array.size, size=(iterations, array.size))]
        means = sample.mean(axis=1)
        return (
            float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)),
        )
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(iterations):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lower = means[int((alpha / 2) * iterations)]
    upper = means[int((1 - alpha / 2) * iterations) - 1]
    return (lower, upper)


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], iterations: int = 2000, seed: int = 13
) -> float:
    """Two-sided p-value that mean(a) - mean(b) differs from zero."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be the same non-empty length")
    np = _numpy()
    if np is not None:
        diffs = np.asarray(list(a), dtype=float) - np.asarray(list(b), dtype=float)
        generator = np.random.default_rng(seed)
        signs = generator.choice(np.array([-1.0, 1.0]), size=(iterations, diffs.size))
        observed = abs(float(diffs.mean()))
        means = np.abs((signs * diffs).mean(axis=1))
        return float((means >= observed).mean())
    rng = random.Random(seed)
    n = len(a)
    observed = sum(x - y for x, y in zip(a, b)) / n
    diffs = [x - y for x, y in zip(a, b)]
    count = 0
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            value = diffs[rng.randrange(n)]
            total += value if rng.random() < 0.5 else -value
        if abs(total / n) >= abs(observed):
            count += 1
    return count / iterations


def contains_answer(paragraph: str, golds: Sequence[str]) -> float:
    """1.0 when any gold answer string appears in the paragraph as a token span."""
    haystack = f" {normalize_answer(paragraph)} "
    for gold in golds:
        needle = normalize_answer(gold)
        if needle and f" {needle} " in haystack:
            return 1.0
    return 0.0
