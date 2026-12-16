"""Figures for the README, drawn from results/metrics.json only."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {
    "bm25": "BM25 (stemmed)",
    "bm25_nostem": "BM25 (no stemming)",
    "tfidf": "TF-IDF cosine",
    "bm25_rerank": "BM25 + sentence rerank",
}
COLOURS = {"bm25": "#1f4e79", "bm25_nostem": "#8faadc", "tfidf": "#c55a11", "bm25_rerank": "#548235"}


def recall_curve(payload: dict, path: Path) -> Path:
    cutoffs = [1, 5, 10, 20]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160)
    for name, block in payload["configs"].items():
        values = [block["metrics"][f"recall@{c}"] for c in cutoffs]
        ax.plot(cutoffs, values, marker="o", label=LABELS.get(name, name), color=COLOURS.get(name))
    ax.set_xlabel("k (paragraphs retrieved)")
    ax.set_ylabel("Recall@k")
    ax.set_title("Retrieval recall on SQuAD dev, 10,570 questions")
    ax.set_xticks(cutoffs)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def error_split(payload: dict, path: Path) -> Path:
    """Where the answer score goes: retrieval misses versus reader misses."""
    best = max(payload["configs"].items(), key=lambda item: item[1]["metrics"]["f1"])
    retrieval_f1 = best[1]["metrics"]["f1"]
    oracle_f1 = payload["oracle_reader"]["f1"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
    bars = ax.bar(
        ["End to end\n(retrieval + reader)", "Reader alone\n(gold paragraph)"],
        [retrieval_f1, oracle_f1],
        color=["#1f4e79", "#a6a6a6"],
    )
    for bar, value in zip(bars, [retrieval_f1, oracle_f1]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.005, f"{value:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("Token F1 vs gold answers")
    ax.set_title(f"Answer F1 of the lexical reader ({LABELS.get(best[0], best[0])})")
    ax.set_ylim(0, max(oracle_f1, retrieval_f1) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
