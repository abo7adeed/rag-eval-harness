"""Run every retriever configuration over the corpus and score it."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .bm25 import BM25
from .data import Paragraph, Query, corpus_stats
from .metrics import bootstrap_ci, contains_answer, exact_match, mean, paired_bootstrap, token_f1
from .reader import extract_answer
from .rerank import SentenceReranker
from .text import index_tokens
from .tfidf import TfidfRetriever

CUTOFFS = (1, 5, 10, 20)


@dataclass(frozen=True)
class Config:
    name: str
    retriever: str  # "bm25" or "tfidf"
    use_stemming: bool = True
    drop_stopwords: bool = True
    rerank_depth: int = 0
    description: str = ""


DEFAULT_CONFIGS: tuple[Config, ...] = (
    Config(
        name="bm25",
        retriever="bm25",
        description="Okapi BM25, stopwords removed, light stemming",
    ),
    Config(
        name="bm25_nostem",
        retriever="bm25",
        use_stemming=False,
        description="BM25 with stopwords removed and no stemming",
    ),
    Config(
        name="tfidf",
        retriever="tfidf",
        description="TF-IDF cosine, stopwords removed, light stemming",
    ),
    Config(
        name="bm25_rerank",
        retriever="bm25",
        rerank_depth=20,
        description="BM25 top 20 reranked by sentence overlap with the question",
    ),
)


@dataclass
class RunResult:
    config: Config
    ranks: list[int | None] = field(default_factory=list)
    answer_em: list[float] = field(default_factory=list)
    answer_f1: list[float] = field(default_factory=list)
    answer_in_context: dict[str, list[float]] = field(
        default_factory=lambda: {"1": [], "5": []}
    )

    def metrics(self, cutoffs: Sequence[int] = CUTOFFS) -> dict[str, float]:
        """Retrieval metrics from the stored rank of the gold paragraph."""
        metrics: dict[str, float] = {}
        for cutoff in cutoffs:
            metrics[f"recall@{cutoff}"] = mean(
                1.0 if r is not None and r < cutoff else 0.0 for r in self.ranks
            )
        metrics["mrr@10"] = mean(
            1.0 / (r + 1) if r is not None and r < 10 else 0.0 for r in self.ranks
        )
        metrics["ndcg@10"] = mean(
            1.0 / math.log2(r + 2) if r is not None and r < 10 else 0.0 for r in self.ranks
        )
        metrics["answer_in_context@1"] = mean(self.answer_in_context["1"])
        metrics["answer_in_context@5"] = mean(self.answer_in_context["5"])
        metrics["exact_match"] = mean(self.answer_em)
        metrics["f1"] = mean(self.answer_f1)
        return {key: round(value, 4) for key, value in metrics.items()}


def _build_retriever(paragraphs: Sequence[Paragraph], config: Config):
    tokenized = [
        index_tokens(p.text, use_stemming=config.use_stemming, drop_stopwords=config.drop_stopwords)
        for p in paragraphs
    ]
    if config.retriever == "bm25":
        index = BM25(tokenized)
        idf = index.idf
        return index, idf
    if config.retriever == "tfidf":
        index = TfidfRetriever(tokenized)
        return index, index.idf
    raise ValueError(f"unknown retriever {config.retriever!r}")


def run_config(
    config: Config,
    paragraphs: Sequence[Paragraph],
    queries: Sequence[Query],
    reader_on: str = "top1",
) -> RunResult:
    """Score one configuration. reader_on is "top1", "gold" (oracle) or "none"."""
    index, idf = _build_retriever(paragraphs, config)
    texts = [p.text for p in paragraphs]
    reranker = (
        SentenceReranker(idf, use_stemming=config.use_stemming) if config.rerank_depth else None
    )
    by_id = {p.doc_id: i for i, p in enumerate(paragraphs)}
    result = RunResult(config=config)
    for query in queries:
        tokens = index_tokens(
            query.question,
            use_stemming=config.use_stemming,
            drop_stopwords=config.drop_stopwords,
        )
        depth = max(max(CUTOFFS), config.rerank_depth)
        candidates = index.search(tokens, k=depth)
        if reranker is not None:
            candidates = reranker.rerank(query.question, candidates, texts)
        ranked_ids = [paragraphs[i].doc_id for i, _ in candidates]
        gold = query.gold_doc_id
        rank = ranked_ids.index(gold) if gold in ranked_ids else None
        result.ranks.append(rank)
        top_texts = [texts[i] for i, _ in candidates[:5]]
        result.answer_in_context["1"].append(
            contains_answer(top_texts[0], query.answers) if top_texts else 0.0
        )
        result.answer_in_context["5"].append(
            float(any(contains_answer(t, query.answers) for t in top_texts))
        )

        if reader_on == "none":
            continue
        if reader_on == "gold":
            paragraph_text = texts[by_id[gold]]
        elif candidates:
            paragraph_text = texts[candidates[0][0]]
        else:
            paragraph_text = ""
        answer = extract_answer(query.question, paragraph_text, idf) if paragraph_text else ""
        result.answer_em.append(exact_match(answer, query.answers))
        result.answer_f1.append(token_f1(answer, query.answers))
    return result


def compare(results: dict[str, RunResult], name_a: str, name_b: str) -> dict[str, float]:
    """Paired bootstrap on recall@1 between two runs."""
    a = [1.0 if r is not None and r < 1 else 0.0 for r in results[name_a].ranks]
    b = [1.0 if r is not None and r < 1 else 0.0 for r in results[name_b].ranks]
    return {
        "a": name_a,
        "b": name_b,
        "delta_recall@1": round(mean(a) - mean(b), 4),
        "p_value": round(paired_bootstrap(a, b, iterations=500), 4),
    }


def evaluate_all(
    paragraphs: Sequence[Paragraph],
    queries: Sequence[Query],
    configs: Sequence[Config] = DEFAULT_CONFIGS,
    oracle_sample: int = 2000,
) -> dict[str, object]:
    """Score every configuration, then score the reader alone on gold paragraphs.

    The oracle run is capped at oracle_sample questions because it only needs to
    establish the reader ceiling, not a full-run confidence interval.
    """
    results: dict[str, RunResult] = {}
    for config in configs:
        results[config.name] = run_config(config, paragraphs, queries)
    oracle_queries = list(queries[:oracle_sample]) if oracle_sample else list(queries)
    oracle = run_config(configs[0], paragraphs, oracle_queries, reader_on="gold")

    payload: dict[str, object] = {
        "corpus": corpus_stats(list(paragraphs), list(queries)),
        "reader": "lexical extractive baseline (no model called)",
        "configs": {
            name: {
                "description": run.config.description,
                "retriever": run.config.retriever,
                "stemming": run.config.use_stemming,
                "rerank_depth": run.config.rerank_depth,
                "metrics": run.metrics(),
            }
            for name, run in results.items()
        },
        "oracle_reader": {
            "description": "same lexical reader given the gold paragraph, so it isolates reader error",
            "exact_match": round(mean(oracle.answer_em), 4),
            "f1": round(mean(oracle.answer_f1), 4),
            "sample_size": len(oracle_queries),
        },
        "recall@1_ci95": {
            name: [round(x, 4) for x in bootstrap_ci([1.0 if r is not None and r < 1 else 0.0 for r in run.ranks])]
            for name, run in results.items()
        },
        "comparisons": [
            compare(results, a, b)
            for a, b in (
                ("bm25_rerank", "bm25"),
                ("bm25", "tfidf"),
                ("bm25", "bm25_nostem"),
            )
            if a in results and b in results
        ],
    }
    return payload


def write_results(payload: dict[str, object], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "metrics.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
