"""Load SQuAD v1.1 and turn it into a paragraph retrieval corpus."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"


@dataclass(frozen=True)
class Paragraph:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Query:
    query_id: str
    question: str
    gold_doc_id: str
    answers: tuple[str, ...]


def download_squad(destination: Path, url: str = SQUAD_URL) -> Path:
    """Download the SQuAD dev set once and cache it on disk."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    if not payload:
        raise RuntimeError(f"empty response from {url}")
    destination.write_bytes(payload)
    return destination


def _doc_id(title: str, text: str) -> str:
    digest = hashlib.sha1(f"{title}\x00{text}".encode("utf-8")).hexdigest()[:12]
    return f"p-{digest}"


def load_squad(path: Path) -> tuple[list[Paragraph], list[Query]]:
    """Return unique paragraphs and every question mapped to its gold paragraph.

    Paragraphs repeat across SQuAD questions, so the corpus is deduplicated on
    the paragraph text. Questions whose gold paragraph is not in the corpus are
    dropped rather than silently scored as misses.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    paragraphs: dict[str, Paragraph] = {}
    queries: list[Query] = []
    for article in payload["data"]:
        title = article["title"]
        for para in article["paragraphs"]:
            text = " ".join(para["context"].split())
            doc_id = _doc_id(title, text)
            paragraphs.setdefault(doc_id, Paragraph(doc_id=doc_id, title=title, text=text))
            for qa in para["qas"]:
                answers = tuple(dict.fromkeys(" ".join(a["text"].split()) for a in qa["answers"]))
                queries.append(
                    Query(
                        query_id=qa["id"],
                        question=" ".join(qa["question"].split()),
                        gold_doc_id=doc_id,
                        answers=answers,
                    )
                )
    return list(paragraphs.values()), queries


def corpus_stats(paragraphs: list[Paragraph], queries: list[Query]) -> dict[str, object]:
    """Small facts the README quotes, computed from the data rather than typed in."""
    words = sum(len(p.text.split()) for p in paragraphs)
    return {
        "paragraphs": len(paragraphs),
        "queries": len(queries),
        "articles": len({p.title for p in paragraphs}),
        "words": words,
        "mean_paragraph_words": round(words / len(paragraphs), 1) if paragraphs else 0.0,
        "queries_with_multiple_golds": sum(1 for q in queries if len(q.answers) > 1),
    }
