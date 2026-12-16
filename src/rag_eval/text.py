"""Tokenisation and light stemming.

The harness stays dependency free on purpose: the tokenizer is the only
component that has to match between indexing and querying, and keeping it
explicit makes the ablations in the README reproducible.
"""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because
    been before being below between both but by can could did do does doing down
    during each few for from further had has have having he her here hers herself
    him himself his how i if in into is it its itself just me more most my myself
    no nor not now of off on once only or other ought our ours ourselves out over
    own same she should so some such than that the their theirs them themselves
    then there these they this those through to too under until up very was we
    were what when where which while who whom why will with would you your yours
    yourself yourselves""".split()
)

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def normalize(text: str) -> str:
    """Lowercase, strip accents and collapse punctuation to single spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(_WORD_RE.findall(text.lower()))


def tokenize(text: str) -> list[str]:
    """Split text into normalized word tokens, keeping stopwords."""
    return normalize(text).split()


def stem(token: str) -> str:
    """A deliberately small suffix stripper (not a full Porter stemmer)."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix, replacement in (
        ("ies", "y"),
        ("sses", "ss"),
        ("ing", ""),
        ("edly", ""),
        ("ed", ""),
        ("ly", ""),
        ("es", ""),
        ("s", ""),
    ):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: len(token) - len(suffix)] + replacement
    return token


def index_tokens(text: str, use_stemming: bool = True, drop_stopwords: bool = True) -> list[str]:
    """Tokens used for indexing and scoring, with optional filtering."""
    tokens = tokenize(text)
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if use_stemming:
        tokens = [stem(t) for t in tokens]
    return tokens
