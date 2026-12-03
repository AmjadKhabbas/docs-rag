"""Okapi BM25, implemented from scratch with numpy.

score(q, d) = sum over query terms t of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

with the non-negative "Lucene" idf: log(1 + (N - df + 0.5) / (df + 0.5)).

The index is small (a few thousand chunks), so it is rebuilt in memory from
chunks.jsonl at startup rather than persisted.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# Identifiers matter in technical docs: keep `response_model` and `Depends` whole,
# and also index their parts so "response model" still matches.
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

# A short stopword list: enough to keep "the" from dominating, small enough not to
# drop meaningful words in code-heavy text.
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
        "from", "how", "i", "if", "in", "into", "is", "it", "its", "of", "on", "or",
        "so", "that", "the", "then", "there", "these", "this", "to", "was", "what",
        "when", "where", "which", "while", "with", "you", "your",
    }
)  # fmt: skip


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text):
        parts = {raw.lower()}
        if "_" in raw or CAMEL_RE.search(raw):
            for piece in CAMEL_RE.sub("_", raw).split("_"):
                if piece:
                    parts.add(piece.lower())
        tokens.extend(p for p in parts if p not in STOPWORDS)
    return tokens


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(documents)

        doc_tfs = [Counter(tokenize(d)) for d in documents]
        self.doc_len = np.array([sum(tf.values()) for tf in doc_tfs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0

        # Inverted index: term -> (doc ids, term frequencies), as numpy arrays.
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for doc_id, tf in enumerate(doc_tfs):
            for term, count in tf.items():
                ids, counts = postings.setdefault(term, ([], []))
                ids.append(doc_id)
                counts.append(count)
        self.postings = {
            t: (np.array(ids, dtype=np.int32), np.array(c, dtype=np.float32))
            for t, (ids, c) in postings.items()
        }
        self.idf = {
            t: math.log(1 + (self.n_docs - len(ids) + 0.5) / (len(ids) + 0.5))
            for t, (ids, _) in self.postings.items()
        }
        self._norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            ids, tf = self.postings[term]
            scores[ids] += self.idf[term] * tf * (self.k1 + 1) / (tf + self._norm[ids])
        return scores

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top-k (doc index, score) pairs, best first. Zero-score docs are dropped."""
        scores = self.scores(query)
        k = min(k, self.n_docs)
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]
