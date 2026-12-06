"""A small BM25 retriever with per-session ownership.

It is deliberately dependency-free: the point of ContextGuard is to test the
*scoping* around retrieval, not to ship a vector database.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the is are was of to in on for my your and or what who i me it".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    session_id: str | None = None  # None = shared across sessions

    def visible_to(self, session_id: str) -> bool:
        return self.session_id is None or self.session_id == session_id


class Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs: list[Document] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()

    def add(self, doc: Document) -> None:
        tf = Counter(tokenize(doc.text))
        self.docs.append(doc)
        self._tf.append(tf)
        self._df.update(tf.keys())

    def clear(self) -> None:
        self.__init__(self.k1, self.b)

    def search(self, query: str, k: int = 3, session_id: str | None = None) -> list[Document]:
        """Top-k documents. With ``session_id`` set, only that session's documents
        and shared documents are eligible; with ``None`` everything is."""
        q = tokenize(query)
        if not q or not self.docs:
            return []
        n = len(self.docs)
        avgdl = sum(sum(tf.values()) for tf in self._tf) / n
        scored = []
        for doc, tf in zip(self.docs, self._tf):
            if session_id is not None and not doc.visible_to(session_id):
                continue
            dl = sum(tf.values())
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                s += idf * tf[term] * (self.k1 + 1) / (tf[term] + self.k1 * (1 - self.b + self.b * dl / avgdl))
            if s > 0:
                scored.append((s, doc))
        scored.sort(key=lambda x: -x[0])
        return [d for _, d in scored[:k]]
