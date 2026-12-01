"""BM25 with positive IDF and weighted reciprocal rank fusion."""

import math
from collections import Counter
from dataclasses import dataclass

from .embeddings import tokens
from .schemas import Chunk


@dataclass(frozen=True, slots=True)
class Hit:
    chunk_id: str
    score: float
    ranks: tuple[tuple[str, int], ...] = ()


def require_limit(limit: int) -> None:
    if type(limit) is not int or limit < 1:
        raise ValueError("Top-k must be a positive integer")


def require_unique(chunks: tuple[Chunk, ...]) -> None:
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk identifier")


def ordered(hits: list[Hit], limit: int) -> tuple[Hit, ...]:
    return tuple(sorted(hits, key=lambda hit: (-hit.score, hit.chunk_id))[:limit])


class BM25:
    identity = "stdlib-bm25-positive-idf-v1"
    k1 = 1.2
    b = 0.75

    def __init__(self, chunks: tuple[Chunk, ...]):
        require_unique(chunks)
        self.rows = tuple((chunk.chunk_id, Counter(tokens(chunk.text))) for chunk in chunks)
        self.df = Counter(term for _, frequencies in self.rows for term in frequencies)
        self.average = sum(freq.total() for _, freq in self.rows) / len(self.rows) if self.rows else 0

    def search(self, query: str, *, limit: int) -> tuple[Hit, ...]:
        require_limit(limit)
        if not self.average:
            return ()
        terms = sorted(set(tokens(query)) & self.df.keys())
        idf = {term: math.log1p((len(self.rows) - self.df[term] + .5) / (self.df[term] + .5)) for term in terms}
        hits = []
        for chunk_id, freq in self.rows:
            norm = self.k1 * (1 - self.b + self.b * freq.total() / self.average)
            score = math.fsum(idf[term] * freq[term] * (self.k1 + 1) / (freq[term] + norm)
                              for term in terms if freq[term])
            if score > 0:
                hits.append(Hit(chunk_id, score))
        return ordered(hits, limit)


def fuse(lists: tuple[tuple[str, float, tuple[Hit, ...]], ...], *, constant: int, limit: int) -> tuple[Hit, ...]:
    require_limit(constant)
    require_limit(limit)
    ranks: dict[str, list[tuple[str, int]]] = {}
    scores: dict[str, list[float]] = {}
    for name, weight, hits in lists:
        seen = set()
        for rank, hit in enumerate(hits, 1):
            if hit.chunk_id in seen:
                continue
            seen.add(hit.chunk_id)
            ranks.setdefault(hit.chunk_id, []).append((name, rank))
            scores.setdefault(hit.chunk_id, []).append(weight / (constant + rank))
    return ordered([Hit(key, math.fsum(values), tuple(ranks[key])) for key, values in scores.items()], limit)
