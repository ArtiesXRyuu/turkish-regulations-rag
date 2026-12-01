"""Exact CPU dense ranking. Native FAISS is imported only on explicit construction."""

import math
from typing import Protocol

from .embeddings import Embedder, Vector, validate_vector
from .ranking import Hit, ordered, require_limit, require_unique
from .schemas import Chunk


class DenseSearch(Protocol):
    identity: str

    def search(self, query: str, *, limit: int) -> tuple[Hit, ...]: ...


def _encode(embedder: Embedder, texts: tuple[str, ...]) -> tuple[Vector, ...]:
    if type(embedder.dimension) is not int or embedder.dimension < 1:
        raise ValueError("Invalid embedding dimension")
    vectors = embedder.embed(texts)
    if len(vectors) != len(texts):
        raise ValueError("Unexpected embedding batch size")
    for vector in vectors:
        validate_vector(vector, embedder.dimension)
    return vectors


class TestDense:
    identity = "PYTHON_DOT_PRODUCT_TEST_DOUBLE"

    def __init__(self, chunks: tuple[Chunk, ...], embedder: Embedder):
        require_unique(chunks)
        self.ids = tuple(chunk.chunk_id for chunk in chunks)
        self.embedder = embedder
        self.vectors = _encode(embedder, tuple(chunk.text for chunk in chunks))

    def search(self, query: str, *, limit: int) -> tuple[Hit, ...]:
        require_limit(limit)
        vector, = _encode(self.embedder, (query,))
        if not any(vector):
            return ()
        return ordered([Hit(key, math.fsum(a * b for a, b in zip(vector, stored, strict=True)))
                        for key, stored in zip(self.ids, self.vectors, strict=True)], limit)


class FaissDense:
    identity = "FAISS_INDEX_FLAT_IP"

    def __init__(self, chunks: tuple[Chunk, ...], embedder: Embedder):
        import faiss
        import numpy as np

        require_unique(chunks)
        self.np = np
        self.ids = tuple(chunk.chunk_id for chunk in chunks)
        self.embedder = embedder
        matrix = self._matrix(tuple(chunk.text for chunk in chunks))
        self.index = faiss.IndexFlatIP(embedder.dimension)
        if self.ids:
            self.index.add(matrix)

    def _matrix(self, texts: tuple[str, ...]):
        vectors = _encode(self.embedder, texts)
        matrix = self.np.asarray(vectors, dtype=self.np.float32).reshape(len(texts), self.embedder.dimension)
        if not self.np.isfinite(matrix).all():
            raise ValueError("Non-finite float32 embedding")
        return matrix

    def search(self, query: str, *, limit: int) -> tuple[Hit, ...]:
        require_limit(limit)
        matrix = self._matrix((query,))
        if not self.ids or not matrix.any():
            return ()
        # The fixture corpus is small. Retrieve every row for stable ties at the cutoff.
        scores, positions = self.index.search(matrix, len(self.ids))
        return ordered([Hit(self.ids[int(pos)], float(score))
                        for score, pos in zip(scores[0], positions[0], strict=True)
                        if 0 <= pos < len(self.ids) and math.isfinite(score)], limit)
