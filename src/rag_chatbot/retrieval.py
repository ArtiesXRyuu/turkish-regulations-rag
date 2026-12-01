"""Retrieval boundary for future FAISS and BM25 adapters."""

from typing import Protocol

from .schemas import Chunk


class Retriever(Protocol):
    def retrieve(self, query: str, *, limit: int) -> tuple[Chunk, ...]:
        """Return evidence in rank order."""
