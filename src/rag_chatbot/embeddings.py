"""Deterministic token hashing for synthetic tests only."""

import hashlib
import math
import re
import unicodedata
from collections.abc import Sequence
from typing import Protocol

Vector = tuple[float, ...]


def tokens(text: str) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKC", text).translate(str.maketrans("Iİ", "ıi")).lower()
    return tuple(re.findall(r"[^\W_]+", text, re.UNICODE))


class Embedder(Protocol):
    dimension: int

    def embed(self, texts: Sequence[str]) -> tuple[Vector, ...]: ...


def validate_vector(vector: Vector, dimension: int) -> None:
    if len(vector) != dimension or any(not math.isfinite(value) for value in vector):
        raise ValueError("Expected a finite vector of the configured dimension")


class HashEmbedder:
    identity = "sha256-token-count-test-double-v1"

    def __init__(self, dimension: int = 128):
        if type(dimension) is not int or dimension < 1:
            raise ValueError("Embedding dimension must be a positive integer")
        self.dimension = dimension

    def embed(self, texts: Sequence[str]) -> tuple[Vector, ...]:
        batch = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in tokens(text):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                vector[int.from_bytes(digest[:8], "big") % self.dimension] += 1.0
            norm = math.hypot(*vector)
            batch.append(tuple(value / norm for value in vector) if norm else tuple(vector))
        return tuple(batch)
