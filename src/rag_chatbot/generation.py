"""Generation boundary for a future explicitly selected pretrained model."""

from typing import Protocol

from .schemas import Chunk


class Generator(Protocol):
    def generate(self, question: str, evidence: tuple[Chunk, ...]) -> str:
        """Return answer text for the supplied question and evidence."""
