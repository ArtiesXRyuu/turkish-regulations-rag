"""Preserve Turkish legal structure without resolving cross references."""

import re
from dataclasses import dataclass
from datetime import datetime

from .embeddings import tokens
from .preprocessing import normalize

_ARTICLE = re.compile(r"^(?:(GEÇİCİ|EK)\s+)?MADDE\s+(\d+(?:/[A-ZÇĞİÖŞÜ]+)?)(?=\s|[.:–—-]|$)", re.I)
_SECTION = re.compile(r"^(?:[\w ]{1,35}\s)?(?:BÖLÜM|KISIM|EKLER|EK)(?=\s|[-:–—]|$)", re.I)
_PARAGRAPH = re.compile(r"^\((\d+)\)")
_CLAUSE = re.compile(r"^\(?([a-zçğıöşü]{1,3})\)", re.I)
_REFERENCE = re.compile(r"\b(\d+)\s*(?:['’]\s*)?(?:nci|ncı|inci|ıncı|uncu|üncü|ncu|ncü)?\s+madde(?:sinin|si|de)?\b", re.I)


@dataclass(frozen=True, slots=True)
class Block:
    kind: str
    raw: str
    normalized: str
    page: int | None = None
    printed_label: str | None = None
    section: str | None = None
    article: str | None = None
    paragraph: str | None = None
    clause: str | None = None
    table: str | None = None
    row: int | None = None
    column: int | None = None
    worksheet: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    references: tuple[str, ...] = ()
    value_type: str | None = None
    header: bool = False
    formula: str | None = None
    cached_value: str | None = None
    merged_range: str | None = None


class Structure:
    def __init__(self):
        self.section = self.article = self.paragraph = None

    def block(self, text, kind="paragraph", **location):
        cleaned = normalize(text)
        first = cleaned.split("\n", 1)[0]
        article = _ARTICLE.match(first)
        paragraph = _PARAGRAPH.match(first)
        clause = _CLAUSE.match(first)
        if kind in {"paragraph", "heading", "line"}:
            if article:
                self.article = " ".join(filter(None, (article[1], article[2]))).upper()
                self.paragraph = None
                kind = "article"
            elif kind == "heading" or _SECTION.match(first):
                self.section = first
                self.article = self.paragraph = None
                kind = "heading"
            if paragraph:
                self.paragraph = paragraph[1]
        return Block(kind, text, cleaned, **location, section=self.section, article=self.article,
                     paragraph=self.paragraph, clause=clause[1] if clause else None,
                     references=tuple(match[1] for match in _REFERENCE.finditer(cleaned)))


@dataclass(frozen=True, slots=True)
class OCRResult:
    page: int
    engine: str
    version: str
    language: str
    status: str
    text: str = ""
    extraction_timestamp: datetime | None = None
    confidence: float | None = None
    boxes: tuple[tuple[float, float, float, float], ...] = ()


from typing import Protocol


class OCR(Protocol):
    def recognize(self, page: int, image: bytes, *, language: str = "tur") -> OCRResult: ...
