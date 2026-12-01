"""Validated metadata records. Unknown source facts are represented by None."""

import hashlib
import re
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urlsplit


def content_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _required(*values: str) -> None:
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("Required metadata must be nonempty text")


def _digest(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    document_id: str
    institution: str
    title: str
    sha256: str
    document_type: str
    status: str
    source_url: str | None = None
    version: str | None = None
    published_at: date | None = None
    effective_from: date | None = None
    effective_to: date | None = None
    retrieved_at: datetime | None = None

    def __post_init__(self) -> None:
        _required(self.document_id, self.institution, self.title, self.document_type, self.status)
        _digest(self.sha256)
        if self.source_url is not None:
            url = urlsplit(self.source_url)
            if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
                raise ValueError("Expected an HTTP(S) source URL without credentials")
        for value in (self.published_at, self.effective_from, self.effective_to):
            if value is not None and type(value) is not date:
                raise ValueError("Document dates must be date values")
        if self.effective_from and self.effective_to and self.effective_from > self.effective_to:
            raise ValueError("Effective date range is reversed")
        if self.retrieved_at is not None and (
            not isinstance(self.retrieved_at, datetime) or self.retrieved_at.utcoffset() is None
        ):
            raise ValueError("retrieved_at must include a timezone")


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    text: str
    content_hash: str
    page: int | None = None
    article: str | None = None
    section: str | None = None
    parent_id: str | None = None

    def __post_init__(self) -> None:
        _required(self.chunk_id, self.document_id, self.text)
        _digest(self.content_hash)
        if self.content_hash != content_digest(self.text):
            raise ValueError("Chunk content hash mismatch")
        if self.page is not None and (type(self.page) is not int or self.page < 1):
            raise ValueError("Page must be a positive one-based number")


@dataclass(frozen=True, slots=True)
class IndexMetadata:
    embedding_model_id: str
    dimension: int
    metric: str
    index_version: str
    embedding_model_revision: str | None = None

    def __post_init__(self) -> None:
        _required(self.embedding_model_id, self.metric, self.index_version)
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError("Dimension must be a positive integer")
