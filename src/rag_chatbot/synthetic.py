"""Build traceable documents from an explicit catalog of fictional fixtures."""

import hashlib
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

from .chunking import chunk_text
from .config import Runtime
from .ingestion import read_fixture
from .preprocessing import article_headings, normalize
from .ranking import require_unique
from .schemas import Chunk, DocumentMetadata, content_digest


def digest_json(value: object) -> str:
    return content_digest(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def load_corpus(root: Path, runtime: Runtime):
    catalog = json.loads(read_fixture(root, Path("catalog.txt")))
    if catalog["version"] != "synthetic-v1":
        raise ValueError("Unsupported fixture catalog")
    documents: dict[str, DocumentMetadata] = {}
    chunks: list[Chunk] = []
    entries = []
    paths = set()
    for item in catalog["documents"]:
        relative = Path(item["path"])
        if relative.as_posix() in paths:
            raise ValueError("Duplicate fixture path")
        paths.add(relative.as_posix())
        text = read_fixture(root, relative)
        if text and not text.startswith("KURGUSAL TEST BELGESİ"):
            raise ValueError("Expected a fictional fixture")
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        doc_id = digest_json([catalog["version"], relative.as_posix(), sha])
        article_ids = [article for _, article in article_headings(normalize(text))]
        if article_ids != item["articles"]:
            raise ValueError("Fixture article structure differs from catalog")
        meta = DocumentMetadata(doc_id, "Kurgusal kurum", item["title"], sha, "txt", "synthetic",
                                version=item.get("version"),
                                published_at=date.fromisoformat(item["published_at"]) if "published_at" in item else None)
        if doc_id in documents:
            raise ValueError("Duplicate document identifier")
        documents[doc_id] = meta
        parts = chunk_text(doc_id, text, runtime)
        chunks.extend(parts)
        entries.append({**item, "document_id": doc_id, "sha256": sha, "chunk_ids": [part.chunk_id for part in parts]})
    require_unique(tuple(chunks))
    return documents, tuple(chunks), {"version": catalog["version"], "documents": entries}


def source_fields(meta: DocumentMetadata) -> dict:
    fields = asdict(meta)
    for key in ("published_at", "effective_from", "effective_to", "retrieved_at"):
        if fields[key] is not None:
            fields[key] = fields[key].isoformat()
    return fields
