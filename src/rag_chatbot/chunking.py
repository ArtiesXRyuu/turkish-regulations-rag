"""Use the original character budget and prefer article and text boundaries."""

from .config import Runtime
from .preprocessing import article_headings, normalize
from .schemas import Chunk, content_digest


def _windows(text: str, size: int, overlap: int):
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for separator in ("\n\n", "\n", " "):
                boundary = text.rfind(separator, start + overlap + 1, end)
                if boundary >= 0:
                    end = min(boundary + len(separator), end)
                    break
        yield text[start:end]
        if end == len(text):
            break
        start = end - overlap


def chunk_text(
    document_id: str, text: str, settings: Runtime = Runtime(), *, page: int | None = None
) -> tuple[Chunk, ...]:
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("Document ID is required")
    cleaned = normalize(text)
    headings = article_headings(cleaned)
    starts = [(0, None)] if not headings or headings[0][0] else []
    starts.extend(headings)
    chunks = []
    for index, (start, article) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(cleaned)
        for body in _windows(cleaned[start:end], settings.chunk_size, settings.chunk_overlap):
            if not body.strip():
                continue
            digest = content_digest(body)
            key = content_digest(f"{len(document_id)}:{document_id}:{page}:{len(chunks)}:{digest}")
            chunks.append(Chunk(key, document_id, body, digest, page=page, article=article))
    return tuple(chunks)
