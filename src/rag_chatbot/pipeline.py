"""Offline orchestration with a shared chunk registry and validated quotations."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .config import Baseline, load_baseline
from .embeddings import HashEmbedder, tokens
from .ranking import BM25, Hit, fuse
from .schemas import Chunk, DocumentMetadata, content_digest
from .synthetic import digest_json, load_corpus, source_fields
from .vectorstore import FaissDense, TestDense

# Function words used by the fictional question set. No morphological analysis.
STOP = frozenset("ve veya ile hangi nedir nelerdir nasıl kaç ne için mı mi mu mü bir sentetik kurgusal madde koşulları içerir gerekiyor nedir hakkında ile ilgili".split())


@dataclass(frozen=True, slots=True)
class Evidence:
    chunk: Chunk
    document: DocumentMetadata
    hit: Hit


@dataclass(frozen=True, slots=True)
class Quote:
    chunk_id: str
    text: str


class EvidenceGenerator(Protocol):
    def generate(self, question: str, evidence: tuple[Chunk, ...]) -> str: ...

    def quote(self, question: str, evidence: tuple[Chunk, ...]) -> tuple[Quote, ...]: ...


class ExtractiveTestGenerator:
    """Quote whole chunks from the provided evidence under a lexical coverage rule."""

    def quote(self, question: str, evidence: tuple[Chunk, ...]) -> tuple[Quote, ...]:
        articles = set(re.findall(r"\bmadde\s+(\d+)\b", question.lower()))
        terms = set(tokens(question)) - STOP - articles
        if not terms:
            return ()
        missing = terms.copy()
        quotes = []
        for chunk in evidence:
            if articles and chunk.article not in articles:
                continue
            # Keep the source at most once. Quote the whole source chunk when it
            # supplies at least one still-missing term.
            covered = missing.intersection(tokens(chunk.text))
            if covered:
                quotes.append(Quote(chunk.chunk_id, chunk.text))
                missing.difference_update(covered)
            if not missing:
                return tuple(quotes)
        return ()

    def generate(self, question: str, evidence: tuple[Chunk, ...]) -> str:
        quotes = self.quote(question, evidence)
        return "\n\n".join(part.text for part in quotes) if quotes else "Yeterli kanıt bulunamadı."


def build_context(
    hits: tuple[Hit, ...], chunks: dict[str, Chunk], documents: dict[str, DocumentMetadata], budget: int
) -> tuple[Evidence, ...]:
    selected = []
    seen = set()
    for hit in hits:
        chunk = chunks[hit.chunk_id]
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        if len(chunk.text) > budget:
            continue
        selected.append(Evidence(chunk, documents[chunk.document_id], hit))
        budget -= len(chunk.text)
    return tuple(selected)


def validated_sources(quotes: tuple[Quote, ...], context: tuple[Evidence, ...]) -> list[dict]:
    allowed = {entry.chunk.chunk_id: entry for entry in context}
    seen = set()
    sources = []
    for quote in quotes:
        entry = allowed.get(quote.chunk_id)
        if entry is None or quote.chunk_id in seen or not quote.text.strip() or quote.text not in entry.chunk.text:
            raise ValueError("Generator citation did not match selected context")
        seen.add(quote.chunk_id)
        sources.append({**source_fields(entry.document), "chunk_id": quote.chunk_id,
                        "article": entry.chunk.article, "page": entry.chunk.page,
                        "section": entry.chunk.section, "ranks": dict(entry.hit.ranks),
                        "quote": quote.text})
    return sources


class Pipeline:
    def __init__(self, fixtures: Path, config: Path, *, backend: str, generator: EvidenceGenerator | None = None):
        if backend not in {"python-test-double", "faiss"}:
            raise ValueError("Unknown dense backend")
        config_text = config.read_bytes()
        runtime, self.settings = load_baseline(config_text)
        self.config_hash = content_digest(config_text.decode("utf-8"))
        self.documents, chunks, self.fixtures = load_corpus(fixtures, runtime)
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.embedder = HashEmbedder(self.settings.dimension)
        factory = FaissDense if backend == "faiss" else TestDense
        self.dense = factory(chunks, self.embedder)
        self.sparse = BM25(chunks)
        self.generator = generator if generator is not None else ExtractiveTestGenerator()

    def retrieve(self, question: str, method: str = "hybrid") -> tuple[Hit, ...]:
        settings = self.settings
        if method == "dense":
            hits = self.dense.search(question, limit=settings.dense_k)
            return tuple(Hit(hit.chunk_id, hit.score, (("dense", rank),)) for rank, hit in enumerate(hits[:settings.context_limit], 1))
        if method == "sparse":
            hits = self.sparse.search(question, limit=settings.sparse_k)
            return tuple(Hit(hit.chunk_id, hit.score, (("sparse", rank),)) for rank, hit in enumerate(hits[:settings.context_limit], 1))
        if method != "hybrid":
            raise ValueError("Unknown retrieval method")
        return fuse((("dense", settings.dense_weight, self.dense.search(question, limit=settings.dense_k)),
                     ("sparse", 1 - settings.dense_weight, self.sparse.search(question, limit=settings.sparse_k))),
                    constant=settings.fusion_constant, limit=settings.context_limit)

    def answer(self, question: str, method: str = "hybrid") -> dict:
        result = {"question": question, "retrieval_method": method, "dense_backend": self.dense.identity,
                  "generation_mode": "TEST_DOUBLE", "sources": [], "answer": "Yeterli kanıt bulunamadı.",
                  "status": "INSUFFICIENT_EVIDENCE", "abstention_reason": None,
                  "warnings": ["Sentetik test çıktısı. Gerçek bir dil modeli kullanılmadı."]}
        hits = self.retrieve(question, method)
        context = build_context(hits, self.chunks, self.documents, self.settings.context_chars)
        result["retrieval"] = [asdict(hit) for hit in hits]
        result["context_chunk_ids"] = [entry.chunk.chunk_id for entry in context]
        quotes = self.generator.quote(question, tuple(entry.chunk for entry in context))
        if not quotes:
            result["abstention_reason"] = "NO_MATCHING_TERMS_IN_CONTEXT" if context else "EMPTY_CONTEXT"
            return result
        try:
            sources = validated_sources(quotes, context)
        except ValueError:
            result.update(status="ERROR", answer="Kaynak doğrulaması başarısız.",
                          warnings=[*result["warnings"], "Seçilen bağlamla eşleşmeyen alıntı reddedildi."])
            return result
        result.update(status="ANSWERED", answer="\n\n".join(quote.text for quote in quotes), sources=sources)
        return result

    def manifest(self) -> dict:
        from importlib.metadata import version
        import platform

        native = isinstance(self.dense, FaissDense)
        return {
            "index_version": "synthetic-baseline-v1", "python": platform.python_version(),
            "packages": {name: version(name) for name in ("faiss-cpu", "numpy")} if native else {},
            "corpus_hash": digest_json([(item["path"], item["sha256"]) for item in self.fixtures["documents"]]),
            "fixture_manifest_hash": digest_json(self.fixtures), "config_hash": self.config_hash,
            "document_count": len(self.documents), "chunk_count": len(self.chunks),
            "chunk_ids": list(self.chunks), "embedding": self.embedder.identity,
            "dimension": self.embedder.dimension, "normalization": "NFKC; L2 for nonzero vectors",
            "dense_backend": self.dense.identity, "faiss_index_type": "IndexFlatIP" if native else None,
            "metric": "inner_product_higher_is_better",
            "bm25": {"implementation": self.sparse.identity, "k1": self.sparse.k1, "b": self.sparse.b},
            "fusion": "weighted_reciprocal_rank", "retrieval": asdict(self.settings),
        }
