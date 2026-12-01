"""JSON-only cache and index lifecycle for the approved synthetic corpus."""

import json
import math
import os
import re
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from .advanced_chunks import validate_links
from .document_input import assert_plain, checked_root, read_local
from .embedding_providers import Provider, checked_vector
from .indexing_corpus import PROFILE
from .ranking import BM25, Hit, fuse, ordered, require_limit
from .schemas import Chunk, content_digest
from .synthetic import digest_json
from .vectorstore import native_hits


def write_json(root: Path, name: str, value: dict):
    root = checked_root(root)
    if not re.fullmatch(r"[a-z0-9-]+\.json", name):
        raise ValueError("Invalid application-owned name")
    destination = root / name
    if destination.exists() or destination.is_symlink():
        assert_plain(destination)
        if not destination.is_file():
            raise ValueError("Expected a regular application-owned file")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=root, mode="w", encoding="utf-8", delete=False) as file:
            temporary = Path(file.name)
            json.dump(value, file, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class VectorCache:
    def __init__(self, root: Path):
        self.root = checked_root(root)
        self.hits = self.misses = self.rejected = 0

    def vectors(self, texts, provider: Provider, mode="document"):
        spec = provider.spec
        if mode not in {"document", "query"}:
            raise ValueError("Unknown embedding encoding mode")
        results = {}
        pending = {}
        for text in texts:
            identity = {"sha256": content_digest(text), "model": asdict(spec), "mode": mode, "cache_version": 1}
            name = "vector-" + digest_json(identity) + ".json"
            if text in results or text in pending:
                continue
            try:
                data = json.loads(read_local(self.root, Path(name), 131072))
                vector = checked_vector(data["vector"], spec)
                if (data["identity"] != identity or data["checksum"] != digest_json([identity, vector])):
                    raise ValueError("Cache identity or checksum differs")
                self.hits += 1
                results[text] = vector
                continue
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError, KeyError):
                self.rejected += 1
            self.misses += 1
            pending[text] = (identity, name)
        if pending:
            embedded = (provider.embed_documents(tuple(pending)) if mode == "document"
                        else tuple(provider.embed_query(text) for text in pending))
            for (text, (identity, name)), raw in zip(pending.items(), embedded, strict=True):
                vector = checked_vector(raw, spec)
                write_json(self.root, name, {"identity": identity, "vector": vector,
                                             "checksum": digest_json([identity, vector])})
                results[text] = vector
        return tuple(results[text] for text in texts)


FILTERS = {"institution", "document_type", "document_id", "document_version_id",
           "article", "document_status", "corpus_profile", "eligibility_status"}
EXCLUDED_STATUSES = {"SUPERSEDED", "REPEALED", "FUTURE", "CONFLICTING"}


def _matches(row, filters):
    return all(row[key] == value or (key == "article" and any(loc["article"] == value for loc in row["locations"]))
               for key, value in filters.items())


class Index:
    def __init__(self, chunk_manifest: dict, document_manifest_hash: str, provider: Provider, config: dict,
                 *, backend="python-test-double", cache: VectorCache | None = None):
        if backend not in {"python-test-double", "faiss"} or config.get("corpus_profile") != PROFILE:
            raise ValueError("Unsupported backend or corpus profile")
        if provider.spec.dimension != config["dimension"]:
            raise ValueError("Embedding dimension and index configuration differ")
        for key in ("dense_k", "sparse_k", "final_k", "rrf_constant"):
            require_limit(config[key])
        weights = (config["dense_weight"], config["sparse_weight"])
        if any(type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for w in weights) or not math.isclose(sum(weights), 1):
            raise ValueError("Invalid reciprocal rank weights")
        rows = chunk_manifest["chunks"]
        validate_links(rows, chunk_manifest["parents"])
        all_rows = [*rows, *chunk_manifest["parents"]]
        if any(row["eligibility_status"] != "TEST_ONLY" or row["corpus_profile"] != PROFILE
               or row["institution"] != "Synthetic" or row["document_status"] in EXCLUDED_STATUSES
               or not row["text"] or content_digest(row["text"]) != row["content_hash"]
               for row in all_rows):
            raise ValueError("Invalid or unapproved chunk record")
        self.rows = tuple(rows)
        self.parents = tuple(chunk_manifest["parents"])
        self.by_id = {row["chunk_id"]: row for row in self.rows}
        sources = {}
        for row in all_rows:
            source_id = row["source_record_id"]
            entry = {"sha256": row["document_sha256"], "version": row["document_version_id"],
                     "status": row["document_status"], "eligibility": row["eligibility_status"]}
            if sources.setdefault(source_id, entry) != entry:
                raise ValueError("Conflicting metadata for one indexed source")
        self.provider, self.backend, self.config = provider, backend, config
        self.spec = provider.spec
        texts = tuple(row["text"] for row in self.rows)
        raw = cache.vectors(texts, provider) if cache else provider.embed_documents(texts)
        if len(raw) != len(rows):
            raise ValueError("Vector and metadata cardinalities differ")
        self.vectors = tuple(checked_vector(vector, self.spec) for vector in raw)
        self.dense = self._native(self.vectors) if backend == "faiss" else None
        self.sparse = BM25(self._sparse_rows(self.rows))
        vector_digest = digest_json(self.vectors)
        self.manifest = {
            "index_version": "index-v1", "manifest_schema_version": "1",
            "corpus_profile": PROFILE, "corpus_hash": digest_json(sources), "source_records": sources,
            "document_manifest_hash": document_manifest_hash, "chunk_manifest_hash": digest_json(chunk_manifest),
            "chunking_strategy": chunk_manifest["strategy"]["name"],
            "chunking_config_hash": digest_json([chunk_manifest["strategy"], chunk_manifest["tokenizer"]]),
            "embedding_provider": self.spec.provider, "embedding_model_id": self.spec.model_id,
            "embedding_model_revision": self.spec.revision, "embedding_dimension": self.spec.dimension,
            "tokenizer_id": self.spec.tokenizer_id, "tokenizer_revision": self.spec.tokenizer_revision,
            "chunk_tokenizer": chunk_manifest["tokenizer"], "embedding_config_hash": digest_json(asdict(self.spec)),
            "normalization": self.spec.normalization, "distance_metric": self.spec.metric,
            "faiss_index_type": "IndexFlatIP" if self.dense is not None else None,
            "faiss_version": version("faiss-cpu") if self.dense is not None else None,
            "dense_backend": "FAISS" if self.dense is not None else "PYTHON_DOT_PRODUCT_TEST_DOUBLE",
            "vector_count": len(self.vectors), "chunk_ids": list(self.by_id),
            "bm25_configuration": {"k1": BM25.k1, "b": BM25.b, "top_k": config["sparse_k"], "id": BM25.identity},
            "config_hash": digest_json(config), "index_artifact_hashes": {"logical_vectors": vector_digest},
        }
        self.manifest["index_id"] = digest_json(self.manifest)

    @staticmethod
    def _sparse_rows(rows):
        return tuple(Chunk(row["chunk_id"], row["document_id"], row["text"], row["content_hash"]) for row in rows)

    def _native(self, vectors):
        import faiss
        import numpy as np

        matrix = np.ascontiguousarray(vectors, dtype=np.float32).reshape(len(vectors), self.spec.dimension)
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite float32 embedding")
        index = faiss.IndexFlatIP(self.spec.dimension)
        if vectors:
            index.add(matrix)
        if index.ntotal != len(vectors):
            raise ValueError("Native index cardinality differs")
        return index

    def search(self, question: str, *, filters=None, method="hybrid", limit=None, allowed_ids=None):
        if method not in {"dense", "sparse", "hybrid"}:
            raise ValueError("Unsupported retrieval mode")
        filters = filters or {}
        if set(filters) - FILTERS:
            raise ValueError("Unknown metadata filter")
        if allowed_ids is not None:
            allowed_ids = frozenset(allowed_ids)
            if not allowed_ids <= self.by_id.keys():
                raise ValueError("Unknown authorized chunk ID")
        limit = self.config["final_k"] if limit is None else limit
        require_limit(limit)
        positions = [i for i, row in enumerate(self.rows) if _matches(row, filters)
                     and (allowed_ids is None or row["chunk_id"] in allowed_ids)]
        rows = tuple(self.rows[i] for i in positions)
        if not rows or not question.strip():
            return ()
        sparse = self.sparse if len(rows) == len(self.rows) else BM25(self._sparse_rows(rows))
        dense_hits = ()
        if method != "sparse":
            query = checked_vector(self.provider.embed_query(question), self.spec)
            if not any(query):
                dense_hits = ()
            elif self.dense is not None:
                import numpy as np

                native = self.dense if len(rows) == len(self.rows) else self._native(tuple(self.vectors[i] for i in positions))
                scores, identifiers = native.search(np.ascontiguousarray([query], dtype=np.float32), len(rows))
                dense_hits = native_hits(scores[0], identifiers[0], tuple(row["chunk_id"] for row in rows),
                                         self.config["dense_k"])
            else:
                dense_hits = ordered([Hit(row["chunk_id"], math.fsum(a * b for a, b in zip(query, self.vectors[i], strict=True)))
                                      for i, row in zip(positions, rows, strict=True)], self.config["dense_k"])
        sparse_hits = sparse.search(question, limit=self.config["sparse_k"]) if method != "dense" else ()
        if method == "dense":
            return dense_hits[:limit]
        if method == "sparse":
            return sparse_hits[:limit]
        return fuse((("dense", self.config["dense_weight"], dense_hits),
                     ("sparse", self.config["sparse_weight"], sparse_hits)),
                    constant=self.config["rrf_constant"], limit=limit)


def _verify_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("manifest_schema_version") != "1":
        raise ValueError("Unknown index manifest schema")
    if manifest.get("index_id") != digest_json({key: value for key, value in manifest.items() if key != "index_id"}):
        raise ValueError("Index manifest digest mismatch")
    ids = manifest["chunk_ids"]
    if manifest["vector_count"] != len(ids) or len(ids) != len(set(ids)):
        raise ValueError("Index manifest cardinality mismatch")


def changes(previous, current):
    _verify_manifest(previous)
    _verify_manifest(current)
    before, after = set(previous["chunk_ids"]), set(current["chunk_ids"])
    changed = sorted(key for key in previous.keys() | current.keys()
                     if key != "index_id" and current.get(key) != previous.get(key))
    previous_sources, current_sources = previous["source_records"], current["source_records"]
    return {"rebuild_required": bool(changed), "changed_fields": changed,
            "added": sorted(after - before), "removed": sorted(before - after),
            "source_additions": sorted(current_sources.keys() - previous_sources.keys()),
            "source_removals": sorted(previous_sources.keys() - current_sources.keys()),
            "source_updates": sorted(key for key in previous_sources.keys() & current_sources.keys()
                                     if previous_sources[key] != current_sources[key])}


def validate_index(previous, current):
    difference = changes(previous, current)
    if difference["rebuild_required"] or previous != current:
        raise ValueError("Index is incompatible with the current corpus or configuration")


def activate(root: Path, index: Index):
    _verify_manifest(index.manifest)
    try:
        previous = json.loads(read_local(root, Path("active.json"), 8_000_000))
    except FileNotFoundError:
        previous = None
    if previous is not None:
        _verify_manifest(previous)
    write_json(root, "active.json", index.manifest)
