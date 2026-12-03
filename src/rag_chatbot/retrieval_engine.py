"""Explicit retrieval profiles, rank provenance, and budgeted evidence selection."""

import math
from dataclasses import asdict, dataclass
from datetime import date
from time import perf_counter

from .advanced_chunks import expand_parents
from .index_lifecycle import EXCLUDED_STATUSES, FILTERS, _matches
from .indexing_corpus import PROFILE
from .embeddings import tokens
from .evidence_assessment import assess
from .pipeline import STOP
from .query_processing import analyze
from .ranking import fuse
from .reranking import rerank
from .semantic_evidence import SEMANTIC, SemanticPolicy, assess_semantic

# Small, explicit list of request words, not a general stemming model.
_REQUEST_WORDS = frozenset(
    "kurgusal hangi ne nedir zaman miktarı kadardır belirt uyarınca göre "
    "gerekli gereken ilişkin konusundaki koşulu konusu olarak ilgili kim kaç "
    "haftanın gününde verilmesi verilir yapılır kullanılır alınır gerekli "
    "bildirilir bırakılır tutulur saklanır gerekir sürer başlar açılır "
    "seçilir düzenlenir yapılan olan nedir üyesi".split()
)
_SUFFIXES = (
    "larının", "lerinin", "larına", "lerine", "lıklarında", "sının", "sinin",
    "sında", "sinde", "sındaki", "sindeki", "ındaki", "indeki",
    "ların", "lerin", "larda", "lerde", "ında", "inde", "undan", "ünden",
    "larınca", "lerinden", "larından", "lar", "ler", "nın", "nin", "nun", "nün",
    "ları", "leri", "sı", "si", "su", "sü", "dan", "den",
    "tan", "ten", "da", "de", "ta", "te", "ya", "ye", "ı", "i", "u", "ü",
)
_TURKISH_CASE = str.maketrans("Iİ", "ıi")


def _forms(term):
    return {term, *(term[:-len(suffix)] for suffix in _SUFFIXES
                    if term.endswith(suffix) and len(term) - len(suffix) >= 4)}


@dataclass(frozen=True, slots=True)
class RetrievalProfile:
    mode: str = "hybrid"
    query_profile: str = "normalized"
    expansion: bool = False
    dense_k: int = 4
    sparse_k: int = 4
    weights: tuple[float, float] = (.7, .3)
    rrf_constant: int = 60
    rerank_mode: str = "DISABLED"
    rerank_k: int = 10
    final_k: int = 8
    context_chars: int = 4000
    evidence_policy: str = "legacy"
    infer_document_type: bool = False
    semantic_policy: SemanticPolicy = SemanticPolicy()

    def __post_init__(self):
        if self.mode not in {"dense", "bm25", "hybrid"} or self.query_profile not in {"original", "normalized"}:
            raise ValueError("Unknown retrieval or query profile")
        if type(self.expansion) is not bool or self.rerank_mode not in {"DISABLED", "TEST_DOUBLE", "PRETRAINED_MODEL"}:
            raise ValueError("Invalid expansion or reranker policy")
        if self.evidence_policy not in {"legacy", "span-v1", "span-v2", "span-v3", SEMANTIC}:
            raise ValueError("Invalid evidence policy")
        if not isinstance(self.semantic_policy, SemanticPolicy):
            raise ValueError("Expected a validated semantic policy")
        if type(self.infer_document_type) is not bool:
            raise ValueError("Invalid query-derived filter policy")
        if self.mode != "hybrid" and self.rerank_mode != "DISABLED":
            raise ValueError("Only fused candidates can be reranked")
        for value, low, high in ((self.dense_k, 1, 50), (self.sparse_k, 1, 50), (self.rrf_constant, 1, 100),
                                 (self.rerank_k, 1, 20), (self.final_k, 4, 8), (self.context_chars, 1, 4000)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError("Retrieval parameter out of bounds")
        if (len(self.weights) != 2 or any(type(w) not in (float, int) or not math.isfinite(w) or w <= 0 for w in self.weights)
                or not math.isclose(sum(self.weights), 1)):
            raise ValueError("RRF weights must be positive and sum to one")


def candidates(rows, filters):
    filters = filters.copy()
    effective = filters.pop("effective_on", None)
    if set(filters) - FILTERS:
        raise ValueError("Unknown metadata filter")
    if effective is not None and date.fromisoformat(effective).isoformat() != effective:
        raise ValueError("Expected ISO effective_on date")
    approved = set()
    for row in rows:
        if row["source_record_id"] != row["document_id"]:
            raise ValueError("Chunk source identity does not match document identity")
        if (row["corpus_profile"] != PROFILE or row["eligibility_status"] != "TEST_ONLY"
                or row["document_status"] in EXCLUDED_STATUSES):
            raise ValueError("Index contains an unapproved record")
        if not _matches(row, filters):
            continue
        if effective and not (row["document_status"] == "ACTIVE" and row["effective_from"]
                              and row["effective_from"] <= effective
                              and (row["effective_to"] is None or effective < row["effective_to"])):
            continue
        approved.add(row["chunk_id"])
    return approved


def select(ids, rows, limit, budget):
    result = []
    seen = []
    for key in ids:
        row = rows[key]
        text = row["text"]
        if not text or len(text) > budget:
            continue
        left, right = row["source_span"]
        if any(row["content_hash"] == old["content_hash"]
               or (row["document_id"] == old["document_id"]
                   and max(0, min(right, old["source_span"][1]) - max(left, old["source_span"][0]))
                   >= .85 * min(right - left, old["source_span"][1] - old["source_span"][0]))
               for old in seen):
            continue
        seen.append(row)
        result.append(key)
        budget -= len(text)
        if len(result) >= limit:
            break
    return tuple(result)


def support(query, rows):
    if query.contains_negation:
        return []
    articles = set(query.articles)
    qualifiers = set(term for article in articles for term in tokens(article))
    missing = set(tokens(query.normalized)) - STOP - _REQUEST_WORDS - qualifiers
    if not missing and not articles:
        return []
    witnesses = []
    for row in rows:
        tagged = [(loc, loc["article"].translate(_TURKISH_CASE).lower())
                  for loc in row["locations"] if loc["article"]]
        matched_locations = [(loc, article) for loc, article in tagged if article in query.articles]
        if query.articles and not matched_locations:
            continue
        found = {article for _, article in matched_locations}
        start, end = row["source_span"]
        text = (" ".join(row["text"][max(left, start) - start:min(right, end) - start]
                         for left, right in (loc["span"] for loc, _ in matched_locations))
                if query.articles else row["text"])
        present = set().union(*map(_forms, tokens(text)))
        matched = {term for term in missing if present.intersection(_forms(term))}
        if matched or found.intersection(articles):
            witnesses.append(row)
            missing -= matched
            articles -= found
        if not missing and not articles:
            return witnesses
    return []


class RetrievalEngine:
    def __init__(self, index):
        self.index = index

    def retrieve(self, original, profile, *, filters=None, reranker=None, verifier=None, expand_parent=False):
        index = self.index
        started = perf_counter()
        stage = {}
        query = analyze(original)
        processed = query.expanded if profile.expansion else (
            query.normalized if profile.query_profile == "normalized" else query.original)
        stage["query_analysis_ms"] = 1000 * (perf_counter() - started)
        filters = dict(filters or {})
        query_derived_filters = {}
        filter_conflict = False
        if profile.infer_document_type and query.document_type_mention in {"pdf", "docx", "xlsx"}:
            requested_type = query.document_type_mention
            if "document_type" in filters and filters["document_type"] != requested_type:
                filter_conflict = True
            else:
                filters["document_type"] = requested_type
                query_derived_filters["document_type"] = requested_type
        step = perf_counter()
        authorized = set() if filter_conflict else candidates(index.rows, filters)
        stage["filter_ms"] = 1000 * (perf_counter() - step)

        def search(method, limit):
            step = perf_counter()
            values = index.search(processed, method=method, allowed_ids=authorized, limit=limit) if authorized else ()
            stage[method + "_ms"] = 1000 * (perf_counter() - step)
            return values

        dense = search("dense", profile.dense_k) if profile.mode != "bm25" else ()
        sparse = search("sparse", profile.sparse_k) if profile.mode != "dense" else ()
        step = perf_counter()
        fused = (fuse((("dense", profile.weights[0], dense), ("sparse", profile.weights[1], sparse)),
                      constant=profile.rrf_constant, limit=max(1, len(authorized)))
                 if profile.mode == "hybrid" else (dense or sparse))
        ids = tuple(hit.chunk_id for hit in fused)
        if len(ids) != len(set(ids)) or not set(ids) <= authorized:
            raise ValueError("Ranking contains invalid or duplicate source identifiers")
        dmap = {hit.chunk_id: (rank, hit.score) for rank, hit in enumerate(dense, 1)}
        smap = {hit.chunk_id: (rank, hit.score) for rank, hit in enumerate(sparse, 1)}
        rank_map = {hit.chunk_id: (ordinal, hit) for ordinal, hit in enumerate(fused, 1)}
        stage["fusion_ms"] = 1000 * (perf_counter() - step)
        step = perf_counter()
        if profile.rerank_mode == "DISABLED":
            ordered_ids, rescored, rerank_status = ids, {}, "DISABLED"
        elif reranker is None:
            ordered_ids, rescored, rerank_status = ids, {}, "FALLBACK_UNAVAILABLE"
        elif reranker.spec.mode != profile.rerank_mode:
            raise ValueError("Reranker implementation does not match requested mode")
        else:
            ordered_ids, rescored, rerank_status = rerank(processed, ids, index.by_id, reranker, profile.rerank_k)
        stage["rerank_ms"] = 1000 * (perf_counter() - step)
        step = perf_counter()
        selected = select(ordered_ids, index.by_id, profile.final_k, profile.context_chars)
        # Retrieval expansion never changes the original question's support requirements.
        selected_rows = [index.by_id[key] for key in selected]
        assessment = None
        decision = None
        if profile.evidence_policy == SEMANTIC:
            decision = assess_semantic(
                query, selected_rows, (index.by_id[key] for key in ordered_ids),
                article_filter=filters.get("article"), verifier=verifier, policy=profile.semantic_policy,
                pool_available=bool(authorized),
            )
            assessment = decision
            witnesses = [row for row in selected_rows if row["chunk_id"] in assessment.spans]
        elif profile.evidence_policy in {"span-v1", "span-v2", "span-v3"}:
            assessment = assess(query, selected_rows, (index.by_id[key] for key in ordered_ids),
                                article_filter=filters.get("article"), policy=profile.evidence_policy)
            witnesses = [row for row in selected_rows if row["chunk_id"] in assessment.spans]
        else:
            witnesses = support(query, selected_rows)
        supported = bool(witnesses)
        if assessment is not None:
            # Only assessed text enters context. The chunk's source_span is the
            # enclosing interval; support_spans carry the exact text and offsets.
            context = [
                row | {"support_spans": assessment.spans[row["chunk_id"]],
                       "text": "\n".join(span["text"] for span in assessment.spans[row["chunk_id"]])}
                for row in witnesses
            ]
        else:
            context = expand_parents(witnesses, index.parents, profile.context_chars) if expand_parent else witnesses
        context_chars = sum(len(row["text"]) for row in context)
        if len(context) > profile.final_k or context_chars > profile.context_chars:
            raise ValueError("Evidence exceeded a configured result limit")

        def provenance(key):
            ordinal, hit = rank_map[key]
            row = index.by_id[key]
            dr, ds = dmap.get(key, (None, None))
            sr, ss = smap.get(key, (None, None))
            contributions = ({name: weight / (profile.rrf_constant + rank)
                              for name, weight, rank in (("dense", profile.weights[0], dr),
                                                         ("sparse", profile.weights[1], sr))
                              if rank is not None} if profile.mode == "hybrid" else {})
            return {"chunk_id": key, "document_id": row["document_id"], "dense_rank": dr, "dense_score": ds,
                    "sparse_rank": sr, "sparse_score": ss, "fusion_rank": ordinal if profile.mode == "hybrid" else None,
                    "fusion_score": hit.score if profile.mode == "hybrid" else None, "reranker_score": rescored.get(key),
                    "contributions": contributions, "source_path": row["source_path"],
                    "title": row["title"], "document_version_id": row["document_version_id"],
                    "source_url": row["source_url"], "page": row["page"], "article": row["article"],
                    "locations": row["locations"], "source_span": row["source_span"]}

        evidence = [provenance(row["chunk_id"]) | {"rank": rank} for rank, row in enumerate(witnesses, 1)]
        if assessment is not None:
            for entry in evidence:
                entry["support_spans"] = assessment.spans[entry["chunk_id"]]
        stage["selection_ms"] = 1000 * (perf_counter() - step)
        stage["total_ms"] = 1000 * (perf_counter() - started)
        reason = (decision.reason if decision is not None else None if supported else
                  "NO_ELIGIBLE_CANDIDATES" if not selected else
                  assessment.reason if assessment is not None else
                  "NEGATION_REQUIRES_FURTHER_VALIDATION" if query.contains_negation else "LEXICAL_SUPPORT_INCOMPLETE")
        return {
            "query": asdict(query), "processed_query": processed, "query_profile": profile.query_profile,
            "expansion_enabled": profile.expansion, "evidence_policy": profile.evidence_policy,
            "mode": profile.mode, "dense_backend": index.manifest["dense_backend"], "dense_score_type": "inner_product",
            "sparse_backend": index.manifest["bm25_configuration"]["id"], "sparse_score_type": "bm25",
            "embedding": asdict(index.spec), "index_id": index.manifest["index_id"], "filters": filters,
            "query_derived_filters": query_derived_filters, "filter_conflict": filter_conflict,
            "fusion_method": "weighted_rrf" if profile.mode == "hybrid" else None,
            "reranker_mode": profile.rerank_mode, "reranker_status": rerank_status,
            "reranker": asdict(reranker.spec) if reranker else None, "status": "EVIDENCE_SELECTED" if supported else "INSUFFICIENT_EVIDENCE",
            "abstention_reason": reason, "warnings": ["Synthetic retrieval. Scores are not answer probabilities."] +
            (["Reranking unavailable or invalid. Fusion order retained."] if rerank_status.startswith("FALLBACK") else []),
            "counts": {"eligible": len(authorized), "requested_dense": profile.dense_k if profile.mode != "bm25" else 0,
                       "requested_sparse": profile.sparse_k if profile.mode != "dense" else 0,
                       "dense_capacity": min(profile.dense_k, len(authorized)) if profile.mode != "bm25" else 0,
                       "sparse_capacity": min(profile.sparse_k, len(authorized)) if profile.mode != "dense" else 0,
                       "dense": len(dense), "sparse": len(sparse), "unique_pool": len(ids),
                       "requested_rerank": profile.rerank_k if profile.rerank_mode != "DISABLED" else 0,
                       "reranked": len(rescored), "selected_before_gate": len(selected),
                       "final": len(evidence), "context_chars": context_chars},
            "pool": [provenance(key) | {"rank": rank} for rank, key in enumerate(ordered_ids, 1)],
            "pre_rerank_ids": ids, "selected_ids": selected, "evidence": evidence, "context": context,
            **({"evidence_decision": decision.contract(query, ordered_ids, profile.semantic_policy)}
               if decision is not None else {}),
            "latency_ms": stage,
        }
