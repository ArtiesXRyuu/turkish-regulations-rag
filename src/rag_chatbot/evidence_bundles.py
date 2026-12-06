"""High-recall scope-aware evidence bundle construction, cross-reference expansion, and coverage-aware packing."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .evidence_assessment import Span, Unit, _units
from .grounded.claims import Source, safe_text
from .question_analysis import (
    InformationRequirement,
    QuestionAnalysis,
    extract_numbers,
    normalize_turkish,
    text_stems,
    turkish_stems,
)
from .semantic_evidence import _header_spans

_QUALIFIER_RE = re.compile(
    r"\b(?:hariç|istisna\w*|dışında|ancak|yalnızca|sadece|koşul\w*|şart\w*|halinde|hâlinde|"
    r"durumunda|bile|rağmen|aksi\s+halde|aksi\s+takdirde)\b"
)
_EXCEPTION_RE = re.compile(r"\b(?:hariç|istisna\w*|dışında|bile|rağmen)\b")
_CONDITION_RE = re.compile(
    r"\b(?:yalnızca|sadece|koşul\w*|şart\w*|halinde|hâlinde|durumunda|eğer|takdirde|"
    r"[a-zçğıöşü]{3,}(?:dığında|diğinde|duğunda|düğünde|tığında|tiğinde|rsa|rse|sa|se))\b"
)
_NEGATION_RE = re.compile(
    r"\b(?:değil\w*|yasak\w*|hayır|yapılmaz|verilmez|edilmez|açılmaz|eklenmez|sayılmaz|"
    r"beklenmez|olmaz|uzatılmaz|kabul\s+edilmez|uygulanmaz|işlemez|geçersiz\w*|"
    r"[a-zçğıöşü]{3,}(?:amaz|emez|ılmaz|ilmez|maz|mez))\b"
)
_MODALITY_PATTERNS = {
    "required": re.compile(r"\b(?:zorunlu\w*|mecburi\w*|gerekir|gereklidir|gerekli|şarttır|vermelidir|yapmalıdır|alınır|yapılır)\b"),
    "optional": re.compile(r"\b(?:isteğe\s+bağlı\w*|ihtiyari\w*)\b"),
    "prohibited": re.compile(
        r"\b(?:yasak\w*|izin\s+verilmez|yapılamaz|kullanılamaz|açılmaz|verilmez|uzatılmaz|sayılmaz|eklenmez|kabul\s+edilmez|"
        r"[a-zçğıöşü]{3,}(?:amaz|emez))\b"
    ),
    "permitted": re.compile(
        r"\b(?:serbest\w*|izin\s+verilir|yapılabilir|kullanılabilir|verebilir|edilebilir|uzatılabilir|"
        r"[a-zçğıöşü]{3,}(?:abilir|ebilir))\b"
    ),
}
_DURATION_RE = re.compile(
    r"\b(?:\d+|bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on|on\s+iki|on\s+beş|yirmi|otuz|kırk|elli|altmış|doksan)\s+"
    r"(?:(?:iş|mesai|çalışma|takvim)\s+)?(?:gün|hafta|ay|yıl|saat)\w*"
)
_QUALIFIED_DAY_RE = re.compile(r"\b(iş|mesai|çalışma|takvim)\s+gün\w*")
_AMOUNT_RE = re.compile(
    r"\b(?:\d+(?:[.,]\d+)?\s*(?:tl|türk\s+lirası|lira|puan|kuruş|%)|"
    r"(?:bir|iki|üç|dört|beş|on|yirmi|otuz|elli|yüz|bin)\s+(?:tl|lira|puan|kuruş)|"
    r"(?:tcmb|merkez\s+bankası|döviz|efektif|satış)\s+kur\w*)\b"
)
_AUTHORITY_PHRASE_RE = re.compile(
    r"\b(?:[a-zçğıöşü]{2,}\s+){0,3}"
    r"(?:dairesi\w*|daire\s+başkanlığ\w*|birim\w*|kurul\w*|komisyon\w*|sekreterliğ\w*|"
    r"ofis\w*|masa\w*|koordinatörlüğ\w*|danışman\w*|başkanlığ\w*|müdürlüğ\w*|dekanlığ\w*|"
    r"rektörlüğ\w*|merkez\w*|öğretim\s+eleman\w*|yürütücü\w*|temsilci\w*|görevli\w*|sorumlu\w*)\b"
)
_XREF_RE = re.compile(
    r"\b(\d+)\s*(?:inci|ıncı|uncu|üncü|nci|ncı|\.)\s+madd\w*"
    r"|\bmadde\s+(\d+)\b"
)
_WEEKDAY_OR_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|(?:19|20)\d{2}|pazartesi|salı|çarşamba|perşembe|cuma|cumartesi|pazar|"
    r"ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık|hafta\s+sonu|hafta\s+içi|"
    r"fiili\s+çalışma\s+gün\w*|çalışma\s+gün\w*|saat\s+\d+)\b"
)
_LOCATION_CHANNEL_RE = re.compile(
    r"\b(?:sistem\w*|ekran\w*|pano\w*|portal\w*|elden|yazılı|dilekçe\w*|masa\w*|ofis\w*|birim\w*|hesab\w*|sekreterliğ\w*)\b"
)


@dataclass(frozen=True, slots=True)
class LegalFeatures:
    numbers: frozenset[str]
    durations: tuple[str, ...]
    day_kinds: frozenset[str]
    duration_units: frozenset[str]
    amounts: tuple[str, ...]
    authority_mentions: tuple[str, ...]
    modalities: frozenset[str]
    has_negation: bool
    has_condition: bool
    has_exception: bool
    has_date_time: bool
    has_location_channel: bool


@dataclass(frozen=True, slots=True)
class CrossRefLink:
    referenced_article: str
    target_version_id: str | None
    target_title: str | None
    target_span: tuple[int, int] | None
    target_text: str | None
    resolved: bool


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    key: tuple[str, int, int]
    row: dict[str, Any]
    unit: Unit
    scope: tuple[Span, ...]
    sibling_qualifiers: tuple[Span, ...]
    cross_references: tuple[CrossRefLink, ...]
    features: LegalFeatures
    stems: frozenset[str]
    full_text: str

    @property
    def unresolved_references(self) -> tuple[str, ...]:
        return tuple(x.referenced_article for x in self.cross_references if not x.resolved)

    def to_source(self, presentation_id: str, *, verified: bool = False) -> Source:
        return Source(presentation_id, self.row, self.unit, self.scope, verified)

    def concise_view(self, presentation_id: str) -> dict[str, Any]:
        """Compact selection view preserving legal conditions, exceptions, and cross-references."""
        payload: dict[str, Any] = {
            "id": presentation_id,
            "doc": self.row["title"],
            "text": self.unit.span.text,
        }
        if self.unit.article:
            payload["art"] = self.unit.article
        if self.sibling_qualifiers:
            payload["cond"] = self.sibling_qualifiers[0].text
        resolved_xrefs = [
            f"[M.{x.referenced_article}] {x.target_text}"
            for x in self.cross_references
            if x.resolved and x.target_text
        ]
        if resolved_xrefs:
            payload["xref"] = resolved_xrefs[0]
        return payload

    def full_bundle_dict(self, presentation_id: str) -> dict[str, Any]:
        """Complete source-grounded bundle for verification and grounded rendering."""
        return {
            "id": presentation_id,
            "chunk_id": self.row["chunk_id"],
            "document_id": self.row["document_id"],
            "document_version_id": self.row["document_version_id"],
            "title": self.row["title"],
            "source_path": self.row["source_path"],
            "effective_status": self.row["document_status"],
            "effective_from": self.row["effective_from"],
            "effective_to": self.row["effective_to"],
            "eligibility_status": self.row["eligibility_status"],
            "article": self.unit.article,
            "paragraph": self.unit.paragraph,
            "clause": self.unit.clause,
            "source_span": [self.unit.span.start, self.unit.span.end],
            "text": self.unit.span.text,
            "scope": [s.as_dict() for s in self.scope],
            "sibling_qualifiers": [s.as_dict() for s in self.sibling_qualifiers],
            "cross_references": [
                {
                    "referenced_article": x.referenced_article,
                    "resolved": x.resolved,
                    "target_version_id": x.target_version_id,
                    "target_title": x.target_title,
                    "target_span": list(x.target_span) if x.target_span else None,
                    "target_text": x.target_text,
                }
                for x in self.cross_references
            ],
            "unresolved_references": [x.referenced_article for x in self.cross_references if not x.resolved],
        }


def extract_legal_features(text: str, sibling_text: str = "") -> LegalFeatures:
    norm = normalize_turkish(text)
    full_norm = normalize_turkish(f"{text} {sibling_text}") if sibling_text else norm
    durations = tuple(dict.fromkeys(m.group(0) for m in _DURATION_RE.finditer(norm)))
    day_kinds: set[str] = set()
    for dm in _QUALIFIED_DAY_RE.finditer(norm):
        day_kinds.add("calendar" if dm.group(1) == "takvim" else "working")
    dur_units: set[str] = set()
    for d in durations:
        for u in ("gün", "hafta", "ay", "yıl", "saat"):
            if re.search(rf"\b{u}", d):
                dur_units.add(u)
    amounts = tuple(dict.fromkeys(m.group(0) for m in _AMOUNT_RE.finditer(norm)))
    authorities = tuple(
        dict.fromkeys(
            m.group(0).strip()
            for m in _AUTHORITY_PHRASE_RE.finditer(norm)
            if not re.search(r"\b(?:düzenlenen|belirtilen|ilgili|aracı)\s+birim\w*\b", m.group(0))
        )
    )
    modalities = frozenset(name for name, pat in _MODALITY_PATTERNS.items() if pat.search(full_norm))
    return LegalFeatures(
        numbers=extract_numbers(norm),
        durations=durations,
        day_kinds=frozenset(day_kinds),
        duration_units=frozenset(dur_units),
        amounts=amounts,
        authority_mentions=authorities,
        modalities=modalities,
        has_negation=bool(_NEGATION_RE.search(full_norm)),
        has_condition=bool(_CONDITION_RE.search(full_norm)),
        has_exception=bool(_EXCEPTION_RE.search(full_norm)),
        has_date_time=bool(_WEEKDAY_OR_DATE_RE.search(norm)),
        has_location_channel=bool(_LOCATION_CHANNEL_RE.search(norm)),
    )


def _doc_family_prefix(source_path: str) -> str:
    stem = Path(source_path).stem
    return stem.split("-")[0]


def build_evidence_bundles(rows: list[dict[str, Any]]) -> list[EvidenceBundle]:
    """Build high-recall scope-aware EvidenceBundles from eligible index rows without dropping qualified clauses."""
    raw_items: list[tuple[dict[str, Any], Unit, tuple[Span, ...]]] = []
    by_ver_art_para: dict[tuple[str, str | None, str | None], list[Unit]] = defaultdict(list)
    by_article_active: dict[str, list[tuple[dict[str, Any], Unit]]] = defaultdict(list)

    from .factual_verification import is_adversarial_prompt_injection

    for row in rows:
        if not safe_text(row["text"]):
            continue
        row_units = tuple(u for u in _units(row) if not is_adversarial_prompt_injection(u.span.text))
        for unit in row_units:
            scope = (*unit.scope, *_header_spans(row, unit))
            raw_items.append((row, unit, scope))
            by_ver_art_para[(row["document_version_id"], unit.article, unit.paragraph)].append(unit)
            if unit.article is not None:
                by_article_active[unit.article].append((row, unit))

    bundles: list[EvidenceBundle] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for row, unit, scope in raw_items:
        key = (row["document_version_id"], unit.span.start, unit.span.end)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        scope_spans = {(s.start, s.end) for s in scope}
        # Attach sibling qualifiers strictly within the same governing legal scope:
        # - Narrative articles (article is not None): same (version, article, paragraph) carrying a qualifier
        #   that either starts with a linking qualifier/exception cue or shares specific stems with this unit.
        # - Tabular/Excel rows (article is None): ONLY an immediately following row that explicitly
        #   back-references the preceding rule (e.g. "belirtilen istisna", "bu hüküm").
        siblings: list[Span] = []
        unit_norm = normalize_turkish(unit.span.text)
        unit_row_m = re.search(r"çizelge\s+satırı\s+(\d+)", unit_norm)
        unit_row_num = int(unit_row_m.group(1)) if unit_row_m else None
        unit_core_stems = text_stems(unit.span.text, include_equivalents=False)
        for other in by_ver_art_para.get((row["document_version_id"], unit.article, unit.paragraph), ()):
            if other.span == unit.span or (other.span.start, other.span.end) in scope_spans:
                continue
            other_norm = normalize_turkish(other.span.text)
            if unit.article is None:
                other_row_m = re.search(r"çizelge\s+satırı\s+(\d+)", other_norm)
                other_row_num = int(other_row_m.group(1)) if other_row_m else None
                is_next_row = (
                    unit_row_num is not None
                    and other_row_num is not None
                    and other_row_num == unit_row_num + 1
                )
                is_backref = bool(
                    re.search(r"\b(?:belirtilen\s+istisna|bu\s+hüküm|bu\s+kural|bu\s+istisna|yukarıdaki)\b", other_norm)
                )
                if is_next_row and is_backref:
                    siblings.append(other.span)
            else:
                if _QUALIFIER_RE.search(other_norm) or _NEGATION_RE.search(other_norm):
                    other_stems = text_stems(other.span.text, include_equivalents=False)
                    if (
                        re.search(r"^(?:\(\d+\)\s*)?(?:ancak|yalnızca|sadece|bu\s+hüküm|istisna|hariç)", other_norm)
                        or len(unit_core_stems & other_stems) >= 2
                    ):
                        siblings.append(other.span)
        # Resolve 1-hop cross-references safely (no cycles, same document -> same family -> cross-doc active)
        xrefs: list[CrossRefLink] = []
        seen_ref_arts: set[str] = set()
        for m in _XREF_RE.finditer(normalize_turkish(unit.span.text)):
            ref_art = m.group(1) or m.group(2)
            if not ref_art or ref_art in seen_ref_arts:
                continue
            seen_ref_arts.add(ref_art)
            cands = by_article_active.get(ref_art, [])
            # Priority 1: same document_version_id (different span)
            match_pair = next(
                ((r, u) for r, u in cands if r["document_version_id"] == row["document_version_id"] and u.span != unit.span),
                None,
            )
            # Priority 2: same document family prefix (e.g., d01-ek -> d01) with active status
            if match_pair is None:
                fam = _doc_family_prefix(row["source_path"])
                match_pair = next(
                    (
                        (r, u)
                        for r, u in cands
                        if _doc_family_prefix(r["source_path"]) == fam
                        and r["document_version_id"] != row["document_version_id"]
                        and r["document_status"] == row["document_status"]
                    ),
                    None,
                )
            if match_pair is not None:
                tr, tu = match_pair
                xrefs.append(
                    CrossRefLink(
                        referenced_article=ref_art,
                        target_version_id=tr["document_version_id"],
                        target_title=tr["title"],
                        target_span=(tu.span.start, tu.span.end),
                        target_text=tu.span.text,
                        resolved=True,
                    )
                )
            else:
                xrefs.append(CrossRefLink(ref_art, None, None, None, None, False))

        combined_text = " ".join(
            [row["title"], *(s.text for s in scope), unit.span.text, *(s.text for s in siblings[:2])]
        )
        features = extract_legal_features(unit.span.text, " ".join(s.text for s in siblings[:2]))
        bundles.append(
            EvidenceBundle(
                key=key,
                row=row,
                unit=unit,
                scope=scope,
                sibling_qualifiers=tuple(siblings[:2]),
                cross_references=tuple(xrefs[:2]),
                features=features,
                stems=text_stems(combined_text, include_equivalents=True),
                full_text=combined_text,
            )
        )
    return bundles


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    bundle: EvidenceBundle
    requirement_id: int
    score: float
    lexical_overlap: float
    dense_similarity: float
    type_bonus: float
    retrieval_rank: int
    provenance: tuple[str, ...]


def score_bundle_for_requirement(
    req: InformationRequirement,
    bundle: EvidenceBundle,
    *,
    dense_sim: float = 0.0,
    retrieval_rank: int = 999,
) -> tuple[float, float, float]:
    """Deterministic multi-signal relevance score (for high-recall candidate ranking, NOT factual proof)."""
    # Hard structural filter mismatches (when explicitly requested in the question)
    if req.article and bundle.unit.article and req.article != bundle.unit.article:
        return -10.0, 0.0, -10.0
    if req.clause and bundle.unit.clause and req.clause != bundle.unit.clause:
        return -10.0, 0.0, -10.0
    if req.file_type and req.file_type != bundle.row["document_type"]:
        return -10.0, 0.0, -10.0

    # 1. Stem overlap on requirement content terms (+ smaller weight on inherited topic terms)
    hits = 0.0
    total_w = 0.0
    unit_stems = text_stems(bundle.unit.span.text, include_equivalents=True)
    for term in req.content_terms:
        t_stems = turkish_stems(term, include_equivalents=True)
        total_w += 1.0
        if t_stems & unit_stems:
            hits += 1.0
        elif t_stems & bundle.stems:
            hits += 0.65
    for term in req.inherited_topic_terms:
        if term in req.content_terms:
            continue
        t_stems = turkish_stems(term, include_equivalents=True)
        total_w += 0.4
        if t_stems & bundle.stems:
            hits += 0.4
    lex = hits / total_w if total_w > 0 else 0.0

    # 2. Answer-type & legal feature compatibility bonus
    bonus = 0.0
    f = bundle.features
    if req.answer_type == "authority":
        if f.authority_mentions:
            bonus += 0.22
    elif req.answer_type == "duration":
        if f.durations:
            bonus += 0.25
            if req.day_kind and req.day_kind in f.day_kinds:
                bonus += 0.15
            elif req.day_kind and f.day_kinds and req.day_kind not in f.day_kinds:
                bonus -= 0.35
        else:
            bonus -= 0.12
    elif req.answer_type == "amount":
        if f.amounts:
            bonus += 0.20
    elif req.answer_type == "date_time":
        if f.has_date_time:
            bonus += 0.18
    elif req.answer_type == "location_channel":
        if f.has_location_channel or f.authority_mentions:
            bonus += 0.15
    elif req.answer_type == "polarity":
        if f.has_negation or f.has_condition or f.has_exception or f.modalities:
            bonus += 0.12
    elif req.answer_type == "procedure_action":
        if f.has_condition or f.has_exception or f.modalities:
            bonus += 0.10

    if req.numbers and req.numbers <= f.numbers:
        bonus += 0.10
    if req.article and req.article == bundle.unit.article:
        bonus += 0.25

    rrf_prior = 0.12 / (1.0 + 0.25 * min(retrieval_rank, 20))
    total = 0.50 * lex + 0.38 * max(0.0, dense_sim) + bonus + rrf_prior
    return round(total, 4), round(lex, 4), round(bonus, 4)


def retrieve_requirement_candidates(
    engine: Any,
    profile: Any,
    analysis: QuestionAnalysis,
    eligible_rows: list[dict[str, Any]],
    *,
    search_filters: dict[str, Any],
) -> dict[str, Any]:
    """Run original-question + optional per-requirement retrieval and rank scope-aware bundles."""
    full_ret = engine.retrieve(analysis.original, profile, filters=search_filters)
    chunk_rank: dict[str, int] = {}
    chunk_prov: dict[str, list[str]] = defaultdict(list)

    for rank, row in enumerate(full_ret["pool"]):
        cid = row["chunk_id"]
        chunk_rank[cid] = rank
        chunk_prov[cid].append("full_query")

    req_retrievals: dict[int, dict[str, Any]] = {}
    if len(analysis.requirements) > 1:
        for req in analysis.requirements:
            # Combine requirement text with inherited topic terms for targeted retrieval
            sub_q = req.text
            if req.inherited_topic_terms:
                missing_topic = [t for t in sorted(req.inherited_topic_terms) if t not in req.text]
                if missing_topic:
                    sub_q = f"{' '.join(missing_topic)} {sub_q}"
            r_ret = engine.retrieve(sub_q, profile, filters=search_filters)
            req_retrievals[req.requirement_id] = r_ret
            for rank, row in enumerate(r_ret["pool"]):
                cid = row["chunk_id"]
                chunk_rank[cid] = min(chunk_rank.get(cid, 999), rank)
                tag = f"req_{req.requirement_id}"
                if tag not in chunk_prov[cid]:
                    chunk_prov[cid].append(tag)

    # Build bundles from all eligible retrieved chunks (preserving full recall of the merged pool)
    eligible_by_id = {row["chunk_id"]: row for row in eligible_rows}
    merged_rows = [eligible_by_id[cid] for cid in sorted(chunk_rank, key=lambda c: chunk_rank[c]) if cid in eligible_by_id]
    bundles = build_evidence_bundles(merged_rows)

    # Compute dense similarities using the index's existing embedding provider (single batched call)
    dense_scores: dict[tuple[int, tuple[str, int, int]], float] = {}
    provider = getattr(engine.index, "provider", None)
    if provider is not None and bundles:
        req_texts = [
            (" ".join(sorted(r.inherited_topic_terms)) + " " + r.text).strip()
            for r in analysis.requirements
        ]
        bundle_texts = [f"{b.row['title']}: {b.unit.span.text}" for b in bundles]
        try:
            q_vecs = provider.embed(req_texts)
            b_vecs = provider.embed(bundle_texts)
            for req, qv in zip(analysis.requirements, q_vecs):
                for b, bv in zip(bundles, b_vecs):
                    dense_scores[(req.requirement_id, b.key)] = _cosine(qv, bv)
        except Exception:
            pass

    per_req: dict[int, list[RankedCandidate]] = {}
    for req in analysis.requirements:
        ranked: list[RankedCandidate] = []
        for b in bundles:
            r_rank = chunk_rank.get(b.row["chunk_id"], 999)
            d_sim = dense_scores.get((req.requirement_id, b.key), 0.0)
            sc, lex, bonus = score_bundle_for_requirement(req, b, dense_sim=d_sim, retrieval_rank=r_rank)
            if sc <= -5.0:
                continue
            ranked.append(
                RankedCandidate(
                    bundle=b,
                    requirement_id=req.requirement_id,
                    score=sc,
                    lexical_overlap=lex,
                    dense_similarity=round(d_sim, 4),
                    type_bonus=bonus,
                    retrieval_rank=r_rank,
                    provenance=tuple(chunk_prov.get(b.row["chunk_id"], ("eligible",))),
                )
            )
        ranked.sort(key=lambda c: (-c.score, c.retrieval_rank, c.bundle.key))
        per_req[req.requirement_id] = ranked

    return {
        "full_retrieval": full_ret,
        "req_retrievals": req_retrievals,
        "bundles": bundles,
        "per_requirement": per_req,
        "merged_chunk_ids": list(chunk_rank.keys()),
    }


@dataclass(frozen=True, slots=True)
class PackedContext:
    slots: dict[str, EvidenceBundle]
    concise_payloads: list[dict[str, Any]]
    per_requirement_slot_ids: dict[int, list[str]]
    estimated_tokens: int
    budget_exceeded: bool


def _estimate_tokens(text: str, token_counter: Any = None) -> int:
    if token_counter is not None:
        return int(token_counter(text))
    # Conservative Turkish subword ratio (~2.8 chars/token) when tokenizer is unavailable
    return max(1, math.ceil(len(text) / 2.8))


def pack_coverage_aware_context(
    analysis: QuestionAnalysis,
    per_requirement: dict[int, list[RankedCandidate]],
    *,
    max_units: int = 6,
    max_per_requirement: int = 4,
    context_tokens: int = 2048,
    output_tokens: int = 256,
    system_overhead_tokens: int = 260,
    id_prefix: str = "S",
    token_counter: Any = None,
) -> PackedContext:
    """Round-robin coverage-aware context packing with neutral IDs and zero qualifier truncation."""
    import json

    budget = max(128, context_tokens - output_tokens - system_overhead_tokens - _estimate_tokens(analysis.original, token_counter))
    req_ids = [r.requirement_id for r in analysis.requirements]

    chosen_bundles: list[EvidenceBundle] = []
    chosen_keys: set[tuple[str, int, int]] = set()
    req_to_keys: dict[int, list[tuple[str, int, int]]] = {rid: [] for rid in req_ids}
    used_tokens = 0
    budget_exceeded = False

    for depth in range(max_per_requirement):
        for rid in req_ids:
            cands = per_requirement.get(rid, [])
            if depth >= len(cands):
                continue
            b = cands[depth].bundle
            if b.key in chosen_keys:
                if b.key not in req_to_keys[rid]:
                    req_to_keys[rid].append(b.key)
                continue
            if len(chosen_bundles) >= max_units:
                continue
            cand_id = f"{id_prefix}{len(chosen_bundles) + 1}"
            payload = b.concise_view(cand_id)
            toks = _estimate_tokens(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), token_counter)
            if used_tokens + toks > budget:
                if not chosen_bundles:
                    budget_exceeded = True
                continue
            chosen_bundles.append(b)
            chosen_keys.add(b.key)
            req_to_keys[rid].append(b.key)
            used_tokens += toks

    slots: dict[str, EvidenceBundle] = {}
    key_to_sid: dict[tuple[str, int, int], str] = {}
    concise_payloads: list[dict[str, Any]] = []
    for idx, b in enumerate(chosen_bundles, 1):
        sid = f"{id_prefix}{idx}"
        slots[sid] = b
        key_to_sid[b.key] = sid
        concise_payloads.append(b.concise_view(sid))

    per_req_slots = {
        rid: [key_to_sid[k] for k in keys if k in key_to_sid]
        for rid, keys in req_to_keys.items()
    }
    return PackedContext(
        slots=slots,
        concise_payloads=concise_payloads,
        per_requirement_slot_ids=per_req_slots,
        estimated_tokens=used_tokens + system_overhead_tokens,
        budget_exceeded=budget_exceeded,
    )
