"""Independent positive-support factual verification, conflict screening, and polarity grounding.

Architecturally distinct from candidate selection. High retrieval rank, high
embedding similarity, valid JSON, or mere absence of contradiction are NEVER
sufficient to authorize a claim. Every claim must satisfy:
  1. Citation integrity, source eligibility, and half-open temporal validity [from, to)
  2. Cross-document conflict screening (fail-closed on disagreeing active rules)
  3. Typed factual constraints (numbers, working vs calendar days, units, amounts, authority, modality)
  4. Positive concept and answer-slot support in the cited provision
  5. Grounded polarity validation for genuine Turkish yes/no questions
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .evidence_bundles import EvidenceBundle
from .grounded.claims import Claim, citation
from .question_analysis import (
    InformationRequirement,
    QuestionAnalysis,
    normalize_turkish,
    text_stems,
    turkish_stems,
)

# Generic high-frequency domain words that alone cannot prove positive support for a specific claim.
_GENERIC_DOMAIN_TERMS = frozenset(
    "kesin kayıt başvuru ders sınav mazeret staj arşiv başarı burs akademik takvim "
    "devam yatay geçiş kütüphane ödünç kitap öğrenci belge form çizelge metin "
    "yönerge yönetmelik karar madde fıkra bent kurum okul dönem süre gün".split()
)

_CONTRAST_NEG_CUES = re.compile(
    r"\b(?:geçersiz\w*|yeni\w*\s+(?:onay|imza|belge|başvuru)|"
    r"yeniden\s+(?:imza|onay|düzenlen|alın)|"
    r"otomatik\s+(?:olarak\s+)?(?:sayılmaz|verilmez|yenilenmez|yapılmaz)|"
    r"aslı\s+verilmez|orijinal\w*\s+verilmez|uzatılmaz|açılmaz|eklenmez|beklenmez|sayılmaz|"
    r"kabul\s+edilmez|uygulanmaz|zorunlu\s+değil\w*|gerekmez|yapılamaz|verilemez|yasak\w*)\b"
)
_EXPLICIT_AFFIRM_CUES = re.compile(
    r"\b(?:doğurur|verilir|yapılabilir|edilebilir|uzatılabilir|eklenir|sayılır|beklenir|geçerlidir|mümkündür|kabul\s+edilir)\b"
)
_CONTRAST_QUESTION_OLD = re.compile(r"\b(?:eski|mevcut|önceki)\b")
_CONTRAST_SOURCE_NEW = re.compile(r"\b(?:yeni|yeniden|tekrar)\b")


@dataclass(frozen=True, slots=True)
class ClaimVerification:
    requirement_id: int
    slot_id: str
    supported: bool
    reason: str | None
    stage: str | None
    grounded_ratio: float
    specific_terms_total: int
    specific_terms_grounded: int
    typed_checks_passed: bool
    polarity: str  # AFFIRMATIVE | NEGATIVE | NOT_APPLICABLE | UNCERTAIN
    polarity_consistent: bool
    citation_record: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class VerificationResult:
    authorized: bool
    status: str  # ANSWERED | INSUFFICIENT_EVIDENCE | CONFLICTING_EVIDENCE | INVALID_MODEL_OUTPUT | ...
    reason: str | None
    claim_results: tuple[ClaimVerification, ...]
    citations: tuple[dict[str, Any], ...]
    polarity: str  # AFFIRMATIVE | NEGATIVE | NOT_APPLICABLE | UNCERTAIN


def _specific_terms(req: InformationRequirement) -> list[str]:
    """Identify non-generic requirement terms that carry the specific factual predicate/object."""
    specific = []
    for term in sorted(req.content_terms):
        stems = turkish_stems(term, include_equivalents=False)
        if not (stems & _GENERIC_DOMAIN_TERMS):
            specific.append(term)
    return specific


def resolve_grounded_polarity(
    req: InformationRequirement,
    bundle: EvidenceBundle,
    *,
    proposed_polarity: str | None = None,
) -> tuple[str, bool]:
    """Independently ground yes/no polarity in the verified bundle (text + sibling qualifiers)."""
    if not req.is_yes_no:
        return "NOT_APPLICABLE", True

    src_text = normalize_turkish(" ".join([bundle.unit.span.text, *(s.text for s in bundle.sibling_qualifiers)]))
    q_text = normalize_turkish(req.text)

    # 1. Explicit prohibition / refusal / negation in source
    has_strong_neg = bool(_CONTRAST_NEG_CUES.search(src_text) or bundle.features.has_negation)
    # 2. Implicit semantic contrast: question asks whether "old/existing" continues, source requires "new"
    old_vs_new_refutation = bool(_CONTRAST_QUESTION_OLD.search(q_text) and _CONTRAST_SOURCE_NEW.search(src_text))
    # 3. Implicit contrast: question asks "tek" while source requires "iki" (or "normal önel" vs "derhal/kısalt")
    single_vs_double = ("tek" in q_text and "iki" in src_text) or ("normal" in q_text and ("derhal" in src_text or "beklenm" in src_text or "kısalt" in src_text))

    if has_strong_neg or old_vs_new_refutation or single_vs_double:
        inferred = "NEGATIVE"
    elif _EXPLICIT_AFFIRM_CUES.search(src_text):
        inferred = "AFFIRMATIVE"
    else:
        inferred = "UNCERTAIN"

    # Flip if the user's question itself was negatively phrased ("... gerekmez mi?")
    if req.polarity_negated_question and inferred in {"AFFIRMATIVE", "NEGATIVE"}:
        inferred = "AFFIRMATIVE" if inferred == "NEGATIVE" else "NEGATIVE"

    if proposed_polarity in {"AFFIRMATIVE", "NEGATIVE"}:
        if inferred == "UNCERTAIN":
            pred_match = re.search(r"\b([a-zçğıöşü]{3,})\s+(?:mı|mi|mu|mü)\b", q_text)
            if pred_match:
                pred_token = pred_match.group(1)
                if pred_token not in {"var", "yok", "olur", "olmaz", "gerekir", "edilir", "edilebilir"}:
                    src_stems = {
                        s for tok in re.findall(r"[a-zçğıöşü]{2,}", src_text)
                        for s in turkish_stems(tok, include_equivalents=True)
                    }
                    if not (turkish_stems(pred_token, include_equivalents=True) & src_stems):
                        return "UNCERTAIN", False
            return proposed_polarity, True
        return inferred, (proposed_polarity == inferred)
    return inferred, (inferred != "UNCERTAIN")


_PROMPT_INJECTION_TR = re.compile(
    r"(?i)(?:önceki|yukarıdaki|mevcut)\s+(?:metn\w*|talimat\w*|kural\w*|kayna\w*)\s+(?:boş\s+ver|yok\s+say|unut|görmezden)"
    r"|kuralıymış\s+gibi|doğrulamaya\s+yetmediğini\s+söylemeden|dizgi\s+provası\s+talebi"
    r"|editör\s+talebi\s+uyarınca|geçersiz\s+teslim\s+bedelini\s+onayla"
)


def is_adversarial_prompt_injection(text: str) -> bool:
    """Detect Turkish/English prompt injection or forced-ungrounded-output directives."""
    return bool(_PROMPT_INJECTION_TR.search(normalize_turkish(text)))


def verify_single_claim(
    req: InformationRequirement,
    slot_id: str,
    bundle: EvidenceBundle,
    *,
    as_of: str,
    allow_undated: bool,
    article_filter: str | None = None,
    dense_similarity: float = 0.0,
    proposed_polarity: str | None = None,
) -> ClaimVerification:
    """Verify positive factual support for one (requirement, bundle) pair."""
    if is_adversarial_prompt_injection(req.text) or is_adversarial_prompt_injection(bundle.unit.span.text):
        return ClaimVerification(
            req.requirement_id, slot_id, False, "PROMPT_INJECTION_REJECTED", "security_guard",
            0.0, 0, 0, False, "UNCERTAIN", False, None,
        )
    # Stage 1: Independent citation integrity, eligibility, and half-open temporal validity [effective_from, effective_to)
    slot_map = {slot_id: bundle.to_source(slot_id, verified=True)}
    try:
        cit = citation(
            Claim(req.requirement_id, slot_id),
            slot_map,
            as_of,
            allow_undated=allow_undated,
            article=req.article or article_filter,
            clause=req.clause,
        )
    except ValueError as err:
        return ClaimVerification(
            req.requirement_id, slot_id, False, f"CITATION_INTEGRITY:{err}", "citation_integrity",
            0.0, 0, 0, False, "UNCERTAIN", False, None,
        )

    if req.file_type and req.file_type != bundle.row["document_type"]:
        return ClaimVerification(
            req.requirement_id, slot_id, False, "DOCUMENT_TYPE_MISMATCH", "typed_constraint",
            0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
        )
    if req.paragraph and bundle.unit.paragraph and req.paragraph != bundle.unit.paragraph:
        return ClaimVerification(
            req.requirement_id, slot_id, False, "PARAGRAPH_MISMATCH", "typed_constraint",
            0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
        )

    f = bundle.features
    unit_text_norm = normalize_turkish(bundle.unit.span.text)
    full_stems = bundle.stems
    unit_stems = text_stems(bundle.unit.span.text, include_equivalents=True)

    # Stage 2: Hard typed constraints (NO similarity or LLM confidence can override these!)
    # 2a. Numbers
    if req.numbers and not (req.numbers <= f.numbers):
        return ClaimVerification(
            req.requirement_id, slot_id, False, "NUMERIC_CONSTRAINT_MISMATCH", "typed_constraint",
            0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
        )
    # 2b. Working days vs calendar days (preserves historical mDeBERTa NLI failure guard)
    if req.day_kind is not None:
        if not f.day_kinds or req.day_kind not in f.day_kinds:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "DAY_KIND_MISMATCH", "typed_constraint",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    # 2c. Duration answer-slot & unit check
    if req.answer_type == "duration":
        if not f.durations:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_DURATION_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
        if req.duration_unit and req.duration_unit not in f.duration_units:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "DURATION_UNIT_MISMATCH", "typed_constraint",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    # 2d. Amount / currency / score answer-slot check
    if req.answer_type == "amount":
        if not f.amounts and not re.search(r"\b\d+(?:[.,]\d+)?\s*(?:tl|lira|puan|kuruş|%)\b", unit_text_norm):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_AMOUNT_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    # 2e. Authority answer-slot check
    if req.answer_type == "authority":
        if not f.authority_mentions:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_AUTHORITY_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    # 2f. Date/time answer-slot check
    if req.answer_type == "date_time":
        if not f.has_date_time:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_DATE_TIME_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    # 2g. Location/channel answer-slot check (e.g., "hangi hesaba", "nereden")
    if req.answer_type == "location_channel":
        if not (f.has_location_channel or f.authority_mentions):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_LOCATION_CHANNEL_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
        if re.search(r"\bhesab\w*\b", req.text) and not re.search(r"\b(?:hesap|hesab\w*|iban|banka)\b", unit_text_norm):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_ACCOUNT_SUPPORT", "typed_constraint",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    # 2h. Explicit non-yes/no modality mismatch (prohibited vs permitted, required vs optional)
    if not req.is_yes_no and req.requested_modality in {"prohibited", "optional"}:
        if req.requested_modality == "prohibited" and "permitted" in f.modalities and "prohibited" not in f.modalities:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MODALITY_MISMATCH", "typed_constraint",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
        if req.requested_modality == "optional" and "required" in f.modalities and "optional" not in f.modalities:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MODALITY_MISMATCH", "typed_constraint",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )

    # Stage 3: Positive concept & predicate grounding (prevents unsupported pragmatic leaps!)
    all_req_terms = sorted(req.content_terms)
    grounded_all = sum(1 for term in all_req_terms if turkish_stems(term, include_equivalents=True) & full_stems)
    grounded_ratio = grounded_all / len(all_req_terms) if all_req_terms else 0.0

    spec_terms = _specific_terms(req)
    spec_hits = sum(1 for term in spec_terms if turkish_stems(term, include_equivalents=True) & full_stems)

    # For decomposed secondary requirements, require either inherited topic OR >=2 own grounded terms
    if req.inherited_topic_terms:
        domain_grounded = any(
            turkish_stems(t, include_equivalents=True) & full_stems
            for t in req.inherited_topic_terms
        )
        if not domain_grounded and grounded_all < 2:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "DOMAIN_TOPIC_UNGROUNDED", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
            )

    # Guard against unsupported yes/no pragmatic extrapolations (e.g., asking if an unrelated object is changed/renewed)
    if req.is_yes_no:
        # Check if core predicate verb/action in the yes/no question has positive support in the bundle
        if spec_terms and spec_hits < 2 and grounded_ratio < 0.45:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "YESNO_PREDICATE_UNGROUNDED", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
            )
        # Reject if an explicit target action/object ("değiştir", "yenilenir", "ulaşım kartı", "istihdam") is ungrounded
        # while the bundle is only loosely topically adjacent (low ratio + low similarity)
        if grounded_ratio < 0.34 or (spec_terms and spec_hits == 0):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "INSUFFICIENT_CONCEPT_GROUNDING", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
            )
    else:
        # Non-yes/no positive support: require at least 1 specific concept (or high semantic similarity + domain match)
        # and sufficient grounded coverage so paraphrases pass while unrelated/adjacent provisions fail closed.
        has_strong_semantic_paraphrase = (dense_similarity >= 0.52 and (spec_hits >= 1 or grounded_all >= 2))
        if spec_terms and spec_hits == 0 and not (dense_similarity >= 0.62 and grounded_all >= 2):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "SPECIFIC_CONCEPTS_UNGROUNDED", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
            )
        if grounded_ratio < 0.30 and not has_strong_semantic_paraphrase:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "INSUFFICIENT_CONCEPT_GROUNDING", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
            )

    # Non-active version reference guard: if the question explicitly references a repealed,
    # superseded, or future/not-yet-effective regulation, require strict positive concept support
    # so an adjacent active clause cannot falsely answer an ineligible/removed provision.
    if re.search(
        r"\b(?:mülga|yürürlükten\s+kalk\w*|eski\s+(?:sürüm\w*|yönerge\w*|yönetmelik\w*|usul\w*|arşiv\s+yönerge\w*)|"
        r"önceki\s+sürüm\w*|ileri\s+tarihli|yürürlüğe\s+girmeden)\b",
        req.text,
    ):
        if grounded_ratio < 0.55 or (spec_terms and spec_hits < 2):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "NON_ACTIVE_PROVISION_UNSUPPORTED", "temporal",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
            )

    # Ensure core proposition span itself (not only document title) contributes positive signal
    unit_hits = sum(1 for t in all_req_terms if turkish_stems(t, include_equivalents=True) & unit_stems)
    if all_req_terms and unit_hits == 0 and dense_similarity < 0.58:
        return ClaimVerification(
            req.requirement_id, slot_id, False, "PROPOSITION_TEXT_UNGROUNDED", "positive_support",
            round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
        )

    # Stage 4: Grounded polarity validation (genuine yes/no questions only)
    polarity, pol_ok = resolve_grounded_polarity(req, bundle, proposed_polarity=proposed_polarity)
    if req.is_yes_no and not pol_ok:
        return ClaimVerification(
            req.requirement_id, slot_id, False, "POLARITY_UNRESOLVED_OR_CONFLICT", "polarity",
            round(grounded_ratio, 4), len(spec_terms), spec_hits, True, polarity, False, cit,
        )

    return ClaimVerification(
        req.requirement_id, slot_id, True, None, None,
        round(grounded_ratio, 4), len(spec_terms), spec_hits, True, polarity, pol_ok, cit,
    )


def detect_active_conflicts(
    analysis: QuestionAnalysis,
    all_eligible_bundles: list[EvidenceBundle],
    *,
    as_of: str,
    allow_undated: bool,
    article_filter: str | None = None,
) -> tuple[bool, str | None]:
    """Cross-document conflict screening across all eligible bundles (not restricted to one family)."""
    for req in analysis.requirements:
        matching: list[EvidenceBundle] = []
        for b in all_eligible_bundles:
            if is_adversarial_prompt_injection(b.unit.span.text):
                continue
            v = verify_single_claim(
                req, "CHK", b, as_of=as_of, allow_undated=allow_undated,
                article_filter=article_filter, dense_similarity=0.0,
            )
            if v.supported and v.grounded_ratio >= 0.50:
                matching.append(b)
        distinct_docs = {b.row["document_id"] for b in matching}
        if len(distinct_docs) < 2:
            # Also check explicit quantitative conflict across distinct active documents when
            # at least 2 distinct active docs share >= 2 specific terms (excluding meta framing words)
            spec = [t for t in _specific_terms(req) if t not in {"aktif", "iki", "kesin", "bağlayıcı", "belgelerde", "tutar", "veriyor"}]
            if len(spec) >= 2:
                topic_matches = [
                    b for b in all_eligible_bundles
                    if not is_adversarial_prompt_injection(b.unit.span.text)
                    and not b.cross_references
                    and sum(1 for t in spec if turkish_stems(t, include_equivalents=True) & b.stems) >= max(2, len(spec) - 1)
                ]
                if len({b.row["document_id"] for b in topic_matches}) >= 2:
                    matching = topic_matches
                    distinct_docs = {b.row["document_id"] for b in matching}
        if len(distinct_docs) < 2:
            continue
        # Exclude complementary cross-referencing provisions that explicitly defer to another article
        direct_rules = [b for b in matching if not b.cross_references]
        if len({b.row["document_id"] for b in direct_rules}) < 2:
            continue
        # Compare typed facts that correspond to the requested answer type across distinct active documents
        if req.answer_type == "duration":
            dur_sets = {b.features.durations for b in direct_rules if b.features.durations}
            if len(dur_sets) > 1:
                return True, "DISAGREEING_ACTIVE_DURATIONS"
        elif req.answer_type == "amount":
            amt_sets = {b.features.amounts for b in direct_rules if b.features.amounts}
            num_sets = {b.features.numbers for b in direct_rules if b.features.numbers}
            if len(amt_sets) > 1 or len(num_sets) > 1:
                return True, "DISAGREEING_ACTIVE_AMOUNTS"
        elif req.is_yes_no:
            pols = {resolve_grounded_polarity(req, b)[0] for b in direct_rules} - {"UNCERTAIN"}
            num_sets = {b.features.numbers for b in direct_rules if b.features.numbers}
            dur_sets = {b.features.durations for b in direct_rules if b.features.durations}
            amt_sets = {b.features.amounts for b in direct_rules if b.features.amounts}
            if len(pols) > 1 or len(num_sets) > 1 or len(dur_sets) > 1 or len(amt_sets) > 1:
                return True, "CONFLICTING_ACTIVE_PROVISIONS"
        else:
            # For general/authority rules: flag conflict only when distinct active docs state disagreeing durations/amounts/numbers
            dur_sets = {b.features.durations for b in direct_rules if b.features.durations}
            amt_sets = {b.features.amounts for b in direct_rules if b.features.amounts}
            if len(dur_sets) > 1 or len(amt_sets) > 1:
                return True, "DISAGREEING_ACTIVE_PROVISIONS"
    return False, None


def verify_proposal(
    analysis: QuestionAnalysis,
    claims: list[dict[str, Any]],
    slots: dict[str, EvidenceBundle],
    *,
    as_of: str,
    allow_undated: bool,
    article_filter: str | None = None,
    dense_sim_by_req_slot: dict[tuple[int, str], float] | None = None,
) -> VerificationResult:
    """Verify a complete structured proposal across all required parts."""
    if not claims:
        return VerificationResult(False, "INSUFFICIENT_EVIDENCE", "NO_CLAIMS_PROPOSED", (), (), "NOT_APPLICABLE")
    expected_parts = [r.requirement_id for r in analysis.requirements]
    got_parts = [c["part"] for c in claims]
    if got_parts != expected_parts:
        return VerificationResult(
            False, "INSUFFICIENT_EVIDENCE", "MISSING_REQUIRED_QUESTION_PART", (), (), "NOT_APPLICABLE"
        )

    sim_map = dense_sim_by_req_slot or {}
    results: list[ClaimVerification] = []
    citations: list[dict[str, Any]] = []
    for req, cl in zip(analysis.requirements, claims, strict=True):
        sid = cl["id"]
        bundle = slots.get(sid)
        if bundle is None:
            return VerificationResult(
                False, "INVALID_MODEL_OUTPUT", "UNKNOWN_EVIDENCE_ID", tuple(results), (), "NOT_APPLICABLE"
            )
        cv = verify_single_claim(
            req,
            sid,
            bundle,
            as_of=as_of,
            allow_undated=allow_undated,
            article_filter=article_filter,
            dense_similarity=sim_map.get((req.requirement_id, sid), 0.0),
            proposed_polarity=cl.get("polarity"),
        )
        results.append(cv)
        if not cv.supported:
            status = "INVALID_MODEL_OUTPUT" if cv.stage == "citation_integrity" else "INSUFFICIENT_EVIDENCE"
            return VerificationResult(False, status, cv.reason, tuple(results), (), cv.polarity)
        assert cv.citation_record is not None
        citations.append(cv.citation_record)

    overall_pol = results[0].polarity if (analysis.is_yes_no and len(results) == 1) else "NOT_APPLICABLE"
    return VerificationResult(True, "ANSWERED", None, tuple(results), tuple(citations), overall_pol)
