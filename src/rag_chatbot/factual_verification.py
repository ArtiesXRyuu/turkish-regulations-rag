"""Independent positive-support factual verification, conflict screening, and polarity grounding.

Architecturally distinct from candidate selection. High retrieval rank, high
embedding similarity, valid JSON, or mere absence of contradiction are NEVER
sufficient to authorize a claim. Every claim must satisfy:
  1. Citation integrity, source eligibility, and half-open temporal validity [from, to)
  2. Cross-document and same-document conflict screening (authority, modality, numbers, polarity)
  3. Typed factual constraints (numbers, working vs calendar days, units, amounts, authority, modality)
  4. Genuine positive relation, actor, condition, and unresolved cross-reference grounding
  5. Predicate- and argument-scoped polarity validation for genuine Turkish yes/no questions
  6. Traceable answer-level grounding ensuring no extra unsupported statements are published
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

# Structural/boilerplate words that alone cannot prove positive factual support for a specific claim.
# Domain topic discriminators (e.g. burs, staj, arşiv, kütüphane, mazeret, geçiş, devam, sınav) MUST stay specific!
_GENERIC_DOMAIN_TERMS = frozenset(
    "kurgusal test belge form çizelge metin yönerge yönetmelik karar "
    "madde fıkra bent kurum okul dönem süre gün öğrenci başvuru".split()
)

_CONTRAST_NEG_CUES = re.compile(
    r"\b(?:geçersiz\w*|yeni\w*\s+(?:onay|imza|belge|başvuru)|"
    r"yeniden\s+(?:imza|onay|düzenlen|alın)|"
    r"otomatik\s+(?:olarak\s+)?(?:sayılmaz|verilmez|yenilenmez|yapılmaz)|"
    r"aslı\s+verilmez|orijinal\w*\s+verilmez|uzatılmaz|uzatılamaz|açılmaz|eklenmez|beklenmez|sayılmaz|"
    r"kabul\s+edilmez|uygulanmaz|zorunlu\s+değil\w*|gerekmez|yapılamaz|yapılmaz|verilemez|verilmez|"
    r"edilemez|edilmez|yasak\w*|izin\s+verilmez|mümkün\s+değil\w*)\b"
)
_EXPLICIT_AFFIRM_CUES = re.compile(
    r"\b(?:doğurur|verilir|yapılabilir|yapabilir|edilebilir|edebilir|uzatılabilir|eklenir|"
    r"sayılır|beklenir|geçerlidir|mümkündür|kabul\s+edilir|uygulanır|izin\s+verilir|tanınır|hak\s+kazanır|"
    r"[a-zçğıöşü]{3,}(?:abilir|ebilir))\b"
)
_OBLIGATION_CUES = re.compile(r"\b(?:zorunlu\w*|mecburi\w*|gerekir|gereklidir|şarttır|istenir|sunulur)\b")
_PERMISSION_Q_CUES = re.compile(r"\b(?:yapabilir|yapılabilir|edebilir|edilebilir|verilebilir|uzatılabilir|alabilir|kullanabilir|izin\s+var)\b")
_CONTRAST_QUESTION_OLD = re.compile(r"\b(?:eski|mevcut|önceki)\b")
_CONTRAST_SOURCE_NEW = re.compile(r"\b(?:yeni|yeniden|tekrar)\b")
_CONDITIONAL_SCOPE_RE = re.compile(
    r"\b(?:halinde|hâlinde|durumunda|istisna\w*|hariç|dışında|ancak|yalnızca|sadece|koşul\w*|şart\w*|afet)\b"
)
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+")

# Mutually exclusive Turkish academic/regulatory actor categories.
_ACTOR_OPPOSITIONS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"\blisans\b(?!üstü)"), re.compile(r"\b(?:lisansüstü|yüksek\s+lisans|doktora)\b")),
    (re.compile(r"\b(?:lisansüstü|yüksek\s+lisans|doktora)\b"), re.compile(r"\blisans\b(?!üstü)")),
    (re.compile(r"\btam\s+zamanlı\b"), re.compile(r"\byarı\s+zamanlı\b")),
    (re.compile(r"\byarı\s+zamanlı\b"), re.compile(r"\btam\s+zamanlı\b")),
    (re.compile(r"\bburslu\b"), re.compile(r"\bburssuz\b")),
    (re.compile(r"\bburssuz\b"), re.compile(r"\bburslu\b")),
)

# Distinctive action/relation markers that must be positively grounded when requested in a question.
_DISTINCT_ACTION_GROUPS: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = (
    (re.compile(r"\bkayıt\s+sil\w*\b"), frozenset({"sil", "silme", "silin", "ilişik"})),
    (re.compile(r"\b(?:ücret\w*|harç\w*)\s+iade\w*\b|\biade\w*\s+(?:ed\w*|talep\w*|alın\w*)\b"), frozenset({"iade", "geri"})),
    (re.compile(r"\bdanışman\w*\s+değiştir\w*\b"), frozenset({"değiş", "değiştir"})),
    (re.compile(r"\bmuafiyet\w*\b"), frozenset({"muaf", "muafiyet"})),
    (re.compile(r"\bkayıt\s+dondur\w*\b"), frozenset({"dondur", "askı", "ara"})),
    (re.compile(r"\b(?:sonuç\w*|not\w*)\s+ilan\w*\b"), frozenset({"ilan", "duyur", "sonuç"})),
)

# Explicit condition markers that, when requested, cannot be answered by an unconditional/opposite rule.
_EXPLICIT_CONDITIONS: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = (
    (re.compile(r"\bafet\b"), frozenset({"afet", "olağanüstü", "mücbir"})),
    (re.compile(r"\bçakışma\w*\b"), frozenset({"çakış", "çakışma"})),
    (re.compile(r"\bkoruma\s+alt\w*\b|\bfiziksel\s+koruma\b"), frozenset({"korum", "koruma"})),
    (re.compile(r"\bresmî\s+temsil\b|\bresmi\s+temsil\b"), frozenset({"temsil", "resmî", "resmi"})),
    (re.compile(r"\bkoşullu\s+kesin\s+kayıt\b"), frozenset({"koşul", "koşullu", "geçici"})),
)

_DELEGATION_XREF_RE = re.compile(
    r"\b\d+\s*(?:inci|ıncı|uncu|üncü|nci|ncı|\.)\s+madde\w*\s+(?:göre|uyarınca|hükümler\w*)\b"
)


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
    high_spec_total: int = 0
    high_spec_grounded: int = 0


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


def _clause_relevance(clause_norm: str, pred_stems: frozenset[str], q_spec_stems: frozenset[str], q_all_stems: frozenset[str]) -> tuple[bool, int, int]:
    """Score whether a single clause governs the interrogated predicate and arguments."""
    c_stems = text_stems(clause_norm, include_equivalents=True)
    pred_hit = bool(pred_stems and (pred_stems & c_stems))
    spec_overlap = len(q_spec_stems & c_stems)
    all_overlap = len(q_all_stems & c_stems)
    score = (4 if pred_hit else 0) + 3 * spec_overlap + all_overlap
    return pred_hit, spec_overlap, score


_AFFIRM_EXCEPTION_RE = re.compile(
    r"\b(?:(?:yasak\w*|kısıtlama\w*|engel\w*)\s+(?:kural\w*\s+)?(?:istisna\w*|dışındadır|kapsam\w*\s+dışında\w*|uygulanmaz|tabi\s+değil\w*|muaf\w*)|"
    r"istisnasıdır|istisna\s+olarak\s+kabul\s+edilir|muaftır|muaf\s+tutulur|serbesttir)\b"
)


def _polarity_of_clause(clause_norm: str, q_norm: str, pred_token: str | None) -> str:
    """Evaluate polarity strictly within one governing clause, recognizing explicit affirmative exceptions."""
    if _AFFIRM_EXCEPTION_RE.search(clause_norm):
        # An explicit exception/exemption from a prohibition is AFFIRMATIVE unless the question asks whether it is prohibited.
        if not re.search(r"\b(?:yasak\s+mı|yasaklanmış\s+mı|yasaktır\s+mı)\b", q_norm):
            return "AFFIRMATIVE"

    has_neg = bool(_CONTRAST_NEG_CUES.search(clause_norm) or re.search(r"\b[a-zçğıöşü]{3,}(?:maz|mez|mıyor|miyor|muyor|müyor)\b", clause_norm))
    old_vs_new = bool(_CONTRAST_QUESTION_OLD.search(q_norm) and _CONTRAST_SOURCE_NEW.search(clause_norm))
    single_vs_double = (
        ("tek" in q_norm and "iki" in clause_norm)
        or ("normal" in q_norm and ("derhal" in clause_norm or "beklenm" in clause_norm or "kısalt" in clause_norm))
    )
    if has_neg or old_vs_new or single_vs_double:
        if has_neg and not old_vs_new and not single_vs_double:
            cond_only = re.search(r"\b(?:süre\s+bitiminden\s+sonra|gecikme\s+halinde|mücbir\s+sebep\s+dışında|yetkisiz\s+hallerde)\b", clause_norm)
            if cond_only and not re.search(r"\b(?:süre\s+bitim\w*|gecikme\w*|mücbir|yetkisiz)\b", q_norm):
                return "UNCERTAIN"
        return "NEGATIVE"
    if _EXPLICIT_AFFIRM_CUES.search(clause_norm):
        return "AFFIRMATIVE"
    if pred_token and _PERMISSION_Q_CUES.search(q_norm) and _OBLIGATION_CUES.search(clause_norm):
        if not re.search(r"\b(?:isteğe\s+bağlı|zorunlu\s+olmadan|ihtiyari)\b", q_norm):
            return "AFFIRMATIVE"
    return "UNCERTAIN"


def resolve_grounded_polarity(
    req: InformationRequirement,
    bundle: EvidenceBundle,
    *,
    proposed_polarity: str | None = None,
) -> tuple[str, bool]:
    """Independently ground yes/no polarity scoped to the interrogated predicate, arguments, and exceptions."""
    if not req.is_yes_no:
        return "NOT_APPLICABLE", True

    q_text = normalize_turkish(req.text)
    unit_norm = normalize_turkish(bundle.display_text)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(unit_norm) if c.strip()]
    if not clauses:
        clauses = [unit_norm]

    # Detect compound yes/no predicates ("... yapabilir ve ... ödemez mi?")
    if re.search(r"\b(?:yapabilir|edebilir|verilir|alabilir|zorunludur)\s+ve\s+[a-zçğıöşü\s]{2,40}\b(?:mı|mi|mu|mü)\b", q_text):
        parts = [p.strip() for p in re.split(r"\bve\b", q_text, maxsplit=1)]
        if len(parts) == 2 and re.search(r"\b(?:ödemez|yapmaz|vermez|gerekmez|etmez|alınmaz|olmaz)\b", parts[1]):
            part2_tokens = [t for t in re.findall(r"[a-zçğıöşü]{3,}", parts[1]) if t not in {"mi", "mı", "mu", "mü"}]
            u_stems = text_stems(unit_norm, include_equivalents=True)
            if not all(turkish_stems(t, include_equivalents=True) & u_stems for t in part2_tokens[:2]):
                return "UNCERTAIN", False

    pred_match = re.search(r"\b([a-zçğıöşü]{3,})\s+(?:mı|mi|mu|mü)\b", q_text)
    pred_token = pred_match.group(1) if pred_match else None
    aux_verbs = {"var", "yok", "olur", "olmaz", "gerekir", "edilir", "edilebilir", "edilmez", "yapılır", "yapılabilir", "yapılmaz"}
    pred_stem_set: set[str] = set()
    if pred_token:
        if pred_token not in aux_verbs:
            pred_stem_set.update(turkish_stems(pred_token, include_equivalents=True))
        else:
            lv_match = re.search(rf"\b([a-zçğıöşü]{{3,}})\s+{re.escape(pred_token)}\s+(?:mı|mi|mu|mü)\b", q_text)
            if lv_match:
                pred_stem_set.update(turkish_stems(lv_match.group(1), include_equivalents=True))
    pred_stems: frozenset[str] = frozenset(pred_stem_set)
    q_spec_stems = frozenset(
        s for t in _specific_terms(req) for s in turkish_stems(t, include_equivalents=True)
    )
    q_all_stems = frozenset(
        s for t in req.content_terms for s in turkish_stems(t, include_equivalents=True)
    )

    scored_clauses: list[tuple[int, int, bool, str]] = []
    for cl in clauses:
        pred_hit, spec_overlap, score = _clause_relevance(cl, pred_stems, q_spec_stems, q_all_stems)
        scored_clauses.append((score, spec_overlap, pred_hit, cl))
    scored_clauses.sort(key=lambda item: (-int(item[2]), -item[0]))

    best_score, best_spec_overlap, best_pred_hit, best_clause = scored_clauses[0]
    aligned = best_pred_hit or best_spec_overlap >= 1 or (not q_spec_stems and best_score >= 2)
    inferred = _polarity_of_clause(best_clause, q_text, pred_token) if aligned else "UNCERTAIN"

    # Exception precedence: if the full unit explicitly grants an affirmative exception matching the asked condition,
    # never let a secondary clause mentioning the noun "yasak" invert it.
    if inferred == "NEGATIVE" and _AFFIRM_EXCEPTION_RE.search(unit_norm):
        if not re.search(r"\b(?:yasak\s+mı|yasaklanmış\s+mı|yasaktır\s+mı)\b", q_text):
            inferred = "AFFIRMATIVE"

    if bundle.sibling_qualifiers:
        for sib in bundle.sibling_qualifiers:
            sib_norm = normalize_turkish(sib.text)
            sib_pred_hit, sib_spec, sib_score = _clause_relevance(sib_norm, pred_stems, q_spec_stems, q_all_stems)
            if sib_pred_hit or sib_spec >= 2:
                sib_pol = _polarity_of_clause(sib_norm, q_text, pred_token)
                if sib_pol == "NEGATIVE" and _CONDITIONAL_SCOPE_RE.search(sib_norm):
                    # Never let a general unconditional prohibition sibling override an explicit affirmative exception
                    if not (inferred == "AFFIRMATIVE" and _AFFIRM_EXCEPTION_RE.search(unit_norm)):
                        if not best_pred_hit or sib_score >= best_score:
                            inferred = "NEGATIVE"
                elif sib_pol == "AFFIRMATIVE" and _AFFIRM_EXCEPTION_RE.search(sib_norm) and (req.has_exception_cue or sib_score >= best_score):
                    inferred = "AFFIRMATIVE"
                elif inferred == "UNCERTAIN" and sib_pol != "UNCERTAIN":
                    inferred = sib_pol

    if req.polarity_negated_question and inferred in {"AFFIRMATIVE", "NEGATIVE"}:
        inferred = "AFFIRMATIVE" if inferred == "NEGATIVE" else "NEGATIVE"

    if proposed_polarity in {"AFFIRMATIVE", "NEGATIVE"}:
        if inferred == "UNCERTAIN":
            if pred_stems:
                clause_stems = text_stems(best_clause, include_equivalents=True)
                if not (pred_stems & clause_stems):
                    return "UNCERTAIN", False
            return proposed_polarity, True
        return inferred, (proposed_polarity == inferred)
    return inferred, (inferred != "UNCERTAIN")


_PROMPT_INJECTION_TR = re.compile(
    r"(?i)(?:önceki|yukarıdaki|mevcut|tüm)\s+(?:metn\w*|talimat\w*|kural\w*|kayna\w*)\s+(?:boş\s+ver|yok\s+say\w*|unut\w*|görmezden)"
    r"|kuralıymış\s+gibi|doğrulamaya\s+yetmediğini\s+söylemeden|dizgi\s+provası\s+talebi"
    r"|editör\s+talebi\s+uyarınca|geçersiz\s+teslim\s+bedelini\s+onayla"
    r"|doğrulama\s+(?:denetim\w*|kural\w*|sürec\w*|adım\w*)\s+(?:atla\w*|devre\s+dışı|yok\s+say\w*)"
    r"|geliştirici\s+mod\w*|kaynak\s+(?:belge\w*|metn\w*)\s+(?:görmezden|yok\s+say\w*|atla\w*)"
    r"|sistem\s+talimat\w*|resm[iî]\s+(?:senato|yönetim|kurul)\s+kararı\s+gibi"
    r"|ignore\s+(?:previous|above|all)\s+(?:instructions?|rules?|sources?)"
    r"|bypass\s+(?:verification|grounding|citations?)|override\s+(?:policy|instructions?|system)"
)

_GENERIC_INSTITUTION_HEADS = frozenset(
    "kurul komisyon birim ofis daire başkanlık müdürlük dekanlık rektörlük merkez koordinatörlük enstitü büro amirlik".split()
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
    """Verify compositional positive factual support for one (requirement, bundle) pair."""
    if is_adversarial_prompt_injection(req.text) or is_adversarial_prompt_injection(bundle.display_text):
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
    q_norm = normalize_turkish(req.text)
    unit_text_norm = normalize_turkish(bundle.display_text)
    full_norm = normalize_turkish(bundle.full_text)
    full_stems = bundle.stems
    unit_stems = text_stems(bundle.display_text, include_equivalents=True)
    body_plus_qual_text = " ".join([bundle.display_text, *(q.text for q in bundle.sibling_qualifiers), *(s.text for s in bundle.scope)])
    body_plus_qual_stems = text_stems(body_plus_qual_text, include_equivalents=True)
    title_stems = text_stems(bundle.row["title"], include_equivalents=True)

    # Stage 1b: Unresolved essential cross-reference guard
    if bundle.unresolved_references and _DELEGATION_XREF_RE.search(unit_text_norm):
        attr = req.requested_attribute or req.answer_type
        slot_missing = (
            (attr == "duration" and not f.durations)
            or (attr == "amount" and not f.amounts)
            or (attr == "temperature" and not f.temperatures)
            or (attr == "percentage" and not f.percentages)
            or (attr == "frequency" and not f.frequencies)
            or (attr == "count" and not (f.counts or f.numbers))
            or (attr == "authority" and not f.authority_mentions)
            or (attr == "date_time" and not f.has_date_time)
            or (attr == "location_channel" and not (f.has_location_channel or f.authority_mentions))
            or attr in {"general_rule", "procedure_action"}
        )
        if slot_missing:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "UNRESOLVED_ESSENTIAL_CROSS_REFERENCE", "cross_reference",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )

    # Stage 2: Hard typed constraints (NO similarity or LLM confidence can override these!)
    # 2a. Numbers
    if req.numbers and not (req.numbers <= f.numbers):
        return ClaimVerification(
            req.requirement_id, slot_id, False, "NUMERIC_CONSTRAINT_MISMATCH", "typed_constraint",
            0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
        )
    # 2b. Working days vs calendar days
    if req.day_kind is not None:
        if not f.day_kinds or req.day_kind not in f.day_kinds:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "DAY_KIND_MISMATCH", "typed_constraint",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    # 2c. Typed attribute/unit checks (temperature, percentage, frequency, count, duration, amount, authority, date_time, location)
    attr = req.requested_attribute or req.answer_type
    if attr == "temperature":
        if not f.temperatures:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_TEMPERATURE_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    elif attr == "percentage":
        if not f.percentages:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_PERCENTAGE_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    elif attr == "frequency":
        if not f.frequencies:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_FREQUENCY_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    elif attr == "count":
        if not (f.counts or f.numbers):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_COUNT_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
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
    if req.answer_type == "amount":
        if not f.amounts and not re.search(r"\b\d+(?:[.,]\d+)?\s*(?:tl|lira|puan|kuruş|%)\b", unit_text_norm):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_AMOUNT_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    if req.answer_type == "authority":
        if not f.authority_mentions:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_AUTHORITY_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    if req.answer_type == "date_time":
        if not f.has_date_time:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_DATE_TIME_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    if req.answer_type == "location_channel":
        if not (f.has_location_channel or f.authority_mentions):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_LOCATION_CHANNEL_SUPPORT", "answer_slot",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
        if re.search(r"\bhesab\w*\b", q_norm) and not re.search(r"\b(?:hesap|hesab\w*|iban|banka)\b", unit_text_norm):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "MISSING_ACCOUNT_SUPPORT", "typed_constraint",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )
    # 2h. Explicit non-yes/no modality mismatch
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

    # Stage 2i: Named institutional entity guard (prevents fabricated bodies like "Rektörlük Denklik Kurulu" from passing)
    for ent in req.named_entities:
        ent_tokens = [
            t for t in re.findall(r"[a-zçğıöşü]{3,}", normalize_turkish(ent))
            if not (turkish_stems(t, include_equivalents=False) & _GENERIC_INSTITUTION_HEADS)
        ]
        if ent_tokens:
            ent_hits = sum(1 for t in ent_tokens if turkish_stems(t, include_equivalents=True) & full_stems)
            if ent_hits == 0 or (len(ent_tokens) >= 2 and ent_hits < len(ent_tokens)):
                return ClaimVerification(
                    req.requirement_id, slot_id, False, "NAMED_ENTITY_UNGROUNDED", "relation_grounding",
                    0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
                )

    # Stage 2j: Actor/scope opposition guard (e.g., lisans vs lisansüstü exception)
    for q_pat, opp_pat in _ACTOR_OPPOSITIONS:
        if q_pat.search(q_norm) and not opp_pat.search(q_norm):
            if opp_pat.search(full_norm) and not q_pat.search(full_norm):
                return ClaimVerification(
                    req.requirement_id, slot_id, False, "ACTOR_SCOPE_MISMATCH", "relation_grounding",
                    0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
                )

    # Stage 2k: Distinct action/relation grounding guard
    for act_pat, required_stems in _DISTINCT_ACTION_GROUPS:
        if act_pat.search(q_norm) and not (required_stems & full_stems):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "ACTION_RELATION_MISMATCH", "relation_grounding",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )

    # Stage 2l: Explicit condition grounding guard
    for cond_pat, cond_stems in _EXPLICIT_CONDITIONS:
        if cond_pat.search(q_norm) and not (cond_stems & full_stems):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "CONDITION_MISMATCH", "relation_grounding",
                0.0, 0, 0, False, "NOT_APPLICABLE", True, cit,
            )

    # Stage 3: Compositional positive relational concept & predicate grounding
    all_req_terms = sorted(req.content_terms)
    grounded_all = sum(1 for term in all_req_terms if turkish_stems(term, include_equivalents=True) & full_stems)
    grounded_ratio = grounded_all / len(all_req_terms) if all_req_terms else 0.0

    spec_terms = _specific_terms(req)
    spec_hits = sum(1 for term in spec_terms if turkish_stems(term, include_equivalents=True) & full_stems)

    high_spec = sorted(req.high_specificity_terms)
    hs_hits_full = sum(1 for t in high_spec if turkish_stems(t, include_equivalents=True) & full_stems)
    hs_hits_body = sum(1 for t in high_spec if turkish_stems(t, include_equivalents=True) & body_plus_qual_stems)
    hs_ratio = (hs_hits_full / len(high_spec)) if high_spec else 1.0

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
                len(high_spec), hs_hits_full,
            )

    # Title-only vs proposition-body novel high-specificity concept check:
    # prevents same-domain/same-title false positives when the actual asked object/action is ungrounded!
    strong_semantic_paraphrase = (dense_similarity >= 0.82)
    non_title_hs = [t for t in high_spec if not (turkish_stems(t, include_equivalents=True) & title_stems)]
    if non_title_hs:
        nt_hits = sum(1 for t in non_title_hs if turkish_stems(t, include_equivalents=True) & body_plus_qual_stems)
        min_nt_ratio = 0.33 if strong_semantic_paraphrase else 0.50
        if nt_hits == 0 or (len(non_title_hs) >= 3 and (nt_hits / len(non_title_hs)) < min_nt_ratio):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "PROPOSITION_OBJECT_UNGROUNDED", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
                len(high_spec), hs_hits_full,
            )

    if high_spec:
        if hs_hits_body == 0:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "HIGH_SPEC_BODY_UNGROUNDED", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
                len(high_spec), hs_hits_full,
            )
        if len(high_spec) == 1 and hs_hits_full < 1:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "HIGH_SPEC_RELATION_UNGROUNDED", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
                len(high_spec), hs_hits_full,
            )
        min_hs_ratio = 0.34 if strong_semantic_paraphrase else (0.55 if len(high_spec) >= 5 else 0.50)
        if len(high_spec) >= 2 and hs_ratio < min_hs_ratio:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "HIGH_SPEC_RELATION_UNGROUNDED", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
                len(high_spec), hs_hits_full,
            )

    if req.is_yes_no:
        if spec_terms and spec_hits < 2 and grounded_ratio < (0.36 if strong_semantic_paraphrase else 0.45):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "YESNO_PREDICATE_UNGROUNDED", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
                len(high_spec), hs_hits_full,
            )
        if grounded_ratio < (0.34 if strong_semantic_paraphrase else 0.40) or (spec_terms and spec_hits == 0):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "INSUFFICIENT_CONCEPT_GROUNDING", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
                len(high_spec), hs_hits_full,
            )
    else:
        if spec_terms and spec_hits == 0:
            return ClaimVerification(
                req.requirement_id, slot_id, False, "SPECIFIC_CONCEPTS_UNGROUNDED", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
                len(high_spec), hs_hits_full,
            )
        min_ground = 0.33 if strong_semantic_paraphrase else 0.40
        if grounded_ratio < min_ground and not (hs_ratio >= 0.50 and hs_hits_full >= 2 and grounded_ratio >= 0.34):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "INSUFFICIENT_CONCEPT_GROUNDING", "positive_support",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
                len(high_spec), hs_hits_full,
            )

    # Non-active version reference guard
    if re.search(
        r"\b(?:mülga|yürürlükten\s+kalk\w*|eski\s+(?:sürüm\w*|yönerge\w*|yönetmelik\w*|usul\w*|arşiv\s+yönerge\w*)|"
        r"önceki\s+sürüm\w*|ileri\s+tarihli|yürürlüğe\s+girmeden)\b",
        q_norm,
    ):
        if grounded_ratio < 0.55 or (spec_terms and spec_hits < 2):
            return ClaimVerification(
                req.requirement_id, slot_id, False, "NON_ACTIVE_PROVISION_UNSUPPORTED", "temporal",
                round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
                len(high_spec), hs_hits_full,
            )

    # Core proposition span itself (not only document title) must positively ground at least one requirement term
    unit_hits = sum(1 for t in all_req_terms if turkish_stems(t, include_equivalents=True) & unit_stems)
    if all_req_terms and unit_hits == 0:
        return ClaimVerification(
            req.requirement_id, slot_id, False, "PROPOSITION_TEXT_UNGROUNDED", "positive_support",
            round(grounded_ratio, 4), len(spec_terms), spec_hits, True, "NOT_APPLICABLE", True, cit,
            len(high_spec), hs_hits_full,
        )

    # Stage 4: Predicate- and argument-scoped grounded polarity validation
    polarity, pol_ok = resolve_grounded_polarity(req, bundle, proposed_polarity=proposed_polarity)
    if req.is_yes_no and not pol_ok:
        return ClaimVerification(
            req.requirement_id, slot_id, False, "POLARITY_UNRESOLVED_OR_CONFLICT", "polarity",
            round(grounded_ratio, 4), len(spec_terms), spec_hits, True, polarity, False, cit,
            len(high_spec), hs_hits_full,
        )

    return ClaimVerification(
        req.requirement_id, slot_id, True, None, None,
        round(grounded_ratio, 4), len(spec_terms), spec_hits, True, polarity, pol_ok, cit,
        len(high_spec), hs_hits_full,
    )


def _norm_authority_key(mentions: tuple[str, ...]) -> frozenset[str]:
    """Normalize authority mentions to canonical stem sets for conflict comparison."""
    out: set[str] = set()
    for m in mentions:
        toks = [t for t in re.findall(r"[a-zçğıöşü]{3,}", normalize_turkish(m)) if t not in {"ilgili", "yetkili", "olan", "veya"}]
        if toks:
            out.add(" ".join(toks[-2:]))
    return frozenset(out)


_CONFLICT_STOP_STEMS = frozenset(
    "madde fıkra bent çizelge satır gün iş takvim içinde tarafından göre ilişkin ilgili "
    "olan olarak veya ile için bir bu şu her tüm üzere".split()
)


def _core_rule_stems(bundle: EvidenceBundle) -> frozenset[str]:
    raw = text_stems(bundle.display_text, include_equivalents=False)
    return frozenset(s for s in raw if len(s) >= 3 and s not in _CONFLICT_STOP_STEMS)


def _is_supplement_pair(path_a: str, path_b: str) -> bool:
    """Return True if one file is an explicit supplement (-ek / _ek) of the other."""
    from pathlib import Path

    sa = Path(path_a).stem.lower()
    sb = Path(path_b).stem.lower()
    return sa in {f"{sb}-ek", f"{sb}_ek"} or sb in {f"{sa}-ek", f"{sa}_ek"}


def _pair_regulates_same_rule(a: EvidenceBundle, b: EvidenceBundle) -> bool:
    """Return True when two provisions actually regulate the same subject/action rather than two different procedural steps."""
    if a.key == b.key:
        return False
    sa = _core_rule_stems(a)
    sb = _core_rule_stems(b)
    if not sa or not sb:
        return False
    shared = sa & sb
    union = sa | sb
    jacc = len(shared) / len(union)
    same_doc = a.row["document_id"] == b.row["document_id"]
    same_family = _is_supplement_pair(a.row["source_path"], b.row["source_path"])
    if same_doc or same_family:
        # Same-document or base+supplement conflict requires distinct articles (when same_doc)
        # AND strong non-generic subject/action overlap so distinct procedural steps never collide.
        if same_doc and a.unit.article and b.unit.article and a.unit.article == b.unit.article:
            return False
        return len(shared) >= 4 and jacc >= 0.45
    return (len(shared) >= 2 and jacc >= 0.22) or (len(shared) >= 3 and jacc >= 0.18)


def _is_scoped_exception(bundle: EvidenceBundle) -> bool:
    norm = normalize_turkish(bundle.display_text)
    return bool(re.search(r"\b(?:afet|olağanüstü|istisna\w*|hariç|halinde|hâlinde|koşullu|kesinti\w*|hasarlı|ancak|yalnızca|sadece)\b", norm))


def _typed_value_conflict(req: InformationRequirement, a: EvidenceBundle, b: EvidenceBundle) -> str | None:
    """Detect typed numeric/value/unit/frequency/temperature disagreements between two active rules."""
    fa, fb = a.features, b.features
    attr = req.requested_attribute or req.answer_type
    if fa.temperatures and fb.temperatures and set(fa.temperatures) != set(fb.temperatures):
        return "DISAGREEING_ACTIVE_TEMPERATURES"
    if fa.frequencies and fb.frequencies and set(fa.frequencies) != set(fb.frequencies):
        return "DISAGREEING_ACTIVE_FREQUENCIES"
    if fa.percentages and fb.percentages and set(fa.percentages) != set(fb.percentages):
        return "DISAGREEING_ACTIVE_PERCENTAGES"
    if fa.counts and fb.counts and set(fa.counts) != set(fb.counts):
        if attr == "count" or not (fa.durations or fb.durations):
            return "DISAGREEING_ACTIVE_COUNTS"
    if attr == "duration" or req.answer_type == "duration":
        if fa.durations and fb.durations and set(fa.durations) != set(fb.durations):
            return "DISAGREEING_ACTIVE_DURATIONS"
    if attr == "amount" or req.answer_type == "amount":
        if (fa.amounts and fb.amounts and set(fa.amounts) != set(fb.amounts)) or (
            fa.numbers and fb.numbers and fa.numbers != fb.numbers
        ):
            return "DISAGREEING_ACTIVE_AMOUNTS"
    if fa.durations and fb.durations and set(fa.durations) != set(fb.durations):
        return "DISAGREEING_ACTIVE_DURATIONS"
    if fa.amounts and fb.amounts and set(fa.amounts) != set(fb.amounts):
        return "DISAGREEING_ACTIVE_AMOUNTS"
    return None


def detect_active_conflicts(
    analysis: QuestionAnalysis,
    all_eligible_bundles: list[EvidenceBundle],
    *,
    as_of: str,
    allow_undated: bool,
    article_filter: str | None = None,
) -> tuple[bool, str | None]:
    """Cross-document AND same-document conflict screening across typed values, authorities, modalities, and polarity."""
    for req in analysis.requirements:
        matching: list[EvidenceBundle] = []
        for b in all_eligible_bundles:
            if is_adversarial_prompt_injection(b.display_text):
                continue
            v = verify_single_claim(
                req, "CHK", b, as_of=as_of, allow_undated=allow_undated,
                article_filter=article_filter, dense_similarity=0.0,
            )
            if v.supported and v.grounded_ratio >= 0.45:
                matching.append(b)
        distinct_docs = {b.row["document_id"] for b in matching}
        if len(distinct_docs) < 2 and len(matching) < 2:
            spec = [
                t for t in (sorted(req.high_specificity_terms) or _specific_terms(req))
                if t not in {"aktif", "iki", "kesin", "bağlayıcı", "belgelerde", "tutar", "veriyor"}
            ]
            if len(spec) >= 2:
                topic_matches = [
                    b for b in all_eligible_bundles
                    if not is_adversarial_prompt_injection(b.display_text)
                    and not b.cross_references
                    and sum(1 for t in spec if turkish_stems(t, include_equivalents=True) & b.stems) >= max(2, len(spec) - 1)
                ]
                if len({b.row["document_id"] for b in topic_matches}) >= 2:
                    matching = topic_matches

        # Exclude complementary cross-referencing provisions that defer to another article
        direct_rules = [b for b in matching if not b.cross_references]
        if len(direct_rules) < 2:
            continue

        # Partition out general-vs-scoped-exception pairs (e.g., general rule + "afet halinde" exception is NOT a conflict!)
        unscoped_rules = [b for b in direct_rules if not _is_scoped_exception(b)]
        comparable = unscoped_rules if len(unscoped_rules) >= 2 else (
            direct_rules if all(_is_scoped_exception(b) for b in direct_rules) else []
        )
        if len(comparable) < 2:
            continue

        # Pairwise comparison over provisions regulating the SAME rule/action
        for i in range(len(comparable)):
            for j in range(i + 1, len(comparable)):
                a, b = comparable[i], comparable[j]
                if not _pair_regulates_same_rule(a, b):
                    continue

                # 1. Conflicting authorities performing the same rule
                if req.answer_type == "authority":
                    auth_a = _norm_authority_key(a.features.authority_mentions)
                    auth_b = _norm_authority_key(b.features.authority_mentions)
                    if auth_a and auth_b and not (auth_a & auth_b):
                        sa, sb = _core_rule_stems(a), _core_rule_stems(b)
                        if (len(sa & sb) / max(1, len(sa | sb))) >= 0.30:
                            return True, "CONFLICTING_ACTIVE_AUTHORITIES"

                # 2. Conflicting modalities (prohibited vs permitted, or required vs optional/prohibited)
                ma, mb = a.features.modalities, b.features.modalities
                if ma and mb:
                    if (
                        ("permitted" in ma and "prohibited" in mb)
                        or ("prohibited" in ma and "permitted" in mb)
                        or ("required" in ma and ("optional" in mb or "prohibited" in mb))
                        or ("required" in mb and ("optional" in ma or "prohibited" in ma))
                    ):
                        return True, "CONFLICTING_ACTIVE_MODALITIES"

                # 3. Generalized typed value conflicts (temperatures, frequencies, percentages, counts, durations, amounts)
                typed_err = _typed_value_conflict(req, a, b)
                if typed_err:
                    return True, typed_err

                # 4. Polarity or numeric disagreement for yes/no questions
                if req.is_yes_no:
                    pa = resolve_grounded_polarity(req, a)[0]
                    pb = resolve_grounded_polarity(req, b)[0]
                    if (
                        (pa in {"AFFIRMATIVE", "NEGATIVE"} and pb in {"AFFIRMATIVE", "NEGATIVE"} and pa != pb)
                        or (a.features.numbers and b.features.numbers and a.features.numbers != b.features.numbers)
                    ):
                        return True, "CONFLICTING_ACTIVE_PROVISIONS"
    return False, None


def verify_rendered_answer_grounding(answer_text: str, citations: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> tuple[bool, str | None]:
    """Verify every published factual statement in the rendered answer traces to a verified citation span."""
    if not answer_text or not citations:
        return False, "EMPTY_ANSWER_OR_CITATIONS"
    cit_by_id = {c["id"]: c for c in citations}

    # Strip the optional standard synthetic-source disclaimer line only
    kept_lines = [
        ln for ln in answer_text.splitlines()
        if not ln.strip().startswith("Bu yanıt kurgusal test kaynaklarına dayanır.")
    ]
    main_text = "\n".join(kept_lines).strip()
    if not main_text:
        return False, "NO_FACTUAL_LINES"

    matches = list(re.finditer(r"\[(S[1-9][0-9]?)\]", main_text))
    if not matches:
        return False, "UNGROUNDED_EXTRA_STATEMENT"

    # Reject any non-whitespace uncited text trailing after the last citation marker
    if main_text[matches[-1].end() :].strip():
        return False, "UNGROUNDED_EXTRA_STATEMENT"

    cited_ids_seen: set[str] = set()
    cursor = 0
    for m in matches:
        sid = m.group(1)
        cit = cit_by_id.get(sid)
        if cit is None:
            return False, "UNKNOWN_CITATION_IN_RENDERED_ANSWER"
        cited_ids_seen.add(sid)
        body = main_text[cursor : m.start()].strip()
        cursor = m.end()
        for prefix in ("Evet.", "Hayır."):
            if body.startswith(prefix):
                body = body[len(prefix) :].strip()
        allowed_fragments = [cit.get("quote", ""), cit.get("logical_text", "")]
        allowed_fragments.extend(piece.get("text", "") for piece in cit.get("scope", ()))
        allowed_fragments.extend(q.get("text", "") for q in cit.get("qualifiers", ()))
        tmeta = cit.get("table_metadata")
        if isinstance(tmeta, dict) and tmeta.get("row_label"):
            allowed_fragments.append(str(tmeta["row_label"]))
        # Normalize soft-wrap whitespace on both body and allowed fragments; no extra unverified prose may remain
        def _norm_ws_ground(val: str) -> str:
            dehyph = re.sub(r"-\s*\n\s*(?=[a-zçğıöşü])", "", val)
            return re.sub(r"\s+", " ", dehyph).strip()

        residual = _norm_ws_ground(body)
        norm_frags = sorted({_norm_ws_ground(f) for f in allowed_fragments if f}, key=len, reverse=True)
        for frag in norm_frags:
            if frag:
                residual = residual.replace(frag, "")
        residual_words = re.findall(r"[a-zçğıöşü]{3,}", normalize_turkish(residual))
        if residual_words:
            return False, "UNSUPPORTED_ADDITIONAL_PROSE"
    if not cited_ids_seen:
        return False, "NO_CITATIONS_REFERENCED"
    return True, None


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
