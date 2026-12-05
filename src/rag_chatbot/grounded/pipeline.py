"""Dual-path generation and a fail-closed independent source-support gate."""

import re
from dataclasses import replace
from datetime import date
from time import perf_counter
from typing import Protocol

from ..evidence_assessment import _lower, _match, _units
from ..index_lifecycle import _matches
from ..query_processing import analyze
from ..retrieval_engine import candidates
from ..semantic_evidence import _applicable, _candidate, _header_spans, requirements
from .claims import Claim, Source, citation, parse, safe_text
from .inventory import REVISION

MESSAGES = {
    "DISABLED": "Yerel yanıt üretimi kapalı.",
    "INSUFFICIENT_EVIDENCE": "Mevcut kaynaklar sorunun tamamını güvenilir biçimde yanıtlamak için yeterli bilgi içermiyor.",
    "CONFLICTING_EVIDENCE": "İlgili kaynaklarda çelişkili hükümler bulunduğundan kesin bir yanıt verilemiyor.",
    "INELIGIBLE_SOURCE": "Soru için kullanılabilecek uygun bir kaynak bulunamadı.",
    "UNCERTAIN_EFFECTIVE_STATUS": "İlgili kaynağın yürürlük durumu doğrulanamadı.",
    "AMBIGUOUS_QUESTION": "Sorudaki hüküm veya istenen bilgi güvenilir biçimde ayrıştırılamadı.",
    "MODEL_UNAVAILABLE": "Yerel model veya çalıştırma ortamı kullanılamıyor.",
    "INVALID_MODEL_OUTPUT": "Yerel modelin yanıtı doğrulama kurallarını karşılamadı.",
    "CONTEXT_BUDGET": "Gerekli kaynakların tamamı bağlam sınırı içinde işlenemedi.",
    "TIMEOUT": "Yanıt işlemi süre sınırını aştı.",
    "INTERNAL_ERROR": "Yanıt işlenirken bir çalışma zamanı hatası oluştu.",
}
_MODES = {"DISABLED", "TEST_DOUBLE", "LOCAL_PRETRAINED"}
_CURRENT = re.compile(r"\b(?:güncel\w*|yürürlük\w*|halen|bugün\w*|mülga|eski sürüm\w*|önceki sürüm\w*)\b")
# Closed equivalences only. Role and legal qualifiers are never rewritten.
_STATUS_CUE = re.compile(r"\b(?:güncel|yürürlükteki|yürürlükte olan|halen|bugün)\b")
_EQUIVALENCES = {
    "kaçırılan sınavın yerine yapılan oturum": "telafi sınavı",
    "kaçırılan sınavı telafi eden oturum": "telafi sınavı",
    "müracaat": "başvuru",
    "öidb": "öğrenci işleri daire başkanlığı",
}
_ASK_CONDITION = re.compile(r"\bhangi (?:koşul\w*|şart\w*)\b")
_CONDITION_ANSWER = re.compile(r"\b(?:yalnızca|sadece|halinde|hâlinde|[a-zçğıöşü]+dığında)\b")
_MODALITIES = {
    "required": re.compile(r"\b(?:zorunlu\w*|mecburi\w*|gerekir|gereklidir)\b"),
    "optional": re.compile(r"\b(?:isteğe bağlı\w*|ihtiyari\w*)\b"),
    "prohibited": re.compile(r"\b(?:yasak\w*|izin verilmez|yapılamaz|kullanılamaz)\b"),
    "permitted": re.compile(r"\b(?:serbest\w*|izin verilir|yapılabilir|kullanılabilir)\b"),
}
_QUALIFIER = re.compile(r"\b(?:hariç|istisna\w*|dışında|ancak|yalnızca|sadece|koşul\w*|şart\w*|halinde|hâlinde)\b")
_MAX_ROWS = 256


class Provider(Protocol):
    def score(self, question, count, units) -> tuple[str | None, dict]: ...


def result(status, mode, *, reason=None, diagnostics=None):
    return {"status": status, "mode": mode,
            "model_revision": REVISION if mode == "LOCAL_PRETRAINED" else None,
            "answer": MESSAGES[status], "citations": [], "reason": reason,
            "synthetic": True, "diagnostics": diagnostics or {}}


def _equivalent(item):
    changed = item.question
    for original, replacement in _EQUIVALENCES.items():
        changed = re.sub(r"(?<!\w)" + original + r"(?!\w)", replacement, changed)
    if changed != item.question:
        alternate = requirements(analyze(changed))
        if len(alternate) == 1:
            return alternate[0]
    return item


def _matches_part(item, source, article):
    # The model selects immutable propositions. Match the ORIGINAL question's
    # mandatory constraints using the existing structural/typed verifier.
    for requirement in (item, _equivalent(item)):
        row, unit = source.row, source.unit
        requested = {name for name, pattern in _MODALITIES.items() if pattern.search(requirement.question)}
        established = {name for name, pattern in _MODALITIES.items() if pattern.search(_lower(unit.span.text))}
        if requested and requested != established:
            continue
        support = _candidate(requirement, row, unit, article)
        if support and support[2]:
            return support[3]
        # A single literal calendar phrase can include both month and weekday.
        if requirement.request.value == "calendar" and _applicable(requirement, row, unit, article):
            direct = _match(requirement.request, row, unit, "span-v3")
            if direct:
                return direct[2]
        # A question asking for a condition may name the slot itself. Remove
        # only that slot and require an explicit qualifier in the proposition.
        if (_ASK_CONDITION.search(requirement.question) and _CONDITION_ANSWER.search(_lower(unit.span.text))
                and _applicable(requirement, row, unit, article)):
            request = replace(requirement.request, terms=frozenset(term for term in requirement.request.terms
                                                                  if not term.startswith(("koşul", "şart"))))
            if _match(request, row, unit, "span-v3"):
                return (_lower(unit.span.text),)
    return None


def _unit_sources(rows, verified, *, allow_unresolved):
    for row in rows:
        if not safe_text(row["text"]):
            continue
        units = tuple(_units(row))
        for unit in units:
            scope = (*unit.scope, *_header_spans(row, unit))
            origin, end = row["source_span"]
            # Reject potentially clipped neighbouring exception or scope text.
            if any(loc["article"] == unit.article and (loc["span"][0] < origin or loc["span"][1] > end)
                   for loc in row["locations"] if loc["span"][0] < unit.span.end and unit.span.start < loc["span"][1]):
                continue
            if any(_QUALIFIER.search(_lower(other.span.text)) and other.span != unit.span
                   and (other.article, other.paragraph) == (unit.article, unit.paragraph)
                   for other in units if other.span not in scope):
                continue
            interval = [unit.span.start, unit.span.end]
            known = any(span["source_span"][0] <= interval[0] < interval[1] <= span["source_span"][1]
                        for span in verified.get(row["chunk_id"], ()))
            if known or allow_unresolved:
                yield Source("", row, unit, scope, known)


def _compatible_with_question(source, wanted, article, *, direct_only):
    for item in wanted:
        if _matches_part(item, source, article) is not None:
            return True
        if not direct_only and _candidate(item, source.row, source.unit, article):
            return True
    return False


def _conflict(wanted, units, article):
    for item in wanted:
        matches = [(source, _matches_part(item, source, article)) for source in units]
        typed = {tuple(sorted(values)) for _, values in matches if values}
        if len(typed) > 1:
            return True
        # Untyped differences across separately versioned eligible records
        # require review. This intentionally abstains on some equivalent rules.
        if not typed:
            untyped = [(source.row["document_id"], _lower(source.unit.span.text))
                       for source, values in matches if values == ()]
            if len({doc for doc, _ in untyped}) > 1 and len({text for _, text in untyped}) > 1:
                return True
    return False


def _render(checked):
    lines = []
    citations = []
    for reference in checked:
        scope = " ".join(piece["text"] for piece in reference["scope"])
        proposition = reference["quote"]
        lines.append(f"{scope + ' — ' if scope else ''}{proposition} [{reference['id']}]")
        citations.append(reference)
    caveat = "Bu yanıt kurgusal test kaynaklarına dayanır."
    if any(reference["effective_status"] == "UNKNOWN" for reference in citations):
        caveat += " Kaynağın yürürlük durumu doğrulanmamıştır."
    return "\n".join([*lines, "", caveat])


class GroundedQA:
    def __init__(self, engine, profile, settings, mode, provider=None, *, path="recovery",
                 allow_undated=False, as_of=None):
        if mode not in _MODES or path not in {"conservative", "recovery"}:
            raise ValueError("Invalid generation mode or path")
        self.engine, self.profile, self.settings, self.mode = engine, profile, settings, mode
        self.provider, self.path = provider, path
        self.allow_undated = allow_undated
        effective = date.fromisoformat(as_of) if as_of else date.today()
        self.as_of = effective.isoformat()

    def answer(self, question, *, filters=None, trace_context=False):
        started = perf_counter()
        metrics = {"path": self.path, "output_valid": None}
        citations = []

        def finish(status, reason=None):
            metrics["total_ms"] = (perf_counter() - started) * 1000
            if status != "ANSWERED":
                return result(status, self.mode, reason=reason, diagnostics=metrics)
            return {"status": status, "mode": self.mode, "reason": None, "answer": _render(citations),
                    "model_revision": REVISION if self.mode == "LOCAL_PRETRAINED" else None,
                    "citations": citations, "synthetic": True, "diagnostics": metrics}

        if self.mode == "DISABLED":
            return finish("DISABLED")
        if self.mode == "LOCAL_PRETRAINED" and self.provider is None:
            return finish("MODEL_UNAVAILABLE")
        if (not isinstance(question, str) or not question.strip()
                or len(question) > self.settings.question_chars or not safe_text(question)):
            return finish("AMBIGUOUS_QUESTION", "UNSAFE_OR_UNBOUNDED_QUESTION")
        query = analyze(question)
        if query.institution:
            return finish("INELIGIBLE_SOURCE", "INSTITUTION_NOT_SUPPORTED")
        wanted = requirements(query)
        if not wanted or len(wanted) > self.settings.max_claims or question.count("?") > len(wanted):
            return finish("AMBIGUOUS_QUESTION", "AMBIGUOUS_REQUIREMENTS")
        metrics["requirements"] = len(wanted)
        request_filters = dict(filters or {})
        effective = request_filters.pop("effective_on", self.as_of)
        if date.fromisoformat(effective).isoformat() != effective:
            raise ValueError("Expected an ISO effective date")
        allow_undated = (self.allow_undated and not _CURRENT.search(query.normalized)
                         and (not filters or "effective_on" not in filters))
        search_filters = request_filters if allow_undated else request_filters | {"effective_on": effective}
        retrieved = self.engine.retrieve(question, self.profile, filters=search_filters)
        metrics["retrieval_ms"] = retrieved["latency_ms"]["total_ms"]
        metrics["retrieval_support_spans"] = [
            [row["source_path"], *span["source_span"]]
            for row in retrieved["evidence"] for span in row.get("support_spans", ())
        ]
        metrics["ranked_sources"] = [row["source_path"] for row in retrieved["pool"]]
        if retrieved["filter_conflict"]:
            return finish("INELIGIBLE_SOURCE", "CONFLICTING_FILTERS")
        rows = self.engine.index.rows
        if len(rows) > _MAX_ROWS:
            return finish("CONTEXT_BUDGET", "CONFLICT_SCAN_BUDGET_EXCEEDED")
        resolved = {key: value for key, value in retrieved["filters"].items() if key != "effective_on"}
        active_ids = candidates(rows, resolved | {"effective_on": effective})
        undated = {row["chunk_id"] for row in rows if row["document_status"] == "UNKNOWN"
                   and not row["effective_from"] and not row["effective_to"] and _matches(row, resolved)}
        permitted = active_ids | (undated if allow_undated else set())
        article = _lower(resolved["article"]) if "article" in resolved else None
        verified = {row["chunk_id"]: row.get("support_spans", ()) for row in retrieved["evidence"]}
        stage = perf_counter()
        all_units = tuple(_unit_sources((row for row in rows if row["chunk_id"] in permitted),
                                       verified, allow_unresolved=True))
        if (_conflict(wanted, all_units, article)
                or (not allow_undated and retrieved.get("evidence_decision", {}).get("conflict"))):
            return finish("CONFLICTING_EVIDENCE", "INDEPENDENT_SOURCE_DISAGREEMENT")
        if stage + self.settings.validation_ms / 1000 < perf_counter():
            return finish("TIMEOUT", "SOURCE_SCAN_DEADLINE")
        if not permitted:
            return finish("UNCERTAIN_EFFECTIVE_STATUS" if undated else "INELIGIBLE_SOURCE")
        ranked = {row["chunk_id"]: rank for rank, row in enumerate(retrieved["pool"])}
        eligible_ranked = (unit for unit in all_units if unit.row["chunk_id"] in ranked)
        support_available = all(any(_matches_part(item, unit, article) is not None for unit in all_units)
                                for item in wanted)
        effective_query = requirements(analyze(_STATUS_CUE.sub(" ", query.normalized)))
        uncertain = not allow_undated and not support_available and undated and any(
            _compatible_with_question(unit, effective_query, article, direct_only=True)
            for unit in _unit_sources((row for row in rows if row["chunk_id"] in undated),
                                      {}, allow_unresolved=True)
        )
        if uncertain:
            return finish("UNCERTAIN_EFFECTIVE_STATUS")
        use_verified = (retrieved["status"] == "EVIDENCE_SELECTED" and
                        all(any(unit.verified and _matches_part(item, unit, article) is not None
                                for unit in all_units) for item in wanted))
        conservative = self.path == "conservative" or use_verified
        if conservative and not use_verified:
            return finish("INSUFFICIENT_EVIDENCE", "PRE_GENERATION_GATE")
        pool = sorted((unit for unit in eligible_ranked
                       if (unit.verified or not conservative)
                       and _compatible_with_question(unit, wanted, article, direct_only=conservative)),
                      key=lambda source: ranked[source.row["chunk_id"]])
        slots = {}
        keys = set()
        for source in pool:
            key = (source.row["document_version_id"], source.unit.span.start, source.unit.span.end)
            if key in keys:
                continue
            keys.add(key)
            identifier = f"E{len(slots) + 1}"
            slots[identifier] = replace(source, id=identifier)
        if len(slots) > self.settings.max_units or len({s.row["document_id"] for s in slots.values()}) > self.settings.max_documents:
            return finish("CONTEXT_BUDGET", "SOURCE_UNIT_LIMIT")
        if not slots:
            return finish("INSUFFICIENT_EVIDENCE", "NO_RELEVANT_ELIGIBLE_UNITS")
        metrics["verified_context_units"] = sum(source.verified for source in slots.values())
        metrics["context_units"] = len(slots)
        metrics["effective_path"] = "conservative" if conservative else "recovery"

        if self.mode == "TEST_DOUBLE":
            selected = []
            for part, item in enumerate(wanted, 1):
                match = next((source.id for source in slots.values()
                              if _matches_part(item, source, article) is not None and source.id not in selected), None)
                if match is None:
                    return finish("INSUFFICIENT_EVIDENCE", "TEST_DOUBLE_UNRESOLVED")
                selected.append(match)
            claims = tuple(Claim(part, key) for part, key in enumerate(selected, 1))
        else:
            metrics["inference_requested"] = True
            if trace_context:
                metrics["generation_context"] = [
                    {"id": source.id, "document_version_id": source.row["document_version_id"],
                     "source_span": [source.unit.span.start, source.unit.span.end],
                     "scope_spans": [[piece.start, piece.end] for piece in source.scope]}
                    for source in slots.values()
                ]
            try:
                text, model_metrics = self.provider.score(question, len(wanted), [source.prompt() for source in slots.values()])
            except TimeoutError:
                return finish("TIMEOUT", "LOCAL_GENERATION_DEADLINE")
            except (OSError, RuntimeError):
                return finish("INTERNAL_ERROR", "LOCAL_GENERATION_WORKER_FAILED")
            metrics.update(model_metrics)
            if text is None:
                return finish("CONTEXT_BUDGET", "TOKEN_BUDGET")
            try:
                claims = parse(text, self.settings.max_claims)
            except ValueError:
                metrics["output_valid"] = False
                return finish("INVALID_MODEL_OUTPUT", "CANDIDATE_SCHEMA")
            metrics["output_valid"] = True
        metrics["candidate_claims"] = len(claims)
        if not claims:
            return finish("INSUFFICIENT_EVIDENCE", "MODEL_ABSTAINED")
        if [claim.part for claim in claims] != list(range(1, len(wanted) + 1)):
            return finish("INSUFFICIENT_EVIDENCE", "INCOMPLETE_QUESTION_PARTS")
        stage = perf_counter()
        try:
            for claim, item in zip(claims, wanted, strict=True):
                citations.append(citation(claim, slots, effective, allow_undated=allow_undated,
                                          article=item.request.article or article, clause=item.request.clause))
        except ValueError:
            return finish("INVALID_MODEL_OUTPUT", "CITATION_INTEGRITY")
        metrics["citation_ms"] = (perf_counter() - stage) * 1000
        verification_start = perf_counter()
        supported = all(_matches_part(item, slots[claim.citation], article) is not None
                        for claim, item in zip(claims, wanted, strict=True))
        metrics["claim_verification_ms"] = (perf_counter() - verification_start) * 1000
        if stage + self.settings.validation_ms / 1000 < perf_counter():
            return finish("TIMEOUT", "VALIDATION_DEADLINE")
        return finish("ANSWERED") if supported else finish("INSUFFICIENT_EVIDENCE", "CLAIM_SUPPORT_INCOMPLETE")
