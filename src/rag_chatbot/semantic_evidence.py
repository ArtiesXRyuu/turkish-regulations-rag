"""Bounded proposition construction and source-bound evidence decisions."""

import re
from dataclasses import asdict, dataclass, replace

from .evidence_assessment import (
    Request, _EXCEPTION, _NEGATIVE, _NUMBER, _QUESTION_CUE, _YES_NO,
    _lower, _match, _merged_spans, _missing, _request, _slice, _units, _value, _vocabulary,
)
from .source_support import SourceSupport
from .synthetic import digest_json

SEMANTIC = "semantic-evidence-v1"
_SPLIT = re.compile(r";\s*|\s+(?:ve|ayrıca)\s+")
_CONDITION = re.compile(r"\b(?:yalnızca|sadece|zorunlu|önce|sonra|hâlinde|halinde|koşul\w*|şart\w*|en (?:az|çok)|itibaren)\b")
_GENERIC_SLOT = re.compile(r"\bhangi ([a-zçğıöşü]{3,})\b")
_ALTERNATIVE = re.compile(r"\b(?:yoksa|veyahut)\b")
_EXPLICIT_ROLE = re.compile(r"\b(?:aday|stajyer|öğrenci|danışman|başkan|koordinatör|dekan|rektör|personel|mezun|görevli|katılımcı)\w*\b")
_SLOT = {
    "duration": re.compile(r"\bkaç\s+(?:(?:iş|mesai|takvim|çalışma)\s+)?(?:gün|hafta|ay|yıl|saat)\w*"),
    "date": re.compile(r"\bhangi\s+(?:yıl|tarih)\w*|\btarihi?\s+nedir\b"),
    "time": re.compile(r"\bsaat\s+kaçta\b|\bhangi\s+saat\w*"),
    "weekday": re.compile(r"\b(?:haftanın\s+)?hangi\s+gün\w*"),
    "calendar": re.compile(r"\bne\s+zaman\w*"),
    "location": re.compile(r"\bnere(?:de|ye|den|sidir)\b"),
    "color": re.compile(r"\bhangi\s+renk\w*"),
}
_QUALIFIED_DAYS = re.compile(r"\b(iş|mesai|çalışma|takvim)\s+gün\w*")
_CONDITION_PHRASE = re.compile(r"\b[a-zçğıöşü]{2,}(?:sa|se|ken)\b")


@dataclass(frozen=True, slots=True)
class SemanticPolicy:
    require_nli: bool = False
    max_pairs: int = 16
    entailment: float = .80
    contradiction: float = .60
    margin: float = .35

    def __post_init__(self):
        if (type(self.require_nli) is not bool or type(self.max_pairs) is not int or not 1 <= self.max_pairs <= 40
                or any(type(value) not in (int, float) or not 0 < value <= 1
                       for value in (self.entailment, self.contradiction, self.margin))):
            raise ValueError("Invalid semantic evidence policy")


@dataclass(frozen=True, slots=True)
class Requirement:
    question: str
    request: Request


@dataclass(frozen=True, slots=True)
class Decision:
    status: str
    reason: str | None
    spans: dict
    units: tuple = ()
    requirements: int = 0
    verified_pairs: int = 0

    def contract(self, query, retrieved_ids, policy):
        return {
            "query_id": digest_json(query.normalized), "status": self.status, "reason": self.reason,
            "retrieved_candidate_ids": list(retrieved_ids), "validated_units": list(self.units),
            "requirements": self.requirements, "verified_pairs": self.verified_pairs, "policy": asdict(policy),
            "conflict": self.status == "CONFLICTING_EVIDENCE",
            "missing_information": self.status != "SUPPORTED_EVIDENCE",
        }


def requirements(query):
    pieces = _SPLIT.split(query.normalized)
    if len(pieces) > 1 and not all(_QUESTION_CUE.search(piece) for piece in pieces):
        shared = re.search(r"\s+(nedir|nelerdir)\?\s*$", pieces[-1])
        if shared and len(pieces) == 2 and not _QUESTION_CUE.search(pieces[0]):
            pieces[0] += " " + shared[1] + "?"
        else:
            pieces = [query.normalized]
    if not 1 <= len(pieces) <= 3:
        return ()
    items = []
    for text in pieces:
        request = _request(text, "span-v3")
        if request is None or _ALTERNATIVE.search(text) or not text.strip("? "):
            return ()
        items.append(Requirement(text, request))
    return tuple(items)


def hypothesis(requirement, value):
    """Replace one recognized answer slot without deleting surrounding constraints."""
    text = requirement.question.rstrip("? .")
    pattern = _SLOT.get(requirement.request.value)
    if pattern and value:
        def fill(slot):
            if slot[0].startswith("tarih"):
                return slot[0].split()[0] + " " + value
            return value

        filled, count = pattern.subn(fill, text)
    elif requirement.request.value == "polarity":
        filled, count = _YES_NO.subn("", text)
    elif value and _GENERIC_SLOT.search(text):
        filled, count = _GENERIC_SLOT.subn(lambda _: value, text)
    else:
        return None
    filled = " ".join(filled.split())
    if count != 1 or not filled or "?" in filled or _QUESTION_CUE.search(filled):
        return None
    return filled + "."


def _header_spans(row, unit):
    if not unit.table:
        return ()
    matching = [loc for loc in row["locations"]
                if loc["table_id"] and unit.span.start <= loc["span"][0] < unit.span.end]
    if not matching:
        return ()
    ref = matching[0]
    keys = "table_id", "worksheet_name"
    return tuple(span for loc in row["locations"]
                 if loc["header"] and loc["span"][1] <= unit.span.start and all(loc[k] == ref[k] for k in keys)
                 if (span := _slice(row, *loc["span"])))


def _applicable(requirement, row, unit, article_filter):
    request = requirement.request
    if any(expected and actual != expected for expected, actual in (
        (article_filter, unit.article), (request.article, unit.article),
        (request.paragraph, unit.paragraph), (request.clause, unit.clause),
        (request.file_type, row["document_type"]),
    )) or (request.paragraph_required and unit.paragraph is None):
        return None
    scope = (*unit.scope, *_header_spans(row, unit))
    local = _lower(unit.span.text)
    premise = "\n".join(span.text for span in (*scope, unit.span))
    scoped = _lower(premise)
    if (request.exception or request.negative or not request.numbers <= set(_NUMBER.findall(local))
            or _EXCEPTION.search(scoped)
            or (_NEGATIVE.search(scoped) and request.value != "polarity")):
        return None
    required_guards = set(_CONDITION.findall(scoped))
    if not required_guards <= set(_CONDITION.findall(requirement.question)):
        return None
    conditions = set(_CONDITION_PHRASE.findall(local))
    asks_condition = bool(re.search(r"\bhangi koşul\w*\b", requirement.question))
    if conditions and not asks_condition and not conditions <= set(_CONDITION_PHRASE.findall(requirement.question)):
        return None
    roles = frozenset(_EXPLICIT_ROLE.findall(requirement.question))
    if roles and _missing(roles, _vocabulary(scoped, "span-v1"), "span-v1"):
        return None
    days = _QUALIFIED_DAYS.search(requirement.question)
    if days and not any(_day_kind(match[1]) == _day_kind(days[1]) for match in _QUALIFIED_DAYS.finditer(local)):
        return None
    return premise, scope


def _day_kind(kind):
    return "calendar" if kind == "takvim" else "working"


def _values(requirement, text, table):
    request = requirement.request
    local = _lower(text)
    values = _value(request.value, local, table)
    if request.value is None and (slot := _GENERIC_SLOT.search(requirement.question)):
        entity = frozenset({slot[1]})
        values = tuple(match[0] for match in re.finditer(r"\b([a-zçğıöşü]{3,})\s+([a-zçğıöşü]{3,})\b", local)
                       if not _missing(entity, _vocabulary(match[2], "span-v1"), "span-v1"))
    if request.value == "duration" and request.duration_unit:
        values = tuple(value for value in values if re.search(r"\b" + request.duration_unit, value))
    requested_days = _QUALIFIED_DAYS.search(requirement.question)
    if requested_days and request.value == "duration":
        values = tuple(value for value in values if (found := _QUALIFIED_DAYS.search(value))
                       and _day_kind(found[1]) == _day_kind(requested_days[1]))
    return tuple(dict.fromkeys(values))


def _candidate(requirement, row, unit, article_filter):
    compatible = _applicable(requirement, row, unit, article_filter)
    if compatible is None:
        return None
    premise, scope = compatible
    direct = _match(requirement.request, row, unit, "span-v3")
    if direct and not requirement.request.value and len(requirement.request.terms) < 2 and not requirement.request.article:
        direct = None
    values = _values(requirement, unit.span.text, unit.table)
    if requirement.request.value and len(values) != 1:
        return None
    if not direct:
        # A shared topic anchor admits a candidate to verification only.
        terms = requirement.request.terms
        missing = _missing(terms, _vocabulary(premise, "span-v3"), "span-v3")
        if not values or (not requirement.request.article and (not terms or missing == terms)):
            return None
    return premise, scope, bool(direct), values


def _witness(row, unit, spans, method):
    return {
        "evidence_unit_id": digest_json([row["document_id"], row["document_version_id"], unit.span.as_dict()["source_span"]]),
        "chunk_id": row["chunk_id"], "document_id": row["document_id"], "document_version_id": row["document_version_id"],
        "source_path": row["source_path"], "article": unit.article, "paragraph": unit.paragraph, "clause": unit.clause,
        "worksheet": unit.worksheet, "source_cells": [
            {"row": loc["row"], "column": loc["column"], "source_span": loc["span"]}
            for loc in row["locations"] if unit.table and loc["row"] is not None
            and any(span.start <= loc["span"][0] < loc["span"][1] <= span.end for span in spans)
        ],
        "effective_status": row["document_status"], "effective_from": row["effective_from"],
        "effective_to": row["effective_to"], "eligibility_status": row["eligibility_status"],
        "support": method, "spans": [span.as_dict() for span in spans],
    }


def assess_semantic(query, selected, pool, *, article_filter=None, verifier: SourceSupport | None = None,
                    policy=SemanticPolicy(), pool_available=True):
    if query.institution or not pool_available:
        return Decision("INELIGIBLE_SOURCE", "NO_ELIGIBLE_SOURCE", {})
    wanted = requirements(query)
    if not wanted:
        return Decision("AMBIGUOUS_QUESTION", "AMBIGUOUS_REQUIREMENTS", {})
    if policy.require_nli and verifier is None:
        return Decision("MODEL_UNAVAILABLE", "REQUIRED_NLI_UNAVAILABLE", {}, requirements=len(wanted))
    rows = tuple(pool)
    selected_ids = {row["chunk_id"] for row in selected}
    unit_rows = [(row, unit) for row in rows for unit in _units(row)]
    used = {}
    groups = {}
    cache = {}

    def stop(status, reason):
        return Decision(status, reason, {}, requirements=len(wanted), verified_pairs=len(cache))

    for requirement in wanted:
        matches = []
        contradicted = False
        verified_literal_values = set()
        for row, unit in unit_rows:
            candidate = _candidate(requirement, row, unit, _lower(article_filter) if article_filter else None)
            if candidate is None:
                continue
            premise, scope, direct, values = candidate
            if direct and values:
                verified_literal_values.add(tuple(sorted(values)))
            method = "STRUCTURAL_SOURCE_SUPPORT"
            if policy.require_nli or not direct:
                if verifier is None:
                    continue
                propositions = tuple((value, hypothesis(requirement, value)) for value in values)
                bounded = [(value, statement) for value, statement in propositions if statement]
                if not bounded:
                    continue
                accepted = []
                for value, statement in bounded:
                    pair = premise, statement
                    if pair not in cache:
                        if len(cache) >= policy.max_pairs:
                            return stop("INSUFFICIENT_EVIDENCE", "VERIFICATION_BUDGET_EXHAUSTED")
                        try:
                            cache[pair] = verifier.score(*pair)
                        except (OSError, RuntimeError, TimeoutError, ValueError, ImportError):
                            return stop("MODEL_UNAVAILABLE", "NLI_SCORING_FAILED")
                    score = cache[pair]
                    if score.contradiction >= policy.contradiction and direct:
                        contradicted = True
                    if (score.entailment >= policy.entailment and score.contradiction < policy.contradiction
                            and score.entailment - max(score.neutral, score.contradiction) >= policy.margin):
                        accepted.append(value)
                if not accepted:
                    continue
                values = tuple(accepted)
                method = "NLI_AND_STRUCTURAL_CONSTRAINTS"
            matches.append((row, unit, scope, tuple(sorted(values)), method))
        verified_literal_values.update(values for _, _, _, values, _ in matches if values)
        if contradicted or len(verified_literal_values) > 1:
            return stop("CONFLICTING_EVIDENCE", "CONTRADICTORY_OR_DISAGREEING_SOURCES")
        witness = next((item for item in matches if item[0]["chunk_id"] in selected_ids), None)
        if witness is None:
            reason = ("SOURCE_BELOW_CONTEXT_CUTOFF" if matches else
                      "SEMANTIC_SUPPORT_UNRESOLVED" if verifier else "SOURCE_CONSTRAINTS_OR_SUPPORT_INCOMPLETE")
            return stop("INSUFFICIENT_EVIDENCE", reason)
        row, unit, scope, _, method = witness
        spans = (*scope, unit.span)
        entry = _witness(row, unit, spans, method)
        used[entry["evidence_unit_id"]] = entry
        group = groups.setdefault(row["chunk_id"], {})
        for span in spans:
            group[span.start, span.end] = span
    return Decision("SUPPORTED_EVIDENCE", None, {key: _merged_spans(group) for key, group in groups.items()},
                    tuple(used.values()), len(wanted), len(cache))
