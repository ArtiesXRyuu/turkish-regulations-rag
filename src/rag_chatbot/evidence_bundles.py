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
_TEMPERATURE_RE = re.compile(r"(?:(?<!\d)([+-])?\s*(\d+(?:[.,]\d+)?))\s*(?:°\s*c|derece\w*)\b")
_PERCENT_RE = re.compile(r"(?:%\s*(\d+(?:[.,]\d+)?)|\byüzde\s+(\d+(?:[.,]\d+)?)\b)")
_FREQUENCY_RE = re.compile(
    r"\b(?:her\s+(?:ay\w*|hafta\w*|yıl\w*|dönem\w*|yarıyıl\w*|gün\w*)(?:\s+(?:ilk|son)\s+hafta\w*)?|"
    r"(?:ayda|haftada|yılda|dönemde|yarıyılda|günde)\s+(?:bir|iki|üç|dört|beş|\d+)\s+(?:kez|defa|sefer)|"
    r"(?:aylık|haftalık|yıllık|dönemlik|günlük)\s+(?:denetim\w*|rapor\w*|kontrol\w*|periyot\w*))\b"
)
_COUNT_RE = re.compile(
    r"\b(?:\d+|bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on|on\s+iki|on\s+beş|yirmi|otuz)\s+"
    r"(?:üye|kişi|seans|kredi|akts|ders|belge|adet|defa|kez|oturum|yarıyıl|dönem)\w*\b"
)
_COMPARATOR_PATTERNS = {
    "min": re.compile(r"\b(?:en\s+az|asgari|alt\s+sınır\w*|ve\s+üzeri|aşağı\s+olmamak)\b"),
    "max": re.compile(r"\b(?:en\s+fazla|azami|üst\s+sınır\w*|geçemez|aşamaz|en\s+geç|fazla\s+olamaz)\b"),
}
_PDF_HEADING_RE = re.compile(r"^(?:(?:ek|geçici)\s+)?madde\s+\d", re.I)
_PDF_NEW_UNIT_RE = re.compile(
    r"^(?:\(\d+\)|[a-zçğıöşü]{1,3}\)|(?:ek|geçici)?\s*madde\s+\d|kurgusal\s+test\s+belgesi\b|"
    r"(?:bölüm|kısım|ekler|ek)\b)",
    re.I,
)
_PDF_PAGE_FOOTER_RE = re.compile(r"^(?:sayfa\s+\d+(?:\s*/\s*\d+)?|\d+\s*/\s*\d+|\d+)$", re.I)
_MARKER_PREFIX_RE = re.compile(r"^\s*(?:\(\d+\)|[a-zçğıöşü]{1,3}\))\s*", re.I)
_SENTENCE_SPLIT_RE = re.compile(r"[^\s].*?(?:[.!?](?=\s|$)|$)", re.DOTALL)
_ANAPHORA_RE = re.compile(r"^(?:bu|söz konusu)\s")
_BOILERPLATE_CELL_RE = re.compile(r"^(?:kurgusal\s+test\s+belgesi\b|uygulama\s+başlığı\b|uygulanan\s+hüküm\b|kayıt\s+ögesi\b)", re.I)


def normalize_soft_wrap(text: str) -> str:
    """Normalize soft physical line wraps and hyphenation without changing semantic content."""
    if not text:
        return ""
    dehyphen = re.sub(r"-\s*\n\s*(?=[a-zçğıöşü])", "", text)
    return re.sub(r"\s*\n\s*", " ", dehyphen).strip()


@dataclass(frozen=True, slots=True)
class LogicalTableMeta:
    worksheet: str | None
    row_index: int | None
    table_title: str | None
    column_headers: tuple[str, ...]
    row_label: str | None
    row_label_span: Span | None
    rule_text: str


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
    temperatures: tuple[str, ...] = ()
    percentages: tuple[str, ...] = ()
    frequencies: tuple[str, ...] = ()
    counts: tuple[str, ...] = ()
    comparators: frozenset[str] = frozenset()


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
    source_intervals: tuple[tuple[int, int], ...] = ()
    logical_text: str = ""
    table_meta: LogicalTableMeta | None = None

    @property
    def display_text(self) -> str:
        return self.logical_text or normalize_soft_wrap(self.unit.span.text)

    @property
    def unresolved_references(self) -> tuple[str, ...]:
        return tuple(x.referenced_article for x in self.cross_references if not x.resolved)

    def to_source(self, presentation_id: str, *, verified: bool = False) -> Source:
        return Source(presentation_id, self.row, self.unit, self.scope, verified)

    def concise_view(self, presentation_id: str) -> dict[str, Any]:
        """Compact selection view preserving logical text, row label, conditions, exceptions, and cross-references."""
        payload: dict[str, Any] = {
            "id": presentation_id,
            "doc": self.row["title"],
            "text": self.display_text,
        }
        if self.unit.article:
            payload["art"] = self.unit.article
        if self.table_meta and self.table_meta.row_label:
            payload["row"] = self.table_meta.row_label
        if self.sibling_qualifiers:
            payload["cond"] = normalize_soft_wrap(self.sibling_qualifiers[0].text)
        resolved_xrefs = [
            f"[M.{x.referenced_article}] {normalize_soft_wrap(x.target_text)}"
            for x in self.cross_references
            if x.resolved and x.target_text
        ]
        if resolved_xrefs:
            payload["xref"] = resolved_xrefs[0]
        return payload

    def full_bundle_dict(self, presentation_id: str) -> dict[str, Any]:
        """Complete source-grounded bundle for verification, telemetry, and grounded rendering."""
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
            "source_intervals": [list(iv) for iv in (self.source_intervals or ((self.unit.span.start, self.unit.span.end),))],
            "text": self.unit.span.text,
            "logical_text": self.display_text,
            "table_metadata": (
                {
                    "worksheet": self.table_meta.worksheet,
                    "row_index": self.table_meta.row_index,
                    "table_title": self.table_meta.table_title,
                    "column_headers": list(self.table_meta.column_headers),
                    "row_label": self.table_meta.row_label,
                }
                if self.table_meta
                else None
            ),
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
    clean_text = normalize_soft_wrap(text)
    clean_sib = normalize_soft_wrap(sibling_text) if sibling_text else ""
    norm = normalize_turkish(clean_text)
    full_norm = normalize_turkish(f"{clean_text} {clean_sib}") if clean_sib else norm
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
    temperatures = tuple(
        dict.fromkeys(f"{m.group(1) or ''}{m.group(2).replace(',', '.')}°c" for m in _TEMPERATURE_RE.finditer(norm))
    )
    percentages = tuple(
        dict.fromkeys((m.group(1) or m.group(2)).replace(",", ".") + "%" for m in _PERCENT_RE.finditer(norm))
    )
    frequencies = tuple(dict.fromkeys(m.group(0).strip() for m in _FREQUENCY_RE.finditer(norm)))
    counts = tuple(dict.fromkeys(m.group(0).strip() for m in _COUNT_RE.finditer(norm)))
    comparators = frozenset(name for name, pat in _COMPARATOR_PATTERNS.items() if pat.search(norm))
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
        temperatures=temperatures,
        percentages=percentages,
        frequencies=frequencies,
        counts=counts,
        comparators=comparators,
    )


def _doc_family_prefix(source_path: str) -> str:
    stem = Path(source_path).stem
    return stem.split("-")[0]


def _slice_row(row: dict[str, Any], start: int, end: int) -> Span | None:
    origin, stop = row["source_span"]
    if origin <= start < end <= stop:
        return Span(start, end, row["text"][start - origin : end - origin])
    return None


def _is_soft_wrap_continuation(
    prev_text: str,
    curr_text: str,
    prev_end: int,
    curr_start: int,
    prev_loc: dict[str, Any],
    curr_loc: dict[str, Any],
) -> bool:
    """Distinguish soft PDF/layout line wrapping from real legal paragraph, heading, or clause boundaries."""
    if prev_loc.get("article") != curr_loc.get("article"):
        return False
    if prev_loc.get("paragraph") != curr_loc.get("paragraph"):
        return False
    if prev_loc.get("clause") != curr_loc.get("clause"):
        return False
    # Adjacent in canonical projection (separated only by a single newline)
    if curr_start > prev_end + 2:
        return False
    prev_s = prev_text.strip()
    curr_s = curr_text.strip()
    if not prev_s or not curr_s:
        return False
    if _PDF_PAGE_FOOTER_RE.match(curr_s) or _PDF_PAGE_FOOTER_RE.match(prev_s):
        return False
    # Never merge into or across a new article, paragraph marker, clause marker, or document title
    if _PDF_NEW_UNIT_RE.match(curr_s) or _PDF_HEADING_RE.match(prev_s):
        return False
    # Never merge across an uppercase section/title header
    if prev_s.isupper() and len(prev_s.split()) >= 2:
        return False
    if curr_s.isupper() and len(curr_s.split()) >= 2:
        return False
    # If previous line ended with sentence-terminal punctuation, it is NOT a soft mid-sentence wrap
    if prev_s[-1] in ".!?:":
        return False
    return True


def extract_logical_units(
    row: dict[str, Any],
) -> list[tuple[Unit, tuple[tuple[int, int], ...], str, LogicalTableMeta | None]]:
    """Format-independent logical provision extraction across TXT, PDF, DOCX, and XLSX.

    Preserves exact canonical projection character offsets while reassembling soft-wrapped
    PDF lines into coherent logical provisions and separating XLSX table metadata from
    substantive regulatory rules.
    """
    origin, stop = row["source_span"]
    headings: dict[str | None, Span] = {}
    paragraphs: dict[tuple[str | None, str | None], Span] = {}
    introductions: dict[str | None, Span] = {}

    table_headers: dict[tuple[str, str | None], list[Span]] = defaultdict(list)
    table_rows: dict[tuple[str, str | None, int | None, str | None, str | None, str | None], list[Span]] = defaultdict(list)
    narrative_groups: list[list[tuple[dict[str, Any], Span, int, int]]] = []

    for loc in row["locations"]:
        start, end = int(loc["span"][0]), int(loc["span"][1])
        clipped = _slice_row(row, max(start, origin), min(end, stop))
        if not clipped or not clipped.text.strip():
            continue
        article = normalize_turkish(loc["article"]) if loc.get("article") else None
        paragraph, clause = loc.get("paragraph"), loc.get("clause")

        if loc.get("table_id"):
            if start == clipped.start and end == clipped.end:
                if loc.get("header"):
                    table_headers[(loc["table_id"], loc.get("worksheet_name"))].append(clipped)
                else:
                    table_rows[(loc["table_id"], loc.get("worksheet_name"), loc.get("row"), article, paragraph, clause)].append(clipped)
            continue

        if _PDF_PAGE_FOOTER_RE.match(clipped.text.strip()):
            continue
        if _PDF_HEADING_RE.match(clipped.text):
            headings[article] = clipped
            continue
        if not article and loc.get("section") == clipped.text:
            continue

        if narrative_groups:
            last_loc, last_span, _, _ = narrative_groups[-1][-1]
            if _is_soft_wrap_continuation(last_span.text, clipped.text, last_span.end, clipped.start, last_loc, loc):
                narrative_groups[-1].append((loc, clipped, start, end))
                continue
        narrative_groups.append([(loc, clipped, start, end)])

    results: list[tuple[Unit, tuple[tuple[int, int], ...], str, LogicalTableMeta | None]] = []

    # 1) Emit coherent logical narrative units (TXT, PDF, DOCX paragraphs)
    for group in narrative_groups:
        first_loc, first_span, first_orig_start, _ = group[0]
        _, last_span, _, last_orig_end = group[-1]
        merged = _slice_row(row, first_span.start, last_span.end)
        if not merged:
            continue
        article = normalize_turkish(first_loc["article"]) if first_loc.get("article") else None
        paragraph, clause = first_loc.get("paragraph"), first_loc.get("clause")
        scope = tuple(
            sp for sp in (
                headings.get(article),
                paragraphs.get((article, paragraph)) if clause else introductions.get(article) if paragraph else None,
            )
            if sp is not None
        )
        intervals = tuple((sp.start, sp.end) for _, sp, _, _ in group)
        marker = _MARKER_PREFIX_RE.match(merged.text)
        body_start = marker.end() if marker else 0
        previous: Span | None = None
        for index, match in enumerate(_SENTENCE_SPLIT_RE.finditer(merged.text, body_start)):
            if (index == 0 and first_span.start != first_orig_start) or (
                match.end() == len(merged.text) and last_span.end != last_orig_end and match[0][-1] not in ".!?"
            ):
                continue
            sent_span = _slice_row(row, merged.start + match.start(), merged.start + match.end())
            if not sent_span:
                continue
            if not clause and paragraph and index == 0:
                paragraphs[(article, paragraph)] = sent_span
                if paragraph == "1":
                    introductions.setdefault(article, sent_span)
            if previous and _ANAPHORA_RE.match(normalize_turkish(sent_span.text)):
                merged_anaph = _slice_row(row, previous.start, sent_span.end)
                if merged_anaph:
                    sent_span = merged_anaph
            sent_intervals = tuple(
                (max(iv_s, sent_span.start), min(iv_e, sent_span.end))
                for iv_s, iv_e in intervals
                if max(iv_s, sent_span.start) < min(iv_e, sent_span.end)
            ) or ((sent_span.start, sent_span.end),)
            unit = Unit(sent_span, scope, article, paragraph, clause, first_loc.get("section"))
            results.append((unit, sent_intervals, normalize_soft_wrap(sent_span.text), None))
            previous = _slice_row(row, merged.start + match.start(), merged.start + match.end())

    # 2) Emit logical table row units separating metadata (title, headers, row label) from substantive rule
    for (table_id, worksheet, row_idx, article, paragraph, clause), spans in table_rows.items():
        if not spans:
            continue
        hdr_spans = table_headers.get((table_id, worksheet), [])
        col_headers = tuple(normalize_soft_wrap(h.text) for h in hdr_spans if h.text.strip())

        table_title: str | None = None
        row_label_span: Span | None = None
        rule_spans: list[Span] = list(spans)

        if len(spans) >= 3 and _BOILERPLATE_CELL_RE.match(spans[0].text.strip()):
            table_title = normalize_soft_wrap(spans[0].text)
            row_label_span = spans[1]
            rule_spans = spans[2:]
        elif len(spans) >= 2:
            if _BOILERPLATE_CELL_RE.match(spans[0].text.strip()):
                table_title = normalize_soft_wrap(spans[0].text)
                rule_spans = spans[1:]
            else:
                row_label_span = spans[0]
                rule_spans = spans[1:]

        legacy_two_col = (
            len(spans) == 2
            and re.fullmatch(r"çizelge\s+satırı\s+\d+", normalize_turkish(spans[0].text.strip())) is not None
        )
        if legacy_two_col:
            row_label_span = spans[0]
            rule_spans = spans[1:]
            unit_span = _slice_row(row, spans[0].start, spans[-1].end)
            rule_span = _slice_row(row, rule_spans[0].start, rule_spans[-1].end)
        else:
            unit_span = _slice_row(row, rule_spans[0].start, rule_spans[-1].end) if rule_spans else None
            rule_span = unit_span

        # Skip pure header/title rows that contain no substantive rule text
        if not rule_spans or not unit_span or not rule_span:
            continue
        if len(rule_span.text.strip()) < 10:
            continue
        if _BOILERPLATE_CELL_RE.match(rule_span.text.strip()) and len(rule_span.text.strip()) < 80:
            continue

        row_label_clean = normalize_soft_wrap(row_label_span.text) if row_label_span else None
        row_scope: tuple[Span, ...] = ()
        if row_label_span and row_label_clean and not re.fullmatch(r"çizelge\s+satırı\s+\d+", normalize_turkish(row_label_clean)):
            row_scope = (row_label_span,)

        logical_rule = normalize_soft_wrap(rule_span.text)
        tmeta = LogicalTableMeta(
            worksheet=worksheet,
            row_index=row_idx,
            table_title=table_title,
            column_headers=col_headers,
            row_label=row_label_clean,
            row_label_span=row_label_span,
            rule_text=logical_rule,
        )
        intervals = tuple((sp.start, sp.end) for sp in rule_spans)
        unit = Unit(unit_span, row_scope, article, paragraph, clause, None, worksheet, True)
        results.append((unit, intervals, logical_rule, tmeta))

    return results


def _strip_embedded_adversarial_sentences(
    unit: Unit,
    intervals: tuple[tuple[int, int], ...],
    logical_text: str,
    is_injection_fn: Any,
) -> tuple[Unit, tuple[tuple[int, int], ...], str] | None:
    """Drop pure adversarial units; if legitimate sentences sit beside an adversarial sentence, keep only clean spans."""
    raw = unit.span.text
    sent_matches = [m for m in _SENTENCE_SPLIT_RE.finditer(raw) if m.group(0).strip()]
    if len(sent_matches) <= 1:
        return None
    clean_matches = [m for m in sent_matches if not is_injection_fn(normalize_soft_wrap(m.group(0)))]
    if not clean_matches:
        return None
    # Keep contiguous prefix/suffix spans only so the single canonical Span remains strictly valid and traceable
    # without encompassing any excised adversarial instruction text.
    best_group: list[re.Match[str]] = []
    current_group: list[re.Match[str]] = []
    for m in sent_matches:
        if not is_injection_fn(normalize_soft_wrap(m.group(0))):
            current_group.append(m)
            if len(current_group) > len(best_group):
                best_group = list(current_group)
        else:
            current_group = []
    if not best_group:
        return None
    start_rel = best_group[0].start()
    end_rel = best_group[-1].end()
    clean_raw = raw[start_rel:end_rel].strip()
    if not clean_raw or is_injection_fn(clean_raw):
        return None
    lead_ws = len(raw[start_rel:end_rel]) - len(raw[start_rel:end_rel].lstrip())
    abs_start = unit.span.start + start_rel + lead_ws
    abs_end = abs_start + len(clean_raw)
    clean_span = Span(abs_start, abs_end, clean_raw)
    clean_unit = Unit(
        clean_span,
        tuple(s for s in unit.scope if not is_injection_fn(s.text)),
        unit.article,
        unit.paragraph,
        unit.clause,
        unit.page,
        unit.worksheet,
        unit.table,
    )
    return clean_unit, ((abs_start, abs_end),), normalize_soft_wrap(clean_raw)


def build_evidence_bundles(rows: list[dict[str, Any]]) -> list[EvidenceBundle]:
    """Build high-recall format-independent EvidenceBundles preserving exact source spans and logical structure."""
    raw_items: list[tuple[dict[str, Any], Unit, tuple[Span, ...], tuple[tuple[int, int], ...], str, LogicalTableMeta | None]] = []
    by_ver_art_para: dict[tuple[str, str | None, str | None], list[tuple[Unit, LogicalTableMeta | None]]] = defaultdict(list)
    by_article_active: dict[str, list[tuple[dict[str, Any], Unit, str]]] = defaultdict(list)

    from .factual_verification import is_adversarial_prompt_injection

    for row in rows:
        if not safe_text(row["text"]):
            continue
        for unit, intervals, logical_text, tmeta in extract_logical_units(row):
            if is_adversarial_prompt_injection(logical_text) or is_adversarial_prompt_injection(unit.span.text):
                salvaged = _strip_embedded_adversarial_sentences(
                    unit, intervals, logical_text, is_adversarial_prompt_injection
                )
                if salvaged is None:
                    continue
                unit, intervals, logical_text = salvaged
                if tmeta is not None:
                    tmeta = LogicalTableMeta(
                        tmeta.worksheet,
                        tmeta.row_index,
                        tmeta.table_title,
                        tmeta.column_headers,
                        tmeta.row_label,
                        tmeta.row_label_span,
                        logical_text,
                    )
            # For narrative units attach article headers; for table rows keep clean row_label scope (never boilerplate title headers)
            if unit.table:
                scope = tuple(s for s in unit.scope if not is_adversarial_prompt_injection(s.text))
            else:
                scope = tuple(
                    s for s in (*unit.scope, *_header_spans(row, unit))
                    if not is_adversarial_prompt_injection(s.text)
                )
            raw_items.append((row, unit, scope, intervals, logical_text, tmeta))
            by_ver_art_para[(row["document_version_id"], unit.article, unit.paragraph)].append((unit, tmeta))
            if unit.article is not None:
                by_article_active[unit.article].append((row, unit, logical_text))

    bundles: list[EvidenceBundle] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for row, unit, scope, intervals, logical_text, tmeta in raw_items:
        key = (row["document_version_id"], unit.span.start, unit.span.end)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        scope_spans = {(s.start, s.end) for s in scope}

        siblings: list[Span] = []
        unit_norm = normalize_turkish(logical_text)
        unit_row_num = tmeta.row_index if (tmeta and tmeta.row_index is not None) else None
        if unit_row_num is None and tmeta and tmeta.row_label:
            rm = re.search(r"çizelge\s+satırı\s+(\d+)", normalize_turkish(tmeta.row_label))
            unit_row_num = int(rm.group(1)) if rm else None
        unit_core_stems = text_stems(logical_text, include_equivalents=False)

        for other, other_tmeta in by_ver_art_para.get((row["document_version_id"], unit.article, unit.paragraph), ()):
            if other.span == unit.span or (other.span.start, other.span.end) in scope_spans:
                continue
            if is_adversarial_prompt_injection(other.span.text):
                continue
            other_norm = normalize_turkish(normalize_soft_wrap(other.span.text))
            if unit.article is None:
                other_row_num = other_tmeta.row_index if (other_tmeta and other_tmeta.row_index is not None) else None
                if other_row_num is None and other_tmeta and other_tmeta.row_label:
                    om = re.search(r"çizelge\s+satırı\s+(\d+)", normalize_turkish(other_tmeta.row_label))
                    other_row_num = int(om.group(1)) if om else None
                is_next_row = (
                    unit_row_num is not None
                    and other_row_num is not None
                    and other_row_num == unit_row_num + 1
                    and (tmeta is None or other_tmeta is None or tmeta.worksheet == other_tmeta.worksheet)
                )
                is_backref = bool(
                    re.search(r"\b(?:belirtilen\s+istisna|bu\s+hüküm|bu\s+kural|bu\s+istisna|yukarıdaki|ancak|hariç)\b", other_norm)
                )
                if is_next_row and is_backref:
                    siblings.append(other.span)
            else:
                if _QUALIFIER_RE.search(other_norm) or _NEGATION_RE.search(other_norm):
                    other_stems = text_stems(other_norm, include_equivalents=False)
                    if (
                        re.search(r"^(?:\(\d+\)\s*)?(?:ancak|yalnızca|sadece|bu\s+hüküm|istisna|hariç)", other_norm)
                        or len(unit_core_stems & other_stems) >= 2
                    ):
                        siblings.append(other.span)

        # Resolve 1-hop cross-references safely
        xrefs: list[CrossRefLink] = []
        seen_ref_arts: set[str] = set()
        for m in _XREF_RE.finditer(unit_norm):
            ref_art = m.group(1) or m.group(2)
            if not ref_art or ref_art in seen_ref_arts:
                continue
            seen_ref_arts.add(ref_art)
            cands = by_article_active.get(ref_art, [])
            match_pair = next(
                ((r, u, lt) for r, u, lt in cands if r["document_version_id"] == row["document_version_id"] and u.span != unit.span),
                None,
            )
            if match_pair is None:
                fam = _doc_family_prefix(row["source_path"])
                match_pair = next(
                    (
                        (r, u, lt)
                        for r, u, lt in cands
                        if _doc_family_prefix(r["source_path"]) == fam
                        and r["document_version_id"] != row["document_version_id"]
                        and r["document_status"] == row["document_status"]
                    ),
                    None,
                )
            if match_pair is not None:
                tr, tu, tlt = match_pair
                xrefs.append(
                    CrossRefLink(
                        referenced_article=ref_art,
                        target_version_id=tr["document_version_id"],
                        target_title=tr["title"],
                        target_span=(tu.span.start, tu.span.end),
                        target_text=tlt,
                        resolved=True,
                    )
                )
            else:
                xrefs.append(CrossRefLink(ref_art, None, None, None, None, False))

        meta_parts = [row["title"]]
        if tmeta and tmeta.row_label:
            meta_parts.append(tmeta.row_label)
        combined_text = " ".join(
            [*meta_parts, *(normalize_soft_wrap(s.text) for s in scope), logical_text, *(normalize_soft_wrap(s.text) for s in siblings[:2])]
        )
        features = extract_legal_features(logical_text, " ".join(normalize_soft_wrap(s.text) for s in siblings[:2]))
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
                source_intervals=intervals,
                logical_text=logical_text,
                table_meta=tmeta,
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


_BUNDLE_VEC_CACHE: dict[tuple[int, tuple[str, int, int], str], list[float]] = {}
_MAX_BUNDLE_VEC_CACHE = 4096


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

    # 1. Stem overlap on requirement content terms (+ higher weight on high-specificity terms)
    hits = 0.0
    total_w = 0.0
    unit_stems = text_stems(bundle.display_text, include_equivalents=True)
    for term in req.content_terms:
        t_stems = turkish_stems(term, include_equivalents=True)
        w = 1.25 if term in req.high_specificity_terms else 1.0
        total_w += w
        if t_stems & unit_stems:
            hits += w
        elif t_stems & bundle.stems:
            hits += 0.65 * w
    for term in req.inherited_topic_terms:
        if term in req.content_terms:
            continue
        t_stems = turkish_stems(term, include_equivalents=True)
        total_w += 0.45
        if t_stems & bundle.stems:
            hits += 0.45
    lex = hits / total_w if total_w > 0 else 0.0

    # 2. Answer-type, typed attribute, exception/condition, & legal feature compatibility bonus
    bonus = 0.0
    f = bundle.features
    attr = req.requested_attribute or req.answer_type
    if attr == "temperature":
        if f.temperatures:
            bonus += 0.28
        else:
            bonus -= 0.14
    elif attr == "percentage":
        if f.percentages:
            bonus += 0.25
        else:
            bonus -= 0.12
    elif attr == "frequency":
        if f.frequencies:
            bonus += 0.25
        else:
            bonus -= 0.10
    elif attr == "count":
        if f.counts:
            bonus += 0.22
    elif req.answer_type == "authority":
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

    # Prefer explicit exception/condition provisions when the question asks about an exception or condition
    if req.has_exception_cue:
        if f.has_exception:
            bonus += 0.22
        elif f.has_condition:
            bonus += 0.10
        elif "prohibited" in f.modalities and not f.has_exception and not f.has_condition:
            bonus -= 0.10
    elif req.has_condition_cue and (f.has_condition or f.has_exception):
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

    # Compute dense similarities using the index's existing embedding provider (caching static corpus bundle vectors only)
    dense_scores: dict[tuple[int, tuple[str, int, int]], float] = {}
    provider = getattr(engine.index, "provider", None)
    if provider is not None and bundles:
        req_texts = [
            (" ".join(sorted(r.inherited_topic_terms)) + " " + r.text).strip()
            for r in analysis.requirements
        ]
        prov_id = id(provider)
        bundle_texts = [f"{b.row['title']}: {b.display_text}" for b in bundles]
        cache_keys = [(prov_id, b.key, bt) for b, bt in zip(bundles, bundle_texts)]
        missing_idx = [i for i, ck in enumerate(cache_keys) if ck not in _BUNDLE_VEC_CACHE]
        try:
            q_vecs = provider.embed(req_texts)
            if missing_idx:
                new_vecs = provider.embed([bundle_texts[i] for i in missing_idx])
                if len(_BUNDLE_VEC_CACHE) + len(missing_idx) > _MAX_BUNDLE_VEC_CACHE:
                    _BUNDLE_VEC_CACHE.clear()
                for i, vec in zip(missing_idx, new_vecs):
                    _BUNDLE_VEC_CACHE[cache_keys[i]] = vec
            b_vecs = [_BUNDLE_VEC_CACHE[ck] for ck in cache_keys]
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
