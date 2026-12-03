"""Conservative source span matching for Turkish synthetic retrieval."""

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from unicodedata import normalize

from .embeddings import tokens

_CASE = str.maketrans("Iİ", "ıi")
_ORDINALS = dict(zip("birinci ikinci üçüncü dördüncü beşinci altıncı yedinci sekizinci dokuzuncu onuncu".split(),
                     map(str, range(1, 11)), strict=True))
_ORDINAL = "(?:" + "|".join(_ORDINALS) + r"|\d+(?:\s*(?:nci|ncı|inci|ıncı|uncu|üncü|ncu|ncü))?)"
_ARTICLE = re.compile(
    rf"\b(?:(geçici|ek)\s+)?madde\s+(\d+(?:/[a-zçğıöşü]+)?)(?:['’][a-zçğıöşü]+)?"
    rf"|\b({_ORDINAL})\s+madd(?:e|esi|esinde|esinin)\b")
_SUBDIVISION = re.compile(rf"\b({_ORDINAL})\.?\s+fıkra\w*")
_CLAUSE = re.compile(r"\b([a-zçğıöşü]{1,3})\)?\s+bend\w*")
_HEADING = re.compile(r"^(?:(?:ek|geçici)\s+)?madde\s+\d", re.I)
_MARKER = re.compile(r"^\s*(?:\(\d+\)|[a-zçğıöşü]{1,3}\))\s*", re.I)
_SENTENCE = re.compile(r"[^\s].*?(?:[.!?](?=\s|$)|$)", re.DOTALL)
_ANAPHORA = re.compile(r"^(?:bu|söz konusu)\s")
_COORDINATE = re.compile(r"\b(?:ve|ayrıca)\b|;")
_NEGATIVE = re.compile(r"\b(?:değil\w*|yasak\w*|\w{3,}(?:amaz|emez|ılmaz|ilmez))\b")
_EXCEPTION = re.compile(r"\b(?:hariç|dışında|istisna\w*)\b")
_NUMBER = re.compile(r"\b\d+(?:[-./:]\d+)*(?:t\d+(?::\d+)*)?\b")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?=[t\s]|$)|\b(?:19|20)\d{2}\b")
_WORD_NUMBERS = ("bir iki üç dört beş altı yedi sekiz dokuz on yirmi otuz kırk elli altmış yetmiş seksen "
                 "doksan yüz bin".split())
_NUMBER_WORD = r"(?:" + "|".join(_WORD_NUMBERS) + r")"
_COUNT = rf"(?:\d+|{_NUMBER_WORD}(?:\s+{_NUMBER_WORD})*)"
_DURATION = re.compile(rf"\b{_COUNT}\s+(?:(?:iş|takvim|çalışma)\s+)?(?:gün|hafta|ay|yıl|saat)\w*")
_TIME = re.compile(rf"\b(?:saat\s+{_COUNT}(?:[:.]\d+)?\w*|\d{{1,2}}:\d{{2}})\b")
_WEEKDAY = re.compile(r"\b(?:pazartesi|salı|çarşamba|perşembe|cuma|cumartesi|pazar)\b")
_MONTH = re.compile(r"\b(?:ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık)\b")
_COLOR = re.compile(r"\b(?:beyaz|siyah|kırmızı|mavi|yeşil|sarı|mor|turuncu|lacivert|gri|pembe|kahverengi)\b")
_REFERENCE = re.compile(rf"\b{_ORDINAL}\s+madd(?:esi|esinin|eye|ede|e)\b")
_YES_NO = re.compile(r"\b(?:mı|mi|mu|mü)(?:dır|dir|dur|dür)?\b")
_QUESTION_CUE = re.compile(r"\b(?:hangi|hangisi(?:dir)?|ne|nedir|nelerdir|kaç|nerede|nereye|nereden|nasıl|kim|kime|niçin)\b|"
                           + _YES_NO.pattern)
_LOCATION = re.compile(r"\b[a-zçğıöşü]{3,}(?:ında|inde|unda|ünde|ından|inden|undan|ünden)\b")
_REQUEST = frozenset(
    "acaba hangi ne nedir nedirler nelerdir nerede nereye nereden zaman kaç nasıl "
    "kurgusal uyarınca göre için bir ilgili ilişkin olarak cinsinden "
    "edilen verir verilir yapılır yapılan alınır bırakılır kullanılır kullanıldığı "
    "bildirilir tutulur saklanır başlar başlama sürer gündür açılır gerekir "
    "zorunluluk zorunludur gereken gerekli olan verilmesi miktarı belirt "
    "mı mi mu mü mıdır midir mudur müdür".split())
_SUFFIXES = tuple(sorted(set(
    "sındakilerin sindekilerin larındaki lerindeki larının lerinin larına lerine lerini larını "
    "sındaki sindeki undaki ündeki ındaki indeki sının sinin sunun sünün sından sinden sundan sünden "
    "sında sinde sunda sünde ların lerin ları leri larda lerde lardan lerden "
    "ında inde undan ünden ının inin unun ünün nın nin nun nün ını ini unu ünü ına ine una üne "
    "ısını isini ıyla iyle uyla üyle dan den tan ten da de ta te ını ini a e ya ye "
    "dır dir dur dür tır tir tur tür "
    "la le lı li lu lü ca ce lar ler sı si su sü ı i u ü ın in un ün".split()), key=len, reverse=True))
# Equivalences are limited to common administrative terms. They never remove
# a date, quantity, topic, condition or negation requirement.
_EQUIVALENTS = (
    {"başvuru", "müracaat"},
    {"başlangıç", "başla"},
    {"süre", "sınır"},
    {"mezuniyet", "bitirme", "graduation"},
    {"iş", "mesai", "çalışma"},
    {"aşama", "evre", "dönem"},
    {"takvim", "calendar"},
)
_V2_EQUIVALENTS = (
    {"duyuru", "sonuç"},
    {"ekran", "pano"},
    {"denkliği", "denklik", "eşleştirme"},
    {"heyeti", "heyet", "kurul"},
    {"toplanır", "toplan", "toplantı", "toplantısı"},
)
_V3_EQUIVALENTS = (
    {"giriş", "kapı"},
    {"işlem", "adım"},
)
_IRREGULAR = {"günlüğ": "günlük", "kapağ": "kapak", "tutanağ": "tutanak",
              "reng": "renk", "sürer": "süre"}
_V3_IRREGULAR = {"okunabilirliğ": "okunabilirlik"}
_V3_REQUEST = frozenset("hangisidir sunulan kullanılan bağlamında metninin ve ayrıca".split())
_V3_SUFFIXES = ("daki", "deki", "taki", "teki")
_FORMAT = {"pdf": "pdf", "word": "docx", "docx": "docx", "excel": "xlsx", "xlsx": "xlsx"}
_TABLE_WORDS = re.compile(r"\b(?:satır\w*|tablo\w*|çalışma sayfa\w*|sayfa\w*)\b")
_V2_REQUEST_REWRITES = (
    (re.compile(r"\bkaçırılan sınavın yerine yapılan oturum\b"), "telafi sınavı"),
    (re.compile(r"\bkaçırılan sınavı telafi eden oturum\b"), "telafi sınavı"),
    (re.compile(r"\bsağlık gerekçeli mazeret\b"), "sağlık mazeret"),
    (re.compile(r"\btören sırasında\b"), "tören"),
)


def _lower(text):
    return normalize("NFKC", text).translate(_CASE).lower()


def _forms(word, policy="span-v1"):
    stems = {word}
    suffixes = _SUFFIXES + (_V3_SUFFIXES if policy == "span-v3" else ())
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            stem = word[:-len(suffix)]
            # Four-letter roots, plus productive case endings on three-letter roots.
            if len(stem) >= 4 or suffix not in {"a", "e"}:
                stems.add(stem)
    stems |= {_IRREGULAR[stem] for stem in stems if stem in _IRREGULAR}
    if policy == "span-v3":
        stems |= {_V3_IRREGULAR[stem] for stem in stems if stem in _V3_IRREGULAR}
    groups = _EQUIVALENTS + (_V2_EQUIVALENTS if policy in {"span-v2", "span-v3"} else ())
    if policy == "span-v3":
        groups += _V3_EQUIVALENTS
    for group in groups:
        if stems & group:
            stems |= group
    return stems


def _vocabulary(text, policy="span-v1"):
    return set().union(*(_forms(word, policy) for word in tokens(text)))


def _missing(required, available, policy="span-v1"):
    return {term for term in required if not _forms(term, policy) & available}


@dataclass(frozen=True, slots=True)
class Request:
    terms: frozenset
    numbers: frozenset
    article: str | None
    paragraph: str | None
    clause: str | None
    file_type: str | None
    value: str | None
    negative: bool
    exception: bool
    work_days: bool
    duration_unit: str | None
    paragraph_required: bool


def _ordinal(text):
    first = text.rstrip(".").split()[0]
    return _ORDINALS.get(first, first)


def _request(text, policy="span-v1"):
    if policy in {"span-v2", "span-v3"}:
        for pattern, replacement in _V2_REQUEST_REWRITES:
            text = pattern.sub(replacement, text)
    if policy == "span-v3":
        text = re.sub(r"\b(bahar|güz|yaz|kış)\s+dönem\w*\b", r"\1", text)
    articles = list(_ARTICLE.finditer(text))
    paragraphs = list(_SUBDIVISION.finditer(text))
    clauses = list(_CLAUSE.finditer(text))
    if any(len(matches) > 1 for matches in (articles, paragraphs, clauses)):
        return None
    article = None
    if articles:
        prefix, number, ordinal = articles[0].groups()
        article = " ".join(filter(None, (prefix, number or _ordinal(ordinal))))
    body = _SUBDIVISION.sub(" ", _CLAUSE.sub(" ", _ARTICLE.sub(" ", text)))
    file_types = {_FORMAT[word] for word in tokens(body) if word in _FORMAT}
    if len(file_types) > 1:
        return None
    file_type = next(iter(file_types), None)
    work_days = bool(re.search(r"\b(?:mesai |iş |çalışma )gün", body))
    duration_unit = re.search(r"\bkaç\s+(?:(?:iş|takvim|çalışma)\s+)?(gün|hafta|ay|yıl|saat)\w*", body)
    value = None
    for name, marker in (
        ("reference", r"\b(?:hangi numaralı madde\w*|hangi madde\w*)\s+gönderme\b"),
        ("time", r"\b(?:başlangıç saati|saat kaçta|hangi saat\w*)\b"),
        ("date", r"\b(?:hangi yıl\w*|hangi tarih\w*|tarih(?:i)? nedir)\b"),
        ("weekday", r"\b(?:haftanın\s+)?hangi gün\w*\b"),
        ("duration", r"\b(?:kaç\s+(?:(?:iş|takvim|çalışma)\s+)?(?:gün|hafta|ay|yıl|saat)\w*|mesai günü|iş günü)\b"),
        ("calendar", r"\bne zaman\b"),
        ("color", r"\b(?:hangi renk\w*|rengi|renktir)\b"),
        ("location", r"\b(?:nerede|nereye|nereden)\b"),
        ("polarity", _YES_NO.pattern),
    ):
        pattern = re.compile(marker)
        if pattern.search(body):
            value = name
            body = pattern.sub(" ", body)
            break
    if value == "duration":
        body = re.sub(r"\b(?:açık|süre\w*|sınır\w*)\b", " ", body)
    if value == "polarity":
        body = re.sub(r"\b(?:sayılır|olarak kabul edilir)\s*$|\bsayılır(?=\s*\?)", " ", body)
    if policy in {"span-v2", "span-v3"}:
        body = re.sub(r"\buzun(?=(?:\s+[a-zçğıöşü]+){0,2}\s+fıkra\w*)", " ", body)
    paragraph_required = bool(re.search(r"\bfıkra\w*\b", body))
    body = re.sub(r"\bfıkra\w*\b", " ", body)
    body = re.sub(r"\b(?:örneğ\w*|hükmü\w*|hangi numaralı|yapar)\b", " ", body)
    if file_type in {"xlsx", "pdf", "docx"} or _TABLE_WORDS.search(body):
        if value is None and re.search(r"\bdeğer(?:i)?\b", body):
            value = "cell-value"
            body = re.sub(r"\bdeğer(?:i)?\b", " ", body)
        body = _TABLE_WORDS.sub(" ", body)
        if policy == "span-v3":
            body = re.sub(r"\b(?:belge|kayıt|kayd)\w*\b", " ", body)
    numbers = frozenset(_NUMBER.findall(body))
    body = _NUMBER.sub(" ", body)
    request_words = _REQUEST | (_V3_REQUEST if policy == "span-v3" else frozenset())
    terms = frozenset(set(tokens(body)) - request_words - _FORMAT.keys())
    return Request(terms, numbers, article, _ordinal(paragraphs[0][1]) if paragraphs else None,
                   clauses[0][1] if clauses else None, file_type, value,
                   bool(_NEGATIVE.search(text)), bool(_EXCEPTION.search(text)), work_days,
                   duration_unit[1] if duration_unit else None, paragraph_required)


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    text: str

    def as_dict(self):
        return {"source_span": [self.start, self.end], "text": self.text}


@dataclass(frozen=True, slots=True)
class Unit:
    span: Span
    scope: tuple[Span, ...]
    article: str | None
    paragraph: str | None
    clause: str | None
    section: str | None
    worksheet: str | None = None
    table: bool = False


def _slice(row, start, end):
    origin, stop = row["source_span"]
    return Span(start, end, row["text"][start - origin:end - origin]) if origin <= start < end <= stop else None


def _units(row):
    headings, paragraphs, introductions = {}, {}, {}
    tables = defaultdict(list)
    for loc in row["locations"]:
        start, end = loc["span"]
        origin, stop = row["source_span"]
        clipped = _slice(row, max(start, origin), min(end, stop))
        if not clipped:
            continue
        article = _lower(loc["article"]) if loc["article"] else None
        paragraph, clause = loc["paragraph"], loc["clause"]
        if loc["table_id"]:
            if not loc["header"] and start == clipped.start and end == clipped.end:
                tables[(loc["table_id"], loc["worksheet_name"], loc["row"], article, paragraph, clause)].append(clipped)
            continue
        if _HEADING.match(clipped.text):
            headings[article] = clipped
            continue
        if not article and loc["section"] == clipped.text:
            continue
        scope = tuple(span for span in (headings.get(article), paragraphs.get((article, paragraph)) if clause
                                        else introductions.get(article) if paragraph else None) if span)
        previous = None
        marker = _MARKER.match(clipped.text)
        body_start = marker.end() if marker else 0
        for index, match in enumerate(_SENTENCE.finditer(clipped.text, body_start)):
            # The first/last sentence of a clipped block may have lost a condition.
            if (index == 0 and clipped.start != start) or (match.end() == len(clipped.text) and clipped.end != end
                                                          and match[0][-1] not in ".!?"):
                continue
            span = _slice(row, clipped.start + match.start(), clipped.start + match.end())
            if not clause and paragraph and index == 0:
                paragraphs[article, paragraph] = span
                if paragraph == "1":
                    introductions.setdefault(article, span)
            if previous and _ANAPHORA.match(_lower(span.text)):
                span = _slice(row, previous.start, span.end)
            yield Unit(span, scope, article, paragraph, clause, loc["section"])
            previous = _slice(row, clipped.start + match.start(), clipped.start + match.end())
    for (_, worksheet, _, article, paragraph, clause), spans in tables.items():
        if len(spans) < 2:
            continue
        span = _slice(row, spans[0].start, spans[-1].end)
        if span.text == "\n".join(piece.text for piece in spans):
            yield Unit(span, (), article, paragraph, clause, None, worksheet, True)


def _value(kind, text, is_table):
    if kind == "polarity":
        return ("negative" if _NEGATIVE.search(text) else "affirmative",)
    if kind == "cell-value":
        return ("cell",) if is_table else ()
    pattern = {"reference": _REFERENCE, "time": _TIME, "date": _DATE, "weekday": _WEEKDAY,
               "duration": _DURATION, "color": _COLOR, "location": _LOCATION}.get(kind)
    if pattern:
        return tuple(match[0] for match in pattern.finditer(text))
    if kind == "calendar":
        return tuple(match[0] for pattern in (_DATE, _WEEKDAY, _MONTH, _TIME) for match in pattern.finditer(text))
    return ()


def _match(request, row, unit, policy):
    if any(required and required != value for required, value in (
        (request.article, unit.article), (request.paragraph, unit.paragraph), (request.clause, unit.clause),
        (request.file_type, row["document_type"]),
    )):
        return None
    if request.paragraph_required and unit.paragraph is None:
        return None
    text = _lower(unit.span.text)
    if _EXCEPTION.search(text) or (_NEGATIVE.search(text) and request.value != "polarity"):
        return None
    if not request.numbers <= set(_NUMBER.findall(text)):
        return None
    local = _vocabulary(text, policy)
    missing = _missing(request.terms, local, policy)
    if request.terms and missing == request.terms:
        return None
    scope = []
    for span in unit.scope:
        scoped = _missing(missing, _vocabulary(span.text, policy), policy)
        if scoped != missing:
            scope.append(span)
            missing = scoped
    if missing:
        metadata = " ".join(filter(None, (row["title"], unit.section, unit.worksheet)))
        missing = _missing(missing, _vocabulary(metadata, policy), policy)
    if missing:
        return None
    values = _value(request.value, text, unit.table)
    if request.value == "duration":
        if request.work_days:
            values = tuple(value for value in values if re.search(r"\b(?:iş|çalışma) gün", value))
        if request.duration_unit:
            values = tuple(value for value in values if re.search(r"\b" + request.duration_unit, value))
    if request.value and not values:
        return None
    if not request.terms and not (request.article and request.file_type and request.value):
        return None
    return unit.span, tuple(scope), tuple(sorted(set(values)))


@dataclass(frozen=True, slots=True)
class Assessment:
    spans: dict
    reason: str | None


def assess(query, selected, pool, *, article_filter=None, policy="span-v1"):
    """Require locally supported propositions. Never use retrieval scores as proof."""
    if policy not in {"span-v1", "span-v2", "span-v3"}:
        raise ValueError("Unknown evidence assessment policy")
    if query.institution:
        return Assessment({}, "INSTITUTION_NOT_SUPPORTED")
    whole = _request(query.normalized, policy)
    if whole is None:
        return Assessment({}, "AMBIGUOUS_REFERENCE")
    if whole.negative or query.contains_negation or whole.exception:
        return Assessment({}, "NEGATION_OR_EXCEPTION_REQUIRES_VALIDATION")
    parts = _COORDINATE.split(query.normalized)
    requests = [whole]
    if 1 < len(parts) <= 3 and _QUESTION_CUE.search(parts[-1]):
        coordinated = [_request(piece, policy) for piece in parts]
        if all(request and request.terms and not request.negative and not request.exception for request in coordinated):
            requests = [
                request if _QUESTION_CUE.search(piece) else replace(
                    request, value=whole.value, work_days=whole.work_days, duration_unit=whole.duration_unit,
                    article=request.article or whole.article, paragraph=request.paragraph or whole.paragraph,
                    clause=request.clause or whole.clause, file_type=request.file_type or whole.file_type)
                for piece, request in zip(parts, coordinated, strict=True)
            ]
    selected_ids = {row["chunk_id"] for row in selected}
    matches = [[] for _ in requests]
    for row in pool:
        for unit in _units(row):
            if article_filter and unit.article != _lower(article_filter):
                continue
            for request, results in zip(requests, matches, strict=True):
                match = _match(request, row, unit, policy)
                if match:
                    results.append((row["chunk_id"], *match))
    spans = {}
    for results in matches:
        if len({values for _, _, _, values in results if values}) > 1:
            return Assessment({}, "CONFLICTING_SOURCE_SPANS")
        witness = next((result for result in results if result[0] in selected_ids), None)
        if witness is None:
            return Assessment({}, "SOURCE_SPAN_SUPPORT_INCOMPLETE")
        key, span, scopes, _ = witness
        group = spans.setdefault(key, {})
        for item in (*scopes, span):
            group.setdefault((item.start, item.end), item)
    return Assessment({key: _merged_spans(group) for key, group in spans.items()}, None)


def _merged_spans(group):
    merged = []
    for _, span in sorted(group.items()):
        if merged and span.start <= merged[-1].end:
            previous = merged[-1]
            if span.end > previous.end:
                merged[-1] = Span(previous.start, span.end, previous.text + span.text[previous.end - span.start:])
        else:
            merged.append(span)
    return tuple(span.as_dict() for span in merged)
