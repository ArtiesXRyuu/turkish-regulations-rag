"""Conservative Turkish query analysis and opt-in append-only expansion."""

import re
from dataclasses import dataclass
from unicodedata import normalize

_CASE = str.maketrans("Iİ", "ıi")
_ARTICLE = re.compile(r"\b(?:(geçici|ek)\s+)?madde\s+(\d+(?:/[a-zçğıöşü]+)?)\b|\b(\d+)[’']?\s+(?:nci|ncı|inci|ıncı|uncu|üncü|ncu|ncü)\s+madde", re.UNICODE)
_PARAGRAPH = re.compile(r"\b(birinci|ikinci|üçüncü|dördüncü|\d+)\s*(?:[.]|(?:nci|ncı)\b)?\s+fıkra")
_CLAUSE = re.compile(r"\b([a-zçğıöşü])\s*(?:[)’.]|['’]n[ıiuü]n)?\s+bend")
_ALIASES = {
    "kaçırılan sınavın yerine yapılan oturum": "telafi sınavı",
    "kaçırılan sınavı telafi eden oturum": "telafi sınavı",
    "öidb": "öğrenci işleri daire başkanlığı",
    "intibak": "ders eşleştirme",
    "müracaat": "başvuru",
    "muafiyet": "ders muafiyeti",
    "ulaşımla": "ulaşım",
    "formla": "form",
    "yönergesi": "yönerge",
    "stajyerlerin": "staj",
    "gözlüklerine": "gözlük",
}
_NEGATIVE = re.compile(r"\b(?:değil\w*|yasak\w*|hayır|hariç|dışında|olma\w*|yapılma\w*|gerekme\w*|\w{3,}(?:amaz|emez|ılmaz|ilmez))\b")


@dataclass(frozen=True, slots=True)
class Query:
    original: str
    normalized: str
    expanded: str
    articles: tuple[str, ...]
    paragraphs: tuple[str, ...]
    clauses: tuple[str, ...]
    institution: str | None
    document_type_mention: str | None
    expansions: tuple[str, ...]
    contains_negation: bool


def analyze(original: str) -> Query:
    if not isinstance(original, str) or len(original) > 4000:
        raise ValueError("A query must be text of up to 4000 characters")
    cleaned = " ".join(normalize("NFKC", original).translate(_CASE).lower().split())
    articles = tuple(dict.fromkeys(" ".join(filter(None, (m[1], m[2] or m[3]))) for m in _ARTICLE.finditer(cleaned)))
    paragraphs = tuple(dict.fromkeys(m[1] for m in _PARAGRAPH.finditer(cleaned)))
    clauses = tuple(dict.fromkeys(m[1] for m in _CLAUSE.finditer(cleaned)))
    has_negation = bool(_NEGATIVE.search(cleaned))
    aliases = tuple(dict.fromkeys(value for key, value in _ALIASES.items()
                                  if re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", cleaned)
                                  and not re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", cleaned)
                                  )) if not has_negation else ()
    institution = "Kırıkkale University" if re.search(r"\bkırıkkale üniversitesi\b|\bkkü\b", cleaned) else None
    kind = re.search(r"\b(pdf|word|docx|excel|xlsx|yönetmelik|yönetmeliği|yönerge|yönergesi|senato kararı)\b", cleaned)
    mention = {"word": "docx", "excel": "xlsx", "yönergesi": "yönerge",
               "yönetmeliği": "yönetmelik"}.get(kind[1], kind[1]) if kind else None
    return Query(original, cleaned, " ".join((cleaned, *aliases)), articles, paragraphs, clauses,
                 institution, mention, aliases, has_negation)
