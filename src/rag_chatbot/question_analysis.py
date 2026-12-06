"""Unified Turkish linguistic question analysis and conservative multi-requirement decomposition.

Provides coherent question normalization, Turkish morphological stemming with
consonant alternation, interrogative-to-slot mapping, polite-frame stripping,
genuine yes/no polarity detection, and traceable multi-requirement decomposition.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from unicodedata import normalize

from .embeddings import tokens

_CASE = str.maketrans("Iİ", "ıi")

_ORDINALS = {
    "birinci": "1", "ikinci": "2", "üçüncü": "3", "dördüncü": "4", "beşinci": "5",
    "altıncı": "6", "yedinci": "7", "sekizinci": "8", "dokuzuncu": "9", "onuncu": "10",
}
_WORD_NUMBERS = {
    "bir": "1", "iki": "2", "üç": "3", "dört": "4", "beş": "5",
    "altı": "6", "yedi": "7", "sekiz": "8", "dokuz": "9", "on": "10",
    "on iki": "12", "on beş": "15", "yirmi": "20", "otuz": "30",
    "kırk": "40", "elli": "50", "altmış": "60", "doksan": "90", "yüz": "100",
}
_ORDINAL_RE = "(?:" + "|".join(_ORDINALS) + r"|\d+(?:\s*(?:nci|ncı|inci|ıncı|uncu|üncü|ncu|ncü))?)"
_ARTICLE = re.compile(
    rf"\b(?:(geçici|ek)\s+)?madde\s+(\d+(?:/[a-zçğıöşü]+)?)(?:['’][a-zçğıöşü]+)?"
    rf"|\b({_ORDINAL_RE})\s+madd(?:e|esi|esinde|esinin|eye|ede)\b"
)
_PARAGRAPH = re.compile(rf"\b({_ORDINAL_RE})\.?\s+fıkra\w*")
_CLAUSE = re.compile(r"\b([a-zçğıöşü]{1,3})\)?\s+bend\w*")
_NUMBER = re.compile(r"\b\d+(?:[-./:]\d+)*\b")
_FORMAT = {"pdf": "pdf", "word": "docx", "docx": "docx", "excel": "xlsx", "xlsx": "xlsx"}

# Polite Turkish request wrappers that end with mi/mı but are NOT yes/no polarity questions.
_POLITE_FRAME = re.compile(
    r"(?:,?\s*(?:birlikte\s+)?(?:belirtir|açıklar|söyler|bildirir|verir|paylaşır|yanıtlar|cevaplar)\s+"
    r"(?:misiniz|mısınız|musunuz|müsünüz|misin|mısın)"
    r"|,?\s*(?:birlikte\s+)?(?:öğrenebilir|sorabilir|alabilir)\s+(?:miyim|mıyım|miyiz|mıyız))\s*\??\s*$"
)
_INTERROGATIVE_SUFFIX = (
    r"(?:dır|dir|dur|dür|tır|tir|tur|tür|"
    r"sın|sin|sun|sün|sınız|siniz|sunuz|sünüz|"
    r"yım|yim|yum|yüm|yız|yiz|yuz|yüz|"
    r"ydı|ydi|ydu|ydü|ymış|ymiş|ymuş|ymüş)?"
)
_YES_NO_PARTICLE = re.compile(rf"\b(?:mı|mi|mu|mü){_INTERROGATIVE_SUFFIX}\b")
_ALTERNATIVE = re.compile(r"\b(?:yoksa|veyahut)\b")

_NEGATIVE_Q = re.compile(
    r"\b(?:değil\w*|yasak\w*|hayır|yapılmaz|verilmez|edilmez|açılmaz|eklenmez|sayılmaz|beklenmez|olmaz|"
    r"[a-zçğıöşü]{3,}(?:amaz|emez|ılmaz|ilmez|maz|mez)(?:\s+m[ıiuü]\w*)?)\b"
)
_EXCEPTION_CUE = re.compile(r"\b(?:hariç|dışında|istisna\w*|bile|rağmen)\b")
_CONDITION_CUE = re.compile(
    r"\b(?:yalnızca|sadece|halinde|hâlinde|durumunda|koşul\w*|şart\w*|eğer|ise|takdirde|"
    r"[a-zçğıöşü]{3,}(?:sa|se|rsa|rse|dığında|diğinde|duğunda|düğünde|tığında|tiğinde|ınca|ince|unca|ünce))\b"
)
_QUALIFIED_DAYS = re.compile(r"\b(iş|mesai|çalışma|takvim)\s+gün\w*")
_DURATION_CUE = re.compile(
    r"\b(?:kaç\s+(?:(?:iş|mesai|çalışma|takvim)\s+)?(gün|hafta|ay|yıl|saat)\w*|"
    r"ne\s+kadar\s+süre\w*|"
    r"(?:son\s+başvuru|inceleme|iade|teslim|bildirim|değerlendirme|başvuru|itiraz)\s+(?:süre\w*|pencere\w*|vade\w*)|"
    r"asgari\s+önel\w*|bağlayıcı\s+vade\w*|normal\s+önel\w*|"
    r"(?:süre\w*|vade\w*|önel\w*)\s+(?:nedir|ne\s+kadardır|kaç\s+\w+))\b"
)
_AMOUNT_CUE = re.compile(
    r"\b(?:kaç\s+(?:lira\w*|tl|puan\w*|kuruş\w*)|"
    r"ne\s+kadar\w*\s+mal\s+ol\w*|"
    r"(?:teminat|ücret|tutar|bedel|prim|pul\w*)\w*\s+(?:kaç|nedir|ne\s+kadar\w*)|"
    r"toplam\s+tutar\w*|hangi\s+kura\s+göre|döviz\s+kur\w*)\b"
)
_AUTHORITY_CUE = re.compile(
    r"\b(?:kim(?:e|i|in|den|dir)?|kimin\s+aracılığıyla|"
    r"hangi\s+(?:birim\w*|makam\w*|kurul\w*|komisyon\w*|ofis\w*|masa\w*|merci\w*|yetkili\w*|müdürlü\w*|kurum\w*)|"
    r"muhatab\w*|sorumlu\s+(?:birim\w*|kurul\w*|makam\w*|merci\w*|müdürlü\w*)|kayıt\s+sorumlu\w*|"
    r"ilan\s+birim\w*|onay\s+yetkili\w*|"
    r"(?:yetkili|onay|karar|denetim|başvuru|itiraz|görevli)\s+(?:onay\s+|karar\s+)?(?:makam\w*|merci\w*|birim\w*|kurul\w*|komisyon\w*)|"
    r"(?:makam\w*|merci\w*)\s+(?:hangisidir|kimdir|nedir))\b"
)
_DATE_TIME_CUE = re.compile(
    r"\b(?:ne\s+zaman|hangi\s+(?:yıl\w*|tarih\w*|saat\w*|gün\w*)|saat\s+kaçta|tarih(?:i)?\s+nedir)\b"
)
_LOCATION_CUE = re.compile(r"\b(?:nerede|nereye|nereden|hangi\s+hesab\w*|hangi\s+masa\w*)\b")
_PROCEDURE_CUE = re.compile(
    r"\b(?:ne\s+yapmalı\w*|nasıl\s+\w+|hangi\s+işlem\w*|ne\s+olur|ne\s+ile\s+\w+|"
    r"ne\s+vermeli\w*|ne\s+kabul\s+edilir|hangisi\s+korunur|belgesi\s+nedir|ne\s+gerekir)\b"
)
_MODALITIES = {
    "required": re.compile(r"\b(?:zorunlu\w*|mecburi\w*|gerekir|gereklidir|gerekli|vermelidir|yapmalıdır|şarttır)\b"),
    "optional": re.compile(r"\b(?:isteğe\s+bağlı\w*|ihtiyari\w*)\b"),
    "prohibited": re.compile(r"\b(?:yasak\w*|izin\s+verilmez|yapılamaz|kullanılamaz|açılmaz|verilmez|sayılmaz)\b"),
    "permitted": re.compile(r"\b(?:serbest\w*|izin\s+verilir|yapılabilir|kullanılabilir|verebilir|edilebilir|uzatılabilir|değiştirebilir)\b"),
}

# Interrogatives and question-framing words represented as slots, never required literally in evidence.
_SLOT_AND_FRAME_WORDS = frozenset(
    "kim kime kimi kimin kimden kimdir hangi hangisi hangisidir hangileri hangileridir ne nedir neler nelerdir "
    "kaç nasıl neden niçin nerede nereye nereden zaman kadar "
    "mı mi mu mü mıdır midir mudur müdür misiniz mısınız miyim mıyım mısın misin "
    "birim birime birimi birimine birimden ofis ofise ofisi kurul kurula kurulu "
    "komisyon komisyonu makam makama masa masadan masaya muhatap muhatabı "
    "sorumlu sorumlusu sorumlusunu yetkili yetkilisi "
    "belirt belirtir açıkla açıklar söyle söyler öğren öğrenebilir bildir bildirir "
    "birlikte acaba göre uyarınca ilişkin ilgili olarak için bir bu şu o "
    "ve ile veya ya da ayrıca ise de da ki mıdır "
    "kişi öğrenci aday kurum okul süreç içinde yüzünden dolayı "
    "yapmalı yapmalıdır yapılır yapılan yapar eder edilir olur olunur "
    "alır alınır verir verilir vermelidir geçer geçirir ister istenir "
    "gider gideceği gideceğini bulunur bulunsa gerek gerekir gereken gerekli "
    "kurgusal metne metin belge belgesi dosya dosyaya "
    "gün günü günleri günde gününde hafta haftada ay yıl saat "
    "kabul sayılır doğurur beklemeliyim beklenir ilerler "
    "görevi görevli şekli şekilde kesin olarak".split()
)

# Productive Turkish inflectional/derivational suffixes (longest first).
_TURKISH_SUFFIXES = tuple(sorted(set(
    "sındakilerin sindekilerin larındaki lerindeki larının lerinin larına lerine lerini larını "
    "sındaki sindeki undaki ündeki ındaki indeki sının sinin sunun sünün sından sinden sundan sünden "
    "sında sinde sunda sünde ların lerin ları leri larda lerde lardan lerden "
    "dığında diğinde duğunda düğünde tığında tiğinde tuğunda tüğünde "
    "ladığını lediğini dığını diğini duğunu düğünü tığını tiğini "
    "acağını eceğini yacağını yeceğini acağı eceği "
    "abilecek ebilecek yabilecek yebilecek abilir ebilir yabilir yebilir "
    "ılması ilmesi ulması ülmesi ılacak ilecek ılmaz ilmez ulmaz ülmez "
    "madan meden mayan meyen mamış memiş mazsa mezse "
    "ındaki indeki undaki ündeki daki deki taki teki "
    "ından inden undan ünden ının inin unun ünün nın nin nun nün "
    "ını ini unu ünü ına ine una üne ısını isini ıyla iyle uyla üyle yla yle "
    "dan den tan ten da de ta te dır dir dur dür tır tir tur tür "
    "lık lik luk lük cı ci cu cü çı çi çu çü "
    "la le lı li lu lü ca ce lar ler sı si su sü ın in un ün ı i u ü a e ya ye".split()
), key=len, reverse=True))

_VOWEL_DROP_AND_SOFTENING = {
    "kayd": "kayıt", "kaydı": "kayıt", "kayda": "kayıt",
    "hükm": "hüküm", "metn": "metin", "vakt": "vakit",
    "izn": "izin", "ism": "isim", "akd": "akit", "şehr": "şehir",
    "hakk": "hak", "sürer": "süre",
    "günlüğ": "günlük", "kapağ": "kapak", "tutanağ": "tutanak", "reng": "renk",
    "okunabilirliğ": "okunabilirlik", "muhatab": "muhatap", "kitab": "kitap",
    "hesab": "hesap", "cevab": "cevap", "sonuc": "sonuç", "sürec": "süreç",
    "arac": "araç", "amac": "amaç", "imzaladığ": "imzala", "onayladığ": "onayla",
    "kaçırılan": "kaçır", "kaçırdığ": "kaçır",
}

# Conservative closed administrative equivalences (never erase numbers, units, authorities, or negation).
_ADMIN_EQUIVALENTS: tuple[frozenset[str], ...] = (
    frozenset({"başvur", "başvuru", "müracaat", "dilekçe", "istek", "talep"}),
    frozenset({"çevrimiçi", "çevrim", "internet", "online", "sistem"}),
    frozenset({"iş", "mesai", "çalışma"}),
    frozenset({"takvim", "calendar"}),
    frozenset({"süre", "sınır", "vade", "önel", "pencere"}),
    frozenset({"evrak", "belge", "doküman", "yazı", "form", "tutanak"}),
    frozenset({"sil", "bırak", "çekil", "iptal"}),
    frozenset({"yakın", "temsilci", "vekil"}),
    frozenset({"ara", "dondur", "askı"}),
    frozenset({"hastane", "yatarak", "tedavi", "sağlık"}),
    frozenset({"kredi", "akts", "yük"}),
    frozenset({"yıpran", "hasar", "hasarlı", "okunamaz", "bozuk"}),
    frozenset({"telafi", "mazeret"}),
    frozenset({"eşdeğer", "denklik", "eşleştir", "intibak"}),
    frozenset({"ilan", "duyuru", "bildirim"}),
    frozenset({"mezuniyet", "bitirme"}),
    frozenset({"duyuru", "sonuç"}),
    frozenset({"ekran", "pano"}),
    frozenset({"kurul", "heyet", "komisyon"}),
    frozenset({"toplan", "toplantı"}),
    frozenset({"giriş", "kapı"}),
    frozenset({"işlem", "adım"}),
    frozenset({"yok", "devamsız", "devamsızlık", "eksik"}),
    frozenset({"düzelt", "itiraz"}),
    frozenset({"ödeme", "burs", "ödemesi"}),
    frozenset({"önceki", "eski", "geldiği"}),
    frozenset({"kanıtla", "belgele", "göster"}),
    frozenset({"imza", "imzalı", "onay", "onaylı"}),
    frozenset({"sakla", "arşiv"}),
    frozenset({"bak", "incele"}),
    frozenset({"vazgeç", "geri"}),
)

# Instrumental / non-coordinating uses of "ile" that must NOT be split.
_NON_SPLIT_ILE = re.compile(
    r"\b(?:ne|belge|dilekçe|form|imza|rapor|yazı|görevi|görev|yetki|onay|karar|kredi|yöntem|araç)\w*\s+ile\b"
    r"|\bile\s+(?:kanıtla\w*|belgele\w*|devam\w*|başvur\w*|yapıl\w*|veril\w*|alın\w*|öden\w*|ilgili)\b"
)
_COMPARISON_NO_SPLIT = re.compile(r"\barasında\s+hangisi\b|\bhangisi\s+korunur\b")


def normalize_turkish(text: str) -> str:
    return " ".join(normalize("NFKC", text).translate(_CASE).lower().split())


def _apply_softening(stem: str) -> set[str]:
    out = {stem}
    if stem in _VOWEL_DROP_AND_SOFTENING:
        out.add(_VOWEL_DROP_AND_SOFTENING[stem])
    if len(stem) >= 4:
        if stem.endswith("ğ"):
            out.add(stem[:-1] + "k")
        elif stem.endswith("b"):
            out.add(stem[:-1] + "p")
        elif stem.endswith("c"):
            out.add(stem[:-1] + "ç")
        elif stem.endswith("d") and not stem.endswith(("nd", "rd")):
            out.add(stem[:-1] + "t")
    return out


def turkish_stems(word: str, *, include_equivalents: bool = True) -> frozenset[str]:
    """Return normalized Turkish stems handling productive suffixes and consonant alternation."""
    w = normalize_turkish(word)
    if not w:
        return frozenset()
    stems: set[str] = set(_apply_softening(w))
    frontier = {w}
    for _ in range(2):
        next_frontier: set[str] = set()
        for token in frontier:
            for suffix in _TURKISH_SUFFIXES:
                if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                    cand = token[: -len(suffix)]
                    if len(cand) >= 4 or suffix not in {"a", "e", "ı", "i", "u", "ü"}:
                        if cand not in stems:
                            for alt in _apply_softening(cand):
                                if alt not in stems:
                                    stems.add(alt)
                                    next_frontier.add(alt)
        frontier = next_frontier
        if not frontier:
            break
    if include_equivalents:
        expanded = set(stems)
        for group in _ADMIN_EQUIVALENTS:
            if stems & group:
                expanded |= group
        stems = expanded
    return frozenset(stems)


def text_stems(text: str, *, include_equivalents: bool = True) -> frozenset[str]:
    all_s: set[str] = set()
    for tok in tokens(normalize_turkish(text)):
        all_s |= turkish_stems(tok, include_equivalents=include_equivalents)
    return frozenset(all_s)


def extract_numbers(text: str) -> frozenset[str]:
    norm = normalize_turkish(text)
    # Exclude article/paragraph structural references (e.g., "1 inci madde", "(1)") from factual quantities
    cleaned = _ARTICLE.sub(" ", _PARAGRAPH.sub(" ", re.sub(r"\(\d+\)|çizelge\s+satırı\s+\d+", " ", norm)))
    found = set(_NUMBER.findall(cleaned))
    for word, digit in _WORD_NUMBERS.items():
        if re.search(rf"\b{re.escape(word)}\b", cleaned):
            # Avoid treating indefinite article "bir" as numeric constraint unless paired with time/currency unit
            if word == "bir" and not re.search(r"\bbir\s+(?:(?:iş|takvim|çalışma)\s+)?(?:gün|hafta|ay|yıl|saat|lira)\w*", cleaned):
                continue
            # Avoid treating meta-enumeration phrases ("iki belge hangileridir", "iki aktif belgede", "üç koşul nelerdir") as literal numbers
            if re.search(rf"\b{re.escape(word)}\s+(?:aktif\s+|farklı\s+)?(?:belge|şart|koşul|kural|durum|kaynak|öge|unsur|husus)\w*\b", cleaned):
                continue
            found.add(digit)
    return frozenset(found)


def _ordinal_value(raw: str) -> str:
    first = raw.rstrip(".").split()[0]
    m = re.match(r"(\d+)", first)
    return m.group(1) if m else _ORDINALS.get(first, first)


_TEMPERATURE_CUE = re.compile(r"\b(?:kaç\s+derece\w*|sıcaklı[kğ]\w*|°\s*c|derece\s+sıcaklı\w*)\b")
_PERCENT_CUE = re.compile(r"\b(?:yüzde\s+kaç\w*|%\s*kaç|oranı\w*\s+(?:en\s+(?:az|fazla)\s+)?(?:yüzde|kaç|nedir))\b")
_FREQUENCY_CUE = re.compile(r"\b(?:hangi\s+sıklık\w*|ne\s+sıklık\w*|kaç\s+(?:kez|defa|sefer)|periyo[dt]\w*\s+(?:nedir|ne\s+kadardır))\b")
_COUNT_CUE = re.compile(r"\b(?:kaç\s+(?:üye|kişi|seans|kredi|akts|ders|belge|adet|oturum|yarıyıl|dönem)\w*|toplantı\s+nisab\w*|asgari\s+(?:üye|kurucu)\w*)\b")
_CLAUSE_INTERROGATIVE_RE = re.compile(
    r"\b(?:kaç|hangi\w*|kim(?:e|i|in|den|dir)?|nerede|nereye|nereden|nedir|nelerdir|nasıl|"
    r"ne\s+(?:zaman|kadar\w*|sıklık\w*|yapmalı\w*|olur|gerek\w*|vermeli\w*|kabul|ile))\b"
)
_FINITE_REG_VERB_RE = re.compile(
    r"\b(?:gerekir|gereklidir|zorunludur|şarttır|yapılır|yapılmalıdır|verilir|verilmelidir|"
    r"bildirilir|bildirilmelidir|teslim\s+edilir|teslim\s+etmelidir|onaylanır|kesilir|uygulanır|"
    r"alınır|ödenir|ödemelidir|edilir|aktarılır|sağlanır|gönderilir|sunulur|başvurmalıdır|eklenmelidir|"
    r"eklemesi\s+zorunludur|olabilir|olmalı\w*|mal\s+olur|geçer|sürer|denenir|istenir|saklanır|"
    r"tutulur|muhafaza\s+edilir|değerlendirilir|işlenmelidir|iptal\s+edilir)\b"
)
_NAMED_ENTITY_ORIG_RE = re.compile(
    r"\b(?:[A-ZÇĞİÖŞÜ][a-zçğıöşü]+(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+){1,5})\s+"
    r"(?:Kurulu\w*|Komisyonu\w*|Daire\s+Başkanlığ\w*|Müdürlüğ\w*|Dekanlığ\w*|Rektörlüğ\w*|"
    r"Ofisi\w*|Birim\w*|Merkezi\w*|Koordinatörlüğ\w*|Enstitüsü\w*|Bürosu\w*|Amirliğ\w*|Başkanlığ\w*)\b"
)
_LOW_SPEC_ADMIN_STEMS = frozenset(
    "kurgusal test belge form çizelge metin yönerge yönetmelik esas karar "
    "madde fıkra bent kurum okul üniversite kampüs dönem yarıyıl süre gün iş takvim "
    "öğrenci aday kişi kullanıcı başvuru talep istek dilekçe bildirim onay izin "
    "kural şart koşul işlem süreç uygulama sistem hizmet ücret bedel tutar oran kart "
    "birim kurul komisyon ofis daire başkanlık müdürlük yetkili sorumlu yazılı "
    "içinde önce sonra en az fazla geç erken toplam asgari azami".split()
)


def _extract_named_entities(original: str) -> tuple[str, ...]:
    found: list[str] = []
    for m in _NAMED_ENTITY_ORIG_RE.finditer(original):
        ent = " ".join(m.group(0).split())
        if ent not in found:
            found.append(ent)
    return tuple(found)


def _infer_expected_unit(clause_text: str, day_kind: str | None, duration_unit: str | None) -> str | None:
    if _TEMPERATURE_CUE.search(clause_text):
        return "celsius"
    if _PERCENT_CUE.search(clause_text):
        return "percent"
    if _FREQUENCY_CUE.search(clause_text):
        return "frequency"
    if day_kind == "working":
        return "working_days"
    if day_kind == "calendar":
        return "calendar_days"
    if duration_unit:
        return {"gün": "days", "saat": "hours", "hafta": "weeks", "ay": "months", "yıl": "years"}.get(duration_unit, duration_unit)
    if _AMOUNT_CUE.search(clause_text):
        if re.search(r"\bpuan\w*\b", clause_text):
            return "score"
        return "currency"
    if _COUNT_CUE.search(clause_text):
        if re.search(r"\b(?:kredi|akts)\b", clause_text):
            return "credits"
        return "count"
    return None


def _classify_requested_attribute(clause_text: str, answer_type: str, is_yes_no: bool) -> str:
    if is_yes_no:
        return "polarity"
    if _TEMPERATURE_CUE.search(clause_text):
        return "temperature"
    if _PERCENT_CUE.search(clause_text):
        return "percentage"
    if _FREQUENCY_CUE.search(clause_text):
        return "frequency"
    if _COUNT_CUE.search(clause_text):
        return "count"
    return answer_type


def _high_specificity_terms(content_terms: frozenset[str]) -> frozenset[str]:
    out = set()
    for term in content_terms:
        stems = turkish_stems(term, include_equivalents=False)
        if not (stems & _LOW_SPEC_ADMIN_STEMS):
            out.add(term)
    return frozenset(out)


@dataclass(frozen=True, slots=True)
class InformationRequirement:
    requirement_id: int
    text: str
    source_span: tuple[int, int]
    answer_type: str
    is_yes_no: bool
    polarity_negated_question: bool
    requested_authority_cue: bool
    day_kind: str | None
    duration_unit: str | None
    requested_modality: str | None
    numbers: frozenset[str]
    article: str | None
    paragraph: str | None
    clause: str | None
    file_type: str | None
    has_condition_cue: bool
    has_exception_cue: bool
    has_negation: bool
    content_terms: frozenset[str]
    stems: frozenset[str]
    inherited_topic_terms: frozenset[str]
    requested_attribute: str = "general_rule"
    expected_unit: str | None = None
    named_entities: tuple[str, ...] = ()
    high_specificity_terms: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class QuestionAnalysis:
    original: str
    normalized: str
    stripped_polite: str
    had_polite_frame: bool
    is_yes_no: bool
    institution: str | None
    contains_negation: bool
    contains_exception: bool
    contains_condition: bool
    is_multi_requirement: bool
    decomposition_uncertain: bool
    requirements: tuple[InformationRequirement, ...]


def _classify_answer_type(clause_text: str, is_yes_no: bool) -> str:
    if is_yes_no:
        return "polarity"
    if _DURATION_CUE.search(clause_text):
        return "duration"
    if _AMOUNT_CUE.search(clause_text):
        return "amount"
    if _AUTHORITY_CUE.search(clause_text):
        return "authority"
    if _DATE_TIME_CUE.search(clause_text):
        return "date_time"
    if _LOCATION_CUE.search(clause_text):
        return "location_channel"
    if _PROCEDURE_CUE.search(clause_text):
        return "procedure_action"
    return "general_rule"


def _extract_content_terms(clause_text: str) -> frozenset[str]:
    body = _ARTICLE.sub(" ", _PARAGRAPH.sub(" ", _CLAUSE.sub(" ", clause_text)))
    body = _NUMBER.sub(" ", body)
    raw_tokens = tokens(body)
    terms = {
        tok for tok in raw_tokens
        if len(tok) >= 2 and tok not in _SLOT_AND_FRAME_WORDS and tok not in _FORMAT
    }
    return frozenset(terms)


_COPULA_END_RE = re.compile(r"\b[a-zçğıöşü]{3,}(?:dır|dir|dur|dür|tır|tir|tur|tür)\b")


def _split_clauses_conservatively(stripped: str) -> tuple[list[tuple[str, tuple[int, int]]], bool]:
    """Decompose coordinated multi-part Turkish questions using sentence, interrogative, and finite-predicate boundaries."""
    if _COMPARISON_NO_SPLIT.search(stripped) or _ALTERNATIVE.search(stripped):
        return [(stripped, (0, len(stripped)))], False

    # 1. Explicit consecutive independent questions separated by '?' (e.g. "Ücret ne kadardır? İşlem kaç iş günü sürer?")
    qmark_matches = list(re.finditer(r"\?\s+(?=[a-zçğıöşü0-9])", stripped))
    if 1 <= len(qmark_matches) <= 2:
        sent_pieces: list[tuple[str, tuple[int, int]]] = []
        cursor = 0
        for m in qmark_matches:
            seg = stripped[cursor : m.start()].strip(" ,;?")
            if seg:
                sent_pieces.append((seg, (cursor, m.start())))
            cursor = m.end()
        tail = stripped[cursor:].strip(" ,;?")
        if tail:
            sent_pieces.append((tail, (cursor, len(stripped))))
        if (
            len(sent_pieces) >= 2
            and len({p[0] for p in sent_pieces}) == len(sent_pieces)
            and all(
                len(_extract_content_terms(seg)) >= 2
                and bool(_CLAUSE_INTERROGATIVE_RE.search(seg) or _YES_NO_PARTICLE.search(seg))
                for seg, _ in sent_pieces
            )
        ):
            return sent_pieces, False

    split_matches: list[re.Match[str]] = []
    for m in re.finditer(r";\s*|,\s*ayrıca\s+|\s+(?:ve|ayrıca)\s+", stripped):
        split_matches.append(m)

    if not split_matches and re.search(r"\b(?:nedir|nelerdir|hangileridir)\b", stripped) and not _NON_SPLIT_ILE.search(stripped):
        for m in re.finditer(r"\s+ile\s+", stripped):
            split_matches.append(m)

    if not split_matches:
        return [(stripped, (0, len(stripped)))], False

    valid_splits: list[re.Match[str]] = []
    for m in split_matches:
        left = stripped[: m.start()].strip(" ,;?")
        right = stripped[m.end() :].strip(" ,;?")
        left_terms = _extract_content_terms(left)
        right_terms = _extract_content_terms(right)
        if len(left_terms) < 2 or len(right_terms) < 2:
            continue

        left_has_wh = bool(_CLAUSE_INTERROGATIVE_RE.search(left))
        right_has_wh = bool(_CLAUSE_INTERROGATIVE_RE.search(right))
        left_has_verb = bool(_FINITE_REG_VERB_RE.search(left))
        right_has_verb = bool(_FINITE_REG_VERB_RE.search(right))
        left_has_copula = bool(_COPULA_END_RE.search(left))

        has_shared_pred = bool(re.search(r"\b(?:nedir|nelerdir|hangileridir)\s*\??$", right))
        left_has_cue = bool(
            left_has_wh
            or _AUTHORITY_CUE.search(left) or _DURATION_CUE.search(left) or _AMOUNT_CUE.search(left)
            or _DATE_TIME_CUE.search(left) or _LOCATION_CUE.search(left) or _PROCEDURE_CUE.search(left)
            or _TEMPERATURE_CUE.search(left) or _PERCENT_CUE.search(left) or _FREQUENCY_CUE.search(left) or _COUNT_CUE.search(left)
            or re.search(r"\b(?:bildirmeli|onayladığ\w*|imzaladığ\w*|gideceğ\w*|sorumlu\w*|muhatab\w*|birim\w*)\b", left)
        )
        right_has_cue = bool(
            right_has_wh
            or _AUTHORITY_CUE.search(right) or _DURATION_CUE.search(right) or _AMOUNT_CUE.search(right)
            or _DATE_TIME_CUE.search(right) or _LOCATION_CUE.search(right) or _PROCEDURE_CUE.search(right)
            or _TEMPERATURE_CUE.search(right) or _PERCENT_CUE.search(right) or _FREQUENCY_CUE.search(right) or _COUNT_CUE.search(right)
            or re.search(r"\b(?:süre\w*|önel\w*|pencere\w*|vade\w*|kaç|ne\s+kadar\w*|kim\w*|hangi\w*)\b", right)
        )

        # Protect single coordinated NP sharing one single final interrogative (e.g. "X oranı ve Y oranı yüzde kaç olabilir?")
        if not left_has_wh and not left_has_verb:
            if not (has_shared_pred and left_has_cue and len(right_terms) >= 3):
                continue

        # Protect single-predicate coordinated interrogative modifiers (e.g. "X ne kadar arayla ve kaç dakika boyunca çalıştırılarak denenir?")
        if left_has_wh and not left_has_verb and not left_has_copula and right_has_verb and not has_shared_pred:
            continue

        # Accept split when:
        # (a) both clauses independently carry interrogatives, OR
        # (b) left has a finite predicate + cue and right has an interrogative/cue, OR
        # (c) both have explicit slot cues (including shared final nedir/nelerdir with distinct attributes)
        if (left_has_wh and right_has_wh) or (left_has_verb and right_has_wh) or (left_has_cue and right_has_cue and (left_has_wh or left_has_verb or has_shared_pred)):
            valid_splits.append(m)

    if not valid_splits or len(valid_splits) > 2:
        return [(stripped, (0, len(stripped)))], bool(split_matches and len(valid_splits) > 2)

    pieces: list[tuple[str, tuple[int, int]]] = []
    cursor = 0
    for m in valid_splits:
        seg = stripped[cursor : m.start()].strip(" ,;?")
        if seg:
            pieces.append((seg, (cursor, m.start())))
        cursor = m.end()
    tail = stripped[cursor:].strip(" ,;?")
    if tail:
        pieces.append((tail, (cursor, len(stripped))))

    if len(pieces) < 2 or len({p[0] for p in pieces}) != len(pieces):
        return [(stripped, (0, len(stripped)))], True
    return pieces, False


def _build_requirement(
    req_id: int,
    clause_text: str,
    span: tuple[int, int],
    *,
    is_yes_no: bool,
    inherited_topic_terms: frozenset[str],
    named_entities: tuple[str, ...] = (),
) -> InformationRequirement:
    articles = list(_ARTICLE.finditer(clause_text))
    paragraphs = list(_PARAGRAPH.finditer(clause_text))
    clauses = list(_CLAUSE.finditer(clause_text))
    article = None
    if len(articles) == 1:
        prefix, num, ordinal = articles[0].groups()
        article = " ".join(filter(None, (prefix, num or _ordinal_value(ordinal))))
    paragraph = _ordinal_value(paragraphs[0].group(1)) if len(paragraphs) == 1 else None
    clause = clauses[0].group(1) if len(clauses) == 1 else None
    ftypes = {_FORMAT[tok] for tok in tokens(clause_text) if tok in _FORMAT}
    file_type = next(iter(ftypes)) if len(ftypes) == 1 else None

    day_match = _QUALIFIED_DAYS.search(clause_text)
    day_kind = ("calendar" if day_match.group(1) == "takvim" else "working") if day_match else None
    dur_match = re.search(r"\bkaç\s+(?:(?:iş|mesai|çalışma|takvim)\s+)?(gün|hafta|ay|yıl|saat)\w*", clause_text)
    duration_unit = dur_match.group(1) if dur_match else ("gün" if day_match else None)

    modality = None
    for mod_name in ("prohibited", "required", "permitted", "optional"):
        if _MODALITIES[mod_name].search(clause_text):
            modality = mod_name
            break

    has_neg = bool(_NEGATIVE_Q.search(clause_text))
    has_exc = bool(_EXCEPTION_CUE.search(clause_text))
    has_cond = bool(_CONDITION_CUE.search(clause_text))
    ans_type = _classify_answer_type(clause_text, is_yes_no)
    req_attr = _classify_requested_attribute(clause_text, ans_type, is_yes_no)
    exp_unit = _infer_expected_unit(clause_text, day_kind, duration_unit)
    content_terms = _extract_content_terms(clause_text)
    high_spec = _high_specificity_terms(content_terms)
    stems_set: set[str] = set()
    for term in content_terms:
        stems_set |= turkish_stems(term, include_equivalents=True)

    # Filter named entities relevant to this clause
    clause_entities = tuple(
        ent for ent in named_entities if normalize_turkish(ent) in clause_text
    )

    # Only mark polarity_negated_question True when the INTERROGATED PREDICATE itself is negated
    # (e.g. "... gerekmez mi?", "... yapılmaz mı?", "... yasak değil midir?"), NOT when an earlier
    # noun phrase happens to contain the word "yasak" ("yasak kuralının istisnası mıdır?"!).
    negated_pred_q = bool(
        is_yes_no
        and re.search(
            rf"\b(?:değil|gerekmez|yapılmaz|verilmez|edilmez|açılmaz|eklenmez|sayılmaz|olmaz|"
            rf"[a-zçğıöşü]{{3,}}(?:amaz|emez|ılmaz|ilmez|maz|mez))\s+(?:mı|mi|mu|mü){_INTERROGATIVE_SUFFIX}\b",
            clause_text,
        )
    )

    return InformationRequirement(
        requirement_id=req_id,
        text=clause_text,
        source_span=span,
        answer_type=ans_type,
        is_yes_no=is_yes_no,
        polarity_negated_question=negated_pred_q,
        requested_authority_cue=bool(_AUTHORITY_CUE.search(clause_text)),
        day_kind=day_kind,
        duration_unit=duration_unit,
        requested_modality=modality,
        numbers=extract_numbers(clause_text),
        article=article,
        paragraph=paragraph,
        clause=clause,
        file_type=file_type,
        has_condition_cue=has_cond,
        has_exception_cue=has_exc,
        has_negation=has_neg,
        content_terms=content_terms,
        stems=frozenset(stems_set),
        inherited_topic_terms=inherited_topic_terms,
        requested_attribute=req_attr,
        expected_unit=exp_unit,
        named_entities=clause_entities,
        high_specificity_terms=high_spec,
    )


_WH_INTERROGATIVE = re.compile(
    r"\b(?:kim(?:e|i|in|den|dir)?|hangi\w*|nedir|nelerdir|kaç|nerede|nereye|nereden|"
    r"nasıl|neden|niçin|ne\s+(?:zaman|kadar\w*|yapmalı\w*|olur|ile|vermeli\w*|kabul|gerek\w*))\b"
)


def analyze_question(original: str) -> QuestionAnalysis:
    """Analyze a Turkish regulatory question into explicit typed information requirements."""
    if not isinstance(original, str) or not original.strip() or len(original) > 4000:
        raise ValueError("Question must be non-empty text of up to 4000 characters")
    named_entities = _extract_named_entities(original)
    norm = normalize_turkish(original)
    polite_m = _POLITE_FRAME.search(norm)
    had_polite = polite_m is not None
    stripped = norm[: polite_m.start()].strip() if polite_m else norm
    if not stripped:
        stripped = norm

    institution = "Kırıkkale University" if re.search(r"\bkırıkkale üniversitesi\b|\bkkü\b", norm) else None

    is_yes_no = bool(
        _YES_NO_PARTICLE.search(stripped)
        and not _ALTERNATIVE.search(stripped)
        and not _WH_INTERROGATIVE.search(stripped)
    )

    pieces, uncertain = _split_clauses_conservatively(stripped)
    lead_terms = _extract_content_terms(pieces[0][0])
    lead_high_spec = _high_specificity_terms(lead_terms)
    ordered_lead = [tok for tok in tokens(pieces[0][0]) if tok in lead_high_spec][:6]
    if not ordered_lead:
        ordered_lead = [tok for tok in tokens(pieces[0][0]) if tok in lead_terms][:4]
    inherited_head = frozenset(ordered_lead)

    reqs = tuple(
        _build_requirement(
            idx,
            clause_text,
            span,
            is_yes_no=(is_yes_no and len(pieces) == 1),
            inherited_topic_terms=(frozenset() if idx == 1 else inherited_head),
            named_entities=named_entities,
        )
        for idx, (clause_text, span) in enumerate(pieces, 1)
    )
    return QuestionAnalysis(
        original=original,
        normalized=norm,
        stripped_polite=stripped,
        had_polite_frame=had_polite,
        is_yes_no=(is_yes_no and len(reqs) == 1),
        institution=institution,
        contains_negation=any(r.has_negation for r in reqs),
        contains_exception=any(r.has_exception_cue for r in reqs),
        contains_condition=any(r.has_condition_cue for r in reqs),
        is_multi_requirement=(len(reqs) > 1),
        decomposition_uncertain=uncertain,
        requirements=reqs,
    )
