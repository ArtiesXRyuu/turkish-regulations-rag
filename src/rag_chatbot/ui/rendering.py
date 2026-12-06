"""Turkish presentation derived only from validated application data."""

from html import escape
import re

from ..acquisition import normalize_url
from ..indexing_corpus import HOSTS

UNKNOWN = "Belirtilmemiş"
STATUSES = {
    "ANSWERED": "Doğrulanmış yanıt", "PARTIALLY_ANSWERED": "Kısmi yanıt",
    "INSUFFICIENT_EVIDENCE": "Yeterli kaynak bulunamadı", "CONFLICTING_EVIDENCE": "Çelişkili kaynaklar",
    "INELIGIBLE_SOURCE": "Uygun kaynak bulunamadı", "UNCERTAIN_EFFECTIVE_STATUS": "Yürürlük durumu doğrulanamadı",
    "AMBIGUOUS_QUESTION": "Soru netleştirilmeli", "MODEL_UNAVAILABLE": "Yerel model hazır değil",
    "INVALID_MODEL_OUTPUT": "Model çıktısı doğrulanamadı", "TIMEOUT": "İşlem zaman aşımına uğradı",
    "INTERNAL_ERROR": "İşlem tamamlanamadı", "DISABLED": "Yanıt üretimi devre dışı",
    "CONTEXT_BUDGET": "Soru kapsamı çok geniş", "INVALID_INPUT": "Soru geçersiz",
}
MODES = {
    "LOCAL_PRETRAINED": "Yerel yapay zekâ modeli",
    "DETERMINISTIC_EXTRACTIVE": "Deterministik çıkarımsal araştırma profili (LLM kullanılmıyor)",
    "TEST_DOUBLE": "Test modu — gerçek LLM kullanılmıyor",
    "DISABLED": "Yanıt üretimi devre dışı",
}
EFFECTIVE = {"ACTIVE": "Yürürlükte", "UNKNOWN": "Yürürlük durumu doğrulanamadı"}
STATES = {"READY": "Sistem hazır", "MODEL_UNAVAILABLE": "Model hazır değil", "INDEX_UNAVAILABLE": "İndeks hazır değil",
          "DEGRADED": "Yeniden başlatma gerekiyor", "DISABLED": "Yanıt üretimi devre dışı",
          "STOPPING": "Sistem kapanıyor", "STOPPED": "Sistem kapalı", "LOADING": "Sistem yükleniyor"}
_ID = re.compile(r"[ES][1-9][0-9]?")
_UNSAFE_URL = re.compile(r"[\\\x00-\x20\x7f]|%(?![a-f0-9]{2})|%(?:0[0-9a-f]|1[0-9a-f]|7f|25|2f|5c)", re.I)


def safe_source_url(value, *, synthetic):
    if synthetic or not isinstance(value, str) or not value or _UNSAFE_URL.search(value):
        return None
    try:
        normalized = normalize_url(value, HOSTS)
    except (ValueError, TypeError):
        return None
    return normalized if normalized == value and "?" not in value and "#" not in value else None


def _text(value, *, limit=400):
    return escape(str(value)[:limit]) if value is not None and value != "" else UNKNOWN


def _details(entries):
    return "<dl>" + "".join(f"<div><dt>{label}</dt><dd>{_text(value)}</dd></div>" for label, value in entries) + "</dl>"


def _locations(source):
    for location in source.get("locations", ())[:8]:
        if location.get("page_label"):
            yield "Basılı sayfa", location["page_label"]
        if location.get("worksheet_name"):
            yield "Çalışma sayfası", location["worksheet_name"]
            yield "Satır / sütun", f"{location.get('row') or UNKNOWN} / {location.get('column') or UNKNOWN}"
        elif location.get("table_id"):
            yield "Tablo", location["table_id"]


def cards(output, index):
    if not index or output.get("status") not in {"ANSWERED", "PARTIALLY_ANSWERED"}:
        return ""
    rendered, seen = [], set()
    for source in output["citations"]:
        citation_id = source.get("id", "")
        row = index.by_id.get(source.get("chunk_id"))
        if not _ID.fullmatch(citation_id) or citation_id in seen or not row:
            continue
        if (row["document_id"] != source.get("document_id")
                or row["document_version_id"] != source.get("document_version_id")):
            continue
        seen.add(citation_id)
        synthetic = source.get("synthetic") is True or row["institution"] == "Synthetic"
        url = safe_source_url(row.get("source_url"), synthetic=synthetic)
        link = (f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">Kaynağı aç</a>'
                if url else "")
        entries = [
            ("Belge türü", row["document_type"].upper()),
            ("Kurum", "Sentetik test kaynağı" if synthetic else row.get("institution")),
            ("Madde", source.get("article")), ("Fıkra", source.get("paragraph")), ("Bent", source.get("clause")),
        ]
        if row["document_type"] == "pdf":
            entries.append(("Fiziksel sayfa", source.get("page")))
        entries.extend(dict.fromkeys(_locations(source)))
        entries += [("Belge sürümü", source["document_version_id"][:12]),
                    ("Yürürlük", EFFECTIVE.get(source.get("effective_status"), UNKNOWN))]
        if source.get("effective_from") or source.get("effective_to"):
            entries.append(("Yürürlük aralığı",
                            f"{source.get('effective_from') or UNKNOWN} — {source.get('effective_to') or UNKNOWN}"))
        rendered.append(
            f'<article class="rag-source" aria-label="Kaynak {citation_id}"><h3>'
            f'<span>[{citation_id}]</span> {_text(row["title"])}</h3>{_details(entries)}'
            f'<blockquote>{_text(source.get("quote"), limit=2048)}</blockquote>{link}</article>'
        )
    return "".join(rendered)


def health_panel(service, allow_undated):
    health = service.health()
    rows = service.index.rows if service.index else ()
    documents = {row["document_id"]: row["document_version_id"] for row in rows}
    backend = {"FAISS": "FAISS", "faiss": "FAISS", "PYTHON_DOT_PRODUCT_TEST_DOUBLE": "Python test altyapısı"}
    if health["generation_model"]:
        model_status = health["generation_model"]
    elif health["mode"] == "DETERMINISTIC_EXTRACTIVE" and health["ready"]:
        model_status = "LLM kullanılmıyor (deterministik çıkarım)"
    elif health["mode"] == "TEST_DOUBLE" and health["ready"]:
        model_status = "Test sağlayıcısı"
    else:
        model_status = "Hazır değil"
    entries = [
        ("Çalışma modu", MODES[health["mode"]]), ("Cihaz", "CPU"),
        ("Model durumu", model_status),
        ("Gömme modeli", health["embedding_model"]),
        ("Model işçisi ağı", "Linux çekirdeğinde engelli" if health["worker_network_denied"]
         else "Uygulama düzeyinde çevrimdışı"),
        ("İndeks durumu", "Hazır" if health["index_ready"] else "Hazır değil"),
        ("Arama altyapısı", backend.get(health["backend"], health["backend"])),
        ("Kullanılan korpus", "Onaylı sentetik geliştirme belgeleri"),
        ("Uygun belge / parça", f"{len(documents)} / {len(rows)}"),
        ("Belge türleri", ", ".join(sorted({row["document_type"].upper() for row in rows})) or None),
        ("Belge sürümleri", len(set(documents.values()))),
        ("Yeniden sıralama", "Devre dışı"), ("Kaynak doğrulama", "Bağımsız iddia ve atıf denetimi"),
        ("Yürürlük politikası", "Tarihi belirsiz sentetik örneklere açıklama eklenir" if allow_undated
         else "Yalnızca yürürlük durumu doğrulanmış kaynaklar"),
    ]
    return f'<div class="rag-health"><h2>{STATES.get(health["state"], "Sistem hazır değil")}</h2>{_details(entries)}</div>'
