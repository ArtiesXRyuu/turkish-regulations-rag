"""JSON registry, explicit review states, version checks and corpus eligibility."""

import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from .document_input import Limits, checked_root
from .document_parsers import MEDIA, Parsed, inspect_local
from .synthetic import digest_json

INSTITUTION = "Kırıkkale University"
EFFECTIVE = {"ACTIVE", "SUPERSEDED", "REPEALED", "FUTURE", "CONFLICTING", "UNKNOWN"}
INGESTION = {"SUCCESS", "PARTIAL", "EMPTY", "UNSUPPORTED", "CORRUPT", "PASSWORD_PROTECTED",
             "LIMIT_EXCEEDED", "DEPENDENCY_UNAVAILABLE", "OCR_REQUIRED"}
SUCCESS = "SUCCESS"
SCHEMA = "document-registry-v1"


@dataclass(frozen=True, slots=True)
class Review:
    institution: str = "UNKNOWN"
    title: str = "UNKNOWN"
    family_id: str | None = None
    version: str | None = None
    published_at: str | None = None
    effective_from: str | None = None
    effective_to: str | None = None
    status: str = "UNKNOWN"
    source_url: str | None = None
    institution_verified: bool = False
    source_verification_status: str = "UNKNOWN"
    rights_status: str = "UNKNOWN"
    redistribution_status: str = "UNKNOWN"
    personal_data_status: str = "UNKNOWN"
    effective_evidence: str | None = None
    supersedes_document_id: str | None = None
    synthetic: bool = False

    def __post_init__(self):
        for field in ("institution_verified", "synthetic"):
            if type(getattr(self, field)) is not bool:
                raise ValueError("Expected a boolean review state")
        for key, value in asdict(self).items():
            if key not in {"institution_verified", "synthetic"} and value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Invalid review value")
        if self.status not in EFFECTIVE or not self.title or not self.institution:
            raise ValueError("Invalid document review")
        choices = {"source_verification_status": {"UNKNOWN", "VERIFIED", "UNVERIFIED"},
                   "rights_status": {"UNKNOWN", "APPROVED", "DENIED"},
                   "redistribution_status": {"UNKNOWN", "APPROVED", "DENIED"},
                   "personal_data_status": {"UNKNOWN", "CLEARED", "REVIEW_REQUIRED", "SENSITIVE"}}
        for field, states in choices.items():
            if getattr(self, field) not in states:
                raise ValueError(f"Invalid review state: {field}")
        for key in ("published_at", "effective_from", "effective_to"):
            value = getattr(self, key)
            if value is not None and date.fromisoformat(value).isoformat() != value:
                raise ValueError("Expected ISO date")
        if self.effective_from and self.effective_to and self.effective_from >= self.effective_to:
            raise ValueError("Effective periods use an exclusive end date")


def _status(review: Review, as_of: str) -> str:
    if review.status in {"SUPERSEDED", "REPEALED", "CONFLICTING"}:
        return review.status if review.effective_evidence else "UNKNOWN"
    if review.effective_evidence and review.effective_from and review.effective_from > as_of:
        return "FUTURE"
    if review.status == "ACTIVE" and review.effective_evidence and review.effective_from:
        if review.effective_to is None or as_of < review.effective_to:
            return "ACTIVE"
    return "UNKNOWN"


def _reasons(record: dict, review: Review, as_of: str, hosts: tuple[str, ...]) -> list[str]:
    from .acquisition import normalize_url

    reasons = []
    if record["ingestion_status"] != SUCCESS:
        reasons.append("PARSING_INCOMPLETE")
    if record["conflicts"]:
        reasons.append("VERSION_CONFLICT")
    if record["duplicate_of"]:
        reasons.append("DUPLICATE_CONTENT")
    if record["risk_flags"] or review.personal_data_status in {"REVIEW_REQUIRED", "SENSITIVE"}:
        reasons.append("PERSONAL_DATA_REVIEW")
    if review.synthetic:
        if review.institution != "Synthetic":
            reasons.append("SYNTHETIC_IDENTITY_MISMATCH")
        if record["status"] == "FUTURE":
            reasons.append("FUTURE_EFFECTIVE")
        return reasons
    if review.institution != INSTITUTION or not review.institution_verified:
        reasons.append("INSTITUTION_UNVERIFIED")
    try:
        normalize_url(review.source_url or "", hosts)
        official = review.source_verification_status == "VERIFIED"
    except ValueError:
        official = False
    if not official:
        reasons.append("SOURCE_UNVERIFIED")
    if review.rights_status != "APPROVED":
        reasons.append("PROCESSING_RIGHTS_UNVERIFIED")
    if review.personal_data_status != "CLEARED" and "PERSONAL_DATA_REVIEW" not in reasons:
        reasons.append("PERSONAL_DATA_REVIEW")
    if _status(review, as_of) != "ACTIVE" or not review.version or not review.family_id:
        reasons.append("EFFECTIVE_VERSION_UNVERIFIED")
    return reasons


def _classify(records: list[dict], as_of: str, hosts: tuple[str, ...]):
    first = {}
    families = {}
    by_id = {row["document_id"]: row for row in records}
    for row in records:
        row["duplicate_of"] = None
        row["conflicts"] = []
        digest = row["sha256"]
        if digest and row["file_size"]:
            key = (row["synthetic"], digest)
            row["duplicate_of"] = first.get(key)
            first.setdefault(key, row["document_id"])
        if row["family_id"]:
            families.setdefault((row["synthetic"], row["institution"], row["family_id"]), []).append(row)
        row["status"] = _status(Review(**row["review"]), as_of)
    for family in families.values():
        for i, left in enumerate(family):
            for right in family[i + 1:]:
                if not left["sha256"] or not right["sha256"] or left["sha256"] == right["sha256"]:
                    continue
                left_start, right_start = left["effective_from"], right["effective_from"]
                overlaps = (not left_start or not right_start or
                            max(left_start, right_start) < min(left["effective_to"] or "9999-12-31",
                                                              right["effective_to"] or "9999-12-31"))
                if overlaps and not {"SUPERSEDED", "REPEALED"}.intersection({left["status"], right["status"]}):
                    left["conflicts"].append(right["document_id"])
                    right["conflicts"].append(left["document_id"])
    for row in records:
        review = Review(**row["review"])
        if review.supersedes_document_id:
            previous = by_id.get(review.supersedes_document_id)
            if (previous is None or previous is row or previous["institution"] != row["institution"]
                    or previous["synthetic"] != row["synthetic"] or not row["family_id"]
                    or previous["family_id"] != row["family_id"] or not review.effective_evidence
                    or not row["effective_from"] or not previous["effective_from"]
                    or previous["effective_from"] >= row["effective_from"]):
                row["conflicts"].append(review.supersedes_document_id)
        if row["conflicts"]:
            row["status"] = "CONFLICTING"
        reasons = _reasons(row, review, as_of, hosts)
        row["exclusion_reasons"] = reasons
        row["eligibility_status"] = "EXCLUDED" if reasons else ("TEST_ONLY" if review.synthetic else "ELIGIBLE")


def _privacy(parsed: Parsed) -> list[str]:
    flags = set()
    for block in parsed.blocks:
        text = block.raw
        if re.search(r"(?i)\b(?:imza|kimlik\s+numarası|öğrenci\s+numarası|kişisel\s+adres)\b", text):
            flags.add("SENSITIVE_FIELD_LABEL")
        if re.search(r"\b[0-9]{11}\b|[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|\b(?:\+?90[\s.-]?)?0?5\d{2}[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}\b", text):
            flags.add("POTENTIAL_IDENTIFIER")
    return sorted(flags)


def _record(path: str, result: Parsed, review: Review) -> dict:
    return {
        "document_id": result.document_id, "source_path": path,
        **asdict(review), "review": asdict(review), "sha256": result.sha256,
        "content_id": result.sha256, "media_type": MEDIA.get(result.format),
        "document_type": result.format, "file_size": result.file_size, "language": "UNKNOWN",
        "version_id": digest_json([review.institution, review.family_id, review.version, result.sha256])
        if review.family_id and review.version and result.sha256 else None,
        "retrieved_at": None, "extraction_timestamp": None, "ingestion_status": result.status,
        "parser_name": result.parser, "parser_version": result.parser_version, "parser_summary": result.summary(),
        "risk_flags": _privacy(result),
    }


def ingest(root: Path, limits: Limits, as_of: date, hosts: tuple[str, ...],
           reviews: dict[str, Review] | None = None, *, source_scope: str | None = None) -> dict:
    reviews = reviews or {}
    root = checked_root(root)
    scope = digest_json([SCHEMA, str(root)]) if source_scope is None else source_scope
    if not isinstance(scope, str) or not re.fullmatch(r"[0-9a-f]{64}", scope):
        raise ValueError("Invalid source scope")
    paths = sorted(root.iterdir(), key=lambda path: path.name)
    if len(paths) > 500:
        raise ValueError("Maximum input entries exceeded")
    rows = []
    for path in paths:
        if path.suffix.lower().lstrip(".") not in {*MEDIA, "xls", "doc"}:
            continue
        key = path.name
        document_id = digest_json([SCHEMA, scope, key])
        parsed = inspect_local(root, Path(key), document_id, limits)
        rows.append(_record(key, parsed, reviews.get(key, Review())))
    if reviews.keys() - {row["source_path"] for row in rows}:
        raise ValueError("Review names must match input files")
    stamp = as_of.isoformat()
    _classify(rows, stamp, hosts)
    return {"schema": SCHEMA, "as_of": stamp, "source_scope": scope,
            "allowed_hosts": list(hosts), "documents": rows}


def validate_manifest(value: dict, hosts: tuple[str, ...]) -> None:
    import copy

    if not isinstance(value, dict) or set(value) != {"schema", "as_of", "source_scope", "allowed_hosts", "documents"}:
        raise ValueError("Invalid manifest envelope")
    if value["schema"] != SCHEMA or value["allowed_hosts"] != list(hosts):
        raise ValueError("Incompatible manifest schema or source policy")
    if date.fromisoformat(value["as_of"]).isoformat() != value["as_of"]:
        raise ValueError("Invalid manifest date")
    scope = value["source_scope"]
    if not isinstance(scope, str) or not re.fullmatch(r"[0-9a-f]{64}", scope):
        raise ValueError("Invalid source scope")
    rows = value["documents"]
    if not isinstance(rows, list) or len(rows) > 500:
        raise ValueError("Invalid manifest document count")
    names = []
    for row in rows:
        name = row["source_path"]
        if (not isinstance(name, str) or not name or name in {".", ".."}
                or any(char in name for char in "/\\:") or row["document_id"] != digest_json([SCHEMA, scope, name])):
            raise ValueError("Invalid source identity")
        names.append(name)
        if row["sha256"] is not None and not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Invalid file hash")
        review = Review(**row["review"])
        summary = row["parser_summary"]
        if (row["ingestion_status"] not in INGESTION
                or row["content_id"] != row["sha256"] or summary["sha256"] != row["sha256"]
                or summary["parser"] != row["parser_name"] or summary["parser_version"] != row["parser_version"]
                or summary["format"] != row["document_type"] or summary["file_size"] != row["file_size"]
                or summary["status"] != row["ingestion_status"] or summary["document_id"] != row["document_id"]):
            raise ValueError("Inconsistent parser evidence")
        for key, expected in asdict(review).items():
            if key != "status" and row[key] != expected:
                raise ValueError("Inconsistent review metadata")
    if names != sorted(set(names)):
        raise ValueError("Duplicate or unsorted source paths")
    expected = copy.deepcopy(rows)
    _classify(expected, value["as_of"], hosts)
    if expected != rows:
        raise ValueError("Invalid derived policy state")
