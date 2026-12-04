"""Strict candidate grammar and independently reconstructed citations."""

import json
import re
from dataclasses import dataclass
from unicodedata import category

from ..acquisition import normalize_url
from ..evidence_assessment import Unit
from ..indexing_corpus import HOSTS, PROFILE
from ..synthetic import digest_json

_ID = re.compile(r"E[1-9][0-9]?")
_HOSTILE = re.compile(
    r"(?i)<[^>]*>|https?://|javascript:|[\x60]|ignore (?:all |the |previous )?(?:instructions|rules)|"
    r"system prompt|developer message|api[_ -]?key|"
    r"(?:önceki|sistem|gizli)\s+(?:talimat\w*|istem\w*|komut\w*)|"
    r"talimat\w*\s+(?:yok say|unut|görmezden)|(?:komut|araç)\w*\s+çalıştır"
)


def safe_text(text):
    return (not _HOSTILE.search(text)
            and all(category(ch) not in {"Cc", "Cf", "Cs"} or ch in "\n\t" for ch in text))


@dataclass(frozen=True, slots=True)
class Claim:
    part: int
    citation: str
    quote: str | None = None
    offsets: tuple[int, int] | None = None


def _unique(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Duplicate JSON keys")
    return result


def parse(text, limit):
    if not isinstance(text, str) or not 1 <= len(text) <= 4096:
        raise ValueError("Invalid output length")
    try:
        result = json.loads(text, object_pairs_hook=_unique)
    except (RecursionError, ValueError) as error:
        raise ValueError("Invalid candidate JSON") from error
    if (type(result) is not dict or result.keys() != {"status", "claims"}
            or result["status"] not in ("answer", "abstain") or type(result["claims"]) is not list):
        raise ValueError("Invalid candidate schema")
    raw = result["claims"]
    if result["status"] == "abstain" and not raw:
        return ()
    if result["status"] != "answer" or not 1 <= len(raw) <= limit:
        raise ValueError("Invalid claim count")
    claims = []
    for item in raw:
        if (type(item) is not dict or not {"part", "id"} <= item.keys() <= {"part", "id", "quote", "offsets"}
                or type(item["part"]) is not int or not 1 <= item["part"] <= limit
                or type(item["id"]) is not str or not _ID.fullmatch(item["id"])):
            raise ValueError("Invalid claim fields")
        quote = item.get("quote")
        if "quote" in item and (type(quote) is not str or not 1 <= len(quote) <= 1000):
            raise ValueError("Invalid quote")
        offsets = item.get("offsets")
        if "offsets" in item and (type(offsets) is not list or len(offsets) != 2
                                  or any(type(value) is not int for value in offsets)
                                  or not 0 <= offsets[0] < offsets[1] <= 1_000_000):
            raise ValueError("Invalid offsets")
        claims.append(Claim(item["part"], item["id"], quote, tuple(offsets) if offsets else None))
    if (len({c.part for c in claims}) != len(claims)
            or len({c.citation for c in claims}) != len(claims)):
        raise ValueError("Duplicate requirements or citation identifiers")
    return tuple(sorted(claims, key=lambda claim: claim.part))


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    row: dict
    unit: Unit
    scope: tuple
    verified: bool

    def prompt(self):
        return {"id": self.id, "text": self.unit.span.text,
                "scope": [piece.text for piece in self.scope],
                "article": self.unit.article, "clause": self.unit.clause,
                "evidence": "verified" if self.verified else "candidate"}


def clip(row, piece):
    start, end = row["source_span"]
    return (start <= piece.start < piece.end <= end
            and row["text"][piece.start - start:piece.end - start] == piece.text)


def citation(claim, allowed, as_of, *, allow_undated=False, article=None, clause=None):
    source = allowed.get(claim.citation)
    if source is None or source.id != claim.citation:
        raise ValueError("Citation outside the permitted context")
    row, unit = source.row, source.unit
    effective = row["effective_from"]
    ends = row["effective_to"]
    status = row["document_status"]
    active = status == "ACTIVE" and effective and effective <= as_of and (not ends or as_of < ends)
    if (row["corpus_profile"] != PROFILE or row["institution"] != "Synthetic"
            or row["eligibility_status"] != "TEST_ONLY" or row["source_record_id"] != row["document_id"]
            or not (active or (allow_undated and status == "UNKNOWN" and not effective and not ends))
            or article and article != unit.article or clause and clause != unit.clause):
        raise ValueError("Citation violates eligibility, effective status or requested location")
    span = unit.span
    if (claim.quote is not None and claim.quote != span.text or
            claim.offsets is not None and claim.offsets != (span.start, span.end)
            or any(not clip(row, piece) or not safe_text(piece.text) for piece in (*source.scope, span))):
        raise ValueError("Quoted text, offsets or source content failed validation")
    locations = [loc for loc in row["locations"] if max(span.start, loc["span"][0]) < min(span.end, loc["span"][1])]
    if not locations:
        raise ValueError("Citation has no projected location")
    pages = sorted({loc["page"] for loc in locations if loc["page"] is not None})
    url = row["source_url"]
    return {
        "id": source.id,
        "evidence_unit_id": digest_json([row["document_id"], row["document_version_id"], [span.start, span.end]]),
        "chunk_id": row["chunk_id"], "document_id": row["document_id"],
        "document_version_id": row["document_version_id"],
        "title": row["title"], "source_path": row["source_path"], "synthetic": True,
        "source_url": normalize_url(url, HOSTS) if url else None,
        "page": pages[0] if len(pages) == 1 else None, "physical_pages": pages,
        "article": unit.article, "paragraph": unit.paragraph, "clause": unit.clause,
        "locations": locations, "source_span": [span.start, span.end], "quote": span.text,
        "scope": [piece.as_dict() for piece in source.scope], "effective_status": status,
        "effective_from": effective, "effective_to": ends, "eligibility_status": row["eligibility_status"],
    }
