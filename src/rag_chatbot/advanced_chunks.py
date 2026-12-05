"""Source-projected chunk comparisons. The frozen baseline module stays unchanged."""

import re
from dataclasses import asdict, dataclass
from itertools import groupby
from typing import Protocol

from .chunking import _windows as character_windows, chunk_text
from .config import Runtime
from .document_structure import Block
from .schemas import content_digest
from .synthetic import digest_json


class OffsetTokenizer(Protocol):
    identity: str
    revision: str

    def offsets(self, text: str) -> tuple[tuple[int, int], ...]: ...


class LexicalTestTokenizer:
    identity = "regex-nonwhitespace-test-tokenizer"
    revision = "1"

    def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
        return tuple(match.span() for match in re.finditer(r"\S+", text))


@dataclass(frozen=True, slots=True)
class Strategy:
    name: str
    size: int
    overlap: int
    version: str = "chunking-v1"

    def __post_init__(self):
        if self.name not in {"article", "token", "parent-child", "fixed-character"}:
            raise ValueError("Unknown chunking strategy")
        if type(self.size) is not int or type(self.overlap) is not int or not 0 <= self.overlap < self.size <= 4096:
            raise ValueError("Invalid window size or overlap")
        if self.name == "article" and (self.size, self.overlap) != (500, 50):
            raise ValueError("The article comparison baseline must remain 500/50")


def _windows(text, tokenizer, strategy):
    offsets = tokenizer.offsets(text)
    cursor = 0
    for start, end in offsets:
        if not cursor <= start < end <= len(text) or text[cursor:start].strip():
            raise ValueError("Tokenizer offsets do not cover source text")
        cursor = end
    if text[cursor:].strip():
        raise ValueError("Tokenizer omitted a source suffix")
    step = strategy.size - strategy.overlap
    for i in range(0, len(offsets), step):
        stop = min(i + strategy.size, len(offsets))
        yield offsets[i][0], offsets[stop - 1][1], stop - i
        if stop == len(offsets):
            break


def project(blocks: tuple[Block, ...]) -> tuple[str, tuple[tuple[int, int, Block], ...]]:
    fragments, locations = [], []
    offset = 0
    for block in blocks:
        if not block.normalized:
            continue
        end = offset + len(block.normalized)
        locations.append((offset, end, block))
        fragments.append(block.normalized)
        offset = end + 1
    return "\n".join(fragments), tuple(locations)


def _chunks_for(source, strategy, tokenizer):
    record, blocks = source
    text, coordinates = project(blocks)
    output, parents = [], []
    tokenizer_info = {"tokenizer_id": tokenizer.identity, "tokenizer_revision": tokenizer.revision} if strategy.name in {"token", "parent-child"} else {}
    config_hash = digest_json([asdict(strategy), tokenizer_info])

    def emit(start, end, *, parent=None, count=None, is_parent=False):
        value = text[start:end]
        digest = content_digest(value)
        location = [{key: getattr(block, attr) for key, attr in (
            ("page", "page"), ("page_label", "printed_label"), ("article", "article"),
            ("section", "section"), ("paragraph", "paragraph"), ("clause", "clause"),
            ("table_id", "table"), ("worksheet_name", "worksheet"), ("row", "row"),
            ("column", "column"), ("bounding_box", "bbox"))} | {"span": [left, right], "header": block.header}
            for left, right, block in coordinates if left < end and right > start]
        flat = {key: location[0][key] if location and all(item[key] == location[0][key] for item in location) else None
                for key in ("page", "page_label", "article", "section", "paragraph", "clause",
                            "table_id", "worksheet_name", "row", "column", "bounding_box")}
        key = digest_json([record["document_id"], record["version_id"], record["sha256"], config_hash,
                           start, end, digest, parent, is_parent])
        return {
            "chunk_id": key, "document_id": record["document_id"], "source_record_id": record["document_id"],
            "source_path": record["source_path"], "document_version_id": record["version_id"],
            "document_sha256": record["sha256"], "institution": record["institution"], "title": record["title"],
            "document_type": record["document_type"], "document_status": record["status"],
            "effective_from": record["effective_from"], "effective_to": record["effective_to"],
            "source_url": record["source_url"], "eligibility_status": record["eligibility_status"],
            "corpus_profile": "SYNTHETIC_TEST_ONLY", **flat, "locations": location,
            "parent_id": parent, "text": value, "content_hash": digest, "source_span": [start, end],
            "chunking_strategy": strategy.name, "chunking_config_version": strategy.version,
            "token_count": count, "tokenizer_id": tokenizer_info.get("tokenizer_id"),
            "tokenizer_revision": tokenizer_info.get("tokenizer_revision"),
        }

    if strategy.name == "article":
        cursor = 0
        for chunk in chunk_text(record["document_id"], text, Runtime(chunk_size=500, chunk_overlap=50)):
            start = text.find(chunk.text, cursor)
            if start == -1:
                raise ValueError("Baseline chunk cannot be aligned to source")
            end = start + len(chunk.text)
            output.append(emit(start, end))
            # An overlapping window can start no earlier than 50 characters before
            # this window's end. This also disambiguates repeated source phrases.
            cursor = max(start + 1, end - 50)
    elif strategy.name == "fixed-character":
        start = 0
        for body in character_windows(text, strategy.size, strategy.overlap):
            stop = start + len(body)
            output.append(emit(start, stop))
            start = stop - strategy.overlap
    elif strategy.name == "token":
        output.extend(emit(start, end, count=count) for start, end, count in _windows(text, tokenizer, strategy))
    else:
        def parent_key(entry):
            block = entry[2]
            return ("table", block.table) if block.table else ("body", block.section, block.article, block.page)

        for _, group in groupby(coordinates, parent_key):
            units = list(group)
            parent = emit(units[0][0], units[-1][1], is_parent=True)
            parents.append(parent)
            for _, siblings in groupby(units, lambda entry: (entry[2].table, entry[2].row) if entry[2].table else (entry[0],)):
                rows = list(siblings)
                base, stop = rows[0][0], rows[-1][1]
                for a, b, count in _windows(text[base:stop], tokenizer, strategy):
                    child = emit(base + a, base + b, parent=parent["chunk_id"], count=count)
                    child["sibling_ordinal"] = len(output)
                    output.append(child)
    return output, parents


def build_chunks(sources, strategy: Strategy, tokenizer: OffsetTokenizer | None = None) -> dict:
    tokenizer = tokenizer if tokenizer is not None else LexicalTestTokenizer()
    chunks, parents = [], []
    for record, blocks in sorted(sources, key=lambda row: row[0]["source_path"]):
        if record["eligibility_status"] != "TEST_ONLY" or record.get("synthetic") is not True:
            raise ValueError("Unapproved source record")
        children, roots = _chunks_for((record, blocks), strategy, tokenizer)
        chunks.extend(children)
        parents.extend(roots)
    validate_links(chunks, parents)
    return {"strategy": asdict(strategy), "tokenizer": None if strategy.name in {"article", "fixed-character"} else
            {"id": tokenizer.identity, "revision": tokenizer.revision, "is_test_double": isinstance(tokenizer, LexicalTestTokenizer)},
            "chunks": chunks, "parents": parents}


def validate_links(chunks, parents):
    by_id = {row["chunk_id"]: row for row in parents}
    if len({row["chunk_id"] for row in [*chunks, *parents]}) != len(chunks) + len(parents):
        raise ValueError("Duplicate chunk identifier")
    if any(parent.get("parent_id") is not None for parent in parents):
        raise ValueError("A parent cannot itself have a parent")
    for chunk in chunks:
        key = chunk["parent_id"]
        if key is None:
            if chunk["chunking_strategy"] == "parent-child":
                raise ValueError("Missing parent")
            continue
        parent = by_id.get(key)
        if (not parent or parent["document_id"] != chunk["document_id"]
                or parent["document_version_id"] != chunk["document_version_id"]
                or not parent["source_span"][0] <= chunk["source_span"][0] < chunk["source_span"][1] <= parent["source_span"][1]):
            raise ValueError("Invalid parent linkage")


def expand_parents(chunks, parents, budget):
    if type(budget) is not int or budget < 0:
        raise ValueError("Invalid parent context budget")
    validate_links(chunks, parents)
    by_id = {row["chunk_id"]: row for row in parents}
    selected, seen = [], set()
    for chunk in chunks:
        for row in (by_id.get(chunk["parent_id"], chunk), chunk):
            key = row["chunk_id"]
            if key in seen:
                break
            if len(row["text"]) <= budget:
                seen.add(key)
                selected.append(row)
                budget -= len(row["text"])
                break
    return selected
