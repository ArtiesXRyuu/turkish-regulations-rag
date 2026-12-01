"""Offline document parser adapters with source coordinates and structured outcomes."""

import hashlib
import io
import math
from dataclasses import dataclass
from datetime import date, datetime, time
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

from .document_input import LimitExceeded, Limits, preflight, read_local
from .document_structure import Block, Structure

MEDIA = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "txt": "text/plain",
}
PACKAGES = {"pdf": "pdfplumber", "docx": "python-docx", "xlsx": "openpyxl"}


@dataclass(frozen=True, slots=True)
class Parsed:
    document_id: str
    format: str
    sha256: str | None
    file_size: int | None
    status: str
    parser: str
    parser_version: str | None = None
    blocks: tuple[Block, ...] = ()
    warnings: tuple[str, ...] = ()
    pages: int | None = None
    ocr_pages: tuple[int, ...] = ()
    empty_pages: tuple[int, ...] = ()
    worksheets: tuple[str, ...] = ()

    def summary(self) -> dict:
        """Export counts without extracted text, formula values or titles."""
        return {
            "document_id": self.document_id, "format": self.format, "sha256": self.sha256,
            "file_size": self.file_size, "status": self.status, "parser": self.parser,
            "parser_version": self.parser_version, "warnings": self.warnings, "pages": self.pages,
            "ocr_pages": self.ocr_pages, "empty_pages": self.empty_pages,
            "worksheet_count": len(self.worksheets), "block_count": len(self.blocks),
            "paragraph_count": sum(b.kind in {"paragraph", "article", "heading"} for b in self.blocks),
            "table_count": len({b.table for b in self.blocks if b.table is not None}),
        }


class Parser(Protocol):
    def __call__(self, data: bytes, limits: Limits, out: "Output") -> dict: ...


class Output:
    def __init__(self, limits):
        self.limits = limits
        self.structure = Structure()
        self.blocks = []
        self.characters = 0

    def add(self, text, kind="paragraph", **location):
        self.characters += len(text) + len(location.get("formula") or "") + len(location.get("cached_value") or "")
        if self.characters > self.limits.text_chars or len(self.blocks) >= self.limits.blocks:
            raise LimitExceeded("Extracted content limit exceeded")
        self.blocks.append(self.structure.block(text, kind, **location))


def _pdf(data, limits, out):
    import pdfplumber
    from pdfminer.pdfdocument import PDFPasswordIncorrect
    from pdfplumber.utils.exceptions import PdfminerException

    missing, empty = [], []
    warnings = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as document:
            pages = document.pages
            if len(pages) > limits.pages:
                raise LimitExceeded("Page count exceeded")
            for page in pages:
                try:
                    lines = page.extract_text_lines(return_chars=False)
                    nonempty = [line for line in lines if line["text"].strip()]
                    if not nonempty:
                        (missing if page.images else empty).append(page.page_number)
                    elif page.images:
                        warnings.append("IMAGE_REGION_NOT_OCR_VERIFIED")
                    for line in nonempty:
                        box = tuple(float(line[k]) for k in ("x0", "top", "x1", "bottom"))
                        out.add(line["text"], "line", page=page.page_number,
                                bbox=box if all(math.isfinite(v) for v in box) else None)
                    for i, table in enumerate(page.find_tables(), 1):
                        for r, (row, values) in enumerate(zip(table.rows, table.extract(), strict=True), 1):
                            for c, (cell, value) in enumerate(zip(row.cells, values, strict=True), 1):
                                if cell is not None:
                                    out.add(value or "", "cell", page=page.page_number, bbox=tuple(cell),
                                            table=f"pdf:{page.page_number}:{i}", row=r, column=c, header=r == 1)
                finally:
                    page.close()
            extra = {"pages": len(pages), "ocr_pages": tuple(missing), "empty_pages": tuple(empty)}
    except PDFPasswordIncorrect as exc:
        raise PermissionError("Encrypted PDF") from exc
    except PdfminerException as exc:
        if any(isinstance(arg, PDFPasswordIncorrect) for arg in exc.args):
            raise PermissionError("Encrypted PDF") from exc
        raise
    if missing:
        extra["status"] = "PARTIAL" if out.blocks else "OCR_REQUIRED"
    extra["warnings"] = tuple(sorted(set(warnings + ["PDF_LAYOUT_HEURISTIC"])))
    return extra


def _word(data, limits, out):
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(io.BytesIO(data))
    table_number = 0
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            style = item.style.style_id if item.style else ""
            out.add(item.text, "heading" if style.startswith(("Heading", "Title")) else "paragraph")
        elif isinstance(item, Table):
            table_number += 1
            for r, row in enumerate(item.rows, 1):
                for c, cell in enumerate(row.cells, 1 + row.grid_cols_before):
                    if r > limits.rows or c > limits.columns:
                        raise LimitExceeded("Word table bounds exceeded")
                    out.add(cell.text, "cell", table=f"docx:{table_number}", row=r, column=c, header=r == 1)
    return {"warnings": ("DOCX_MAIN_BODY_ONLY", "DOCX_MERGES_EXPANDED")}


def _value(value):
    if value is None:
        return ""
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return str(value)


def _xlsx(data, limits, out):
    from openpyxl import load_workbook

    primary = load_workbook(io.BytesIO(data), keep_links=False)
    cached = None
    try:
        if len(primary.worksheets) > limits.sheets:
            raise LimitExceeded("Worksheet count exceeded")
        cached = load_workbook(io.BytesIO(data), read_only=True, data_only=True, keep_links=False)
        count = 0
        for sheet in primary.worksheets:
            if sheet.max_row > limits.rows or sheet.max_column > limits.columns:
                raise LimitExceeded("Worksheet bounds exceeded")
            # Iterating the declared grid is bounded before accessing dense rows.
            count += sheet.max_row * sheet.max_column
            if count > limits.cells:
                raise LimitExceeded("Workbook cell limit exceeded")
            if sheet.max_row == sheet.max_column == 1 and sheet["A1"].value is None:
                continue
            merges = {}
            for merged in sheet.merged_cells.ranges:
                for r in range(merged.min_row, merged.max_row + 1):
                    for c in range(merged.min_col, merged.max_col + 1):
                        merges[r, c] = str(merged)
            cache_rows = cached[sheet.title].iter_rows(min_row=1, min_col=1,
                                                       max_row=sheet.max_row, max_col=sheet.max_column)
            for row, cache_row in zip(sheet.iter_rows(), cache_rows):
                for cell, value in zip(row, cache_row, strict=True):
                    r, c = cell.row, cell.column
                    formula = cell.value if getattr(cell, "data_type", "") == "f" else None
                    existing = value.value if formula is not None else cell.value
                    out.add(_value(existing), "cell", worksheet=sheet.title, row=r, column=c,
                            table=f"xlsx:{sheet.title}", header=r == 1, formula=_value(formula) if formula is not None else None,
                            cached_value=_value(existing) if formula is not None and existing is not None else None,
                            value_type=type(existing).__name__ if existing is not None else None,
                            merged_range=merges.get((r, c)))
        return {"worksheets": tuple(primary.sheetnames), "warnings": ("XLSX_FORMULAS_NOT_EVALUATED",)}
    finally:
        primary.close()
        if cached is not None:
            cached.close()


_PARSERS: dict[str, Parser] = {"pdf": _pdf, "docx": _word, "xlsx": _xlsx}


def validate_format(data: bytes, fmt: str, limits: Limits):
    if fmt == "pdf" and not data.startswith(b"%PDF-"):
        raise ValueError("PDF signature mismatch")
    if fmt in {"docx", "xlsx"}:
        preflight(data, fmt, limits)


def parse_bytes(document_id: str, fmt: str, data: bytes, limits: Limits) -> Parsed:
    digest = hashlib.sha256(data).hexdigest()
    parser = PACKAGES.get(fmt, "stdlib" if fmt == "txt" else "none")
    identity = {"document_id": document_id, "format": fmt, "sha256": digest,
                "file_size": len(data), "parser": parser}
    try:
        if len(data) > limits.file_bytes:
            raise LimitExceeded("File size limit exceeded")
        if fmt not in MEDIA:
            return Parsed(**identity, status="UNSUPPORTED")
        if not data:
            return Parsed(**identity, status="EMPTY")
        validate_format(data, fmt, limits)
        out = Output(limits)
        if fmt == "txt":
            for line in data.decode("utf-8").splitlines():
                out.add(line)
            more = {}
        else:
            identity["parser_version"] = version(parser)
            more = _PARSERS[fmt](data, limits, out)
        status = more.pop("status", "SUCCESS" if any(b.normalized or b.formula for b in out.blocks) else "EMPTY")
        return Parsed(**identity, status=status, blocks=tuple(out.blocks), **more)
    except LimitExceeded:
        return Parsed(**identity, status="LIMIT_EXCEEDED", warnings=("RESOURCE_LIMIT",))
    except PermissionError:
        return Parsed(**identity, status="PASSWORD_PROTECTED")
    except ImportError:
        return Parsed(**identity, status="DEPENDENCY_UNAVAILABLE")
    except Exception:
        # Parser exception text can embed paths, URLs or private document content.
        return Parsed(**identity, status="CORRUPT", warnings=("PARSER_REJECTED_INPUT",))


def inspect_local(root: Path, path: Path, document_id: str, limits: Limits) -> Parsed:
    fmt = path.suffix.lower().lstrip(".")
    try:
        data = read_local(root, path, limits.file_bytes)
    except LimitExceeded:
        return Parsed(document_id, fmt, None, None, "LIMIT_EXCEEDED", "none")
    except (ValueError, OSError):
        return Parsed(document_id, fmt, None, None, "CORRUPT", "none", warnings=("LOCAL_INPUT_REJECTED",))
    return parse_bytes(document_id, fmt, data, limits)
