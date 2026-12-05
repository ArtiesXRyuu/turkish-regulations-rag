"""Bounded local input and Open XML container preflight."""

import errno
import io
import os
import re
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from xml.parsers import expat


class LimitExceeded(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Limits:
    file_bytes: int = 8_000_000
    expanded_bytes: int = 32_000_000
    archive_members: int = 512
    compression_ratio: int = 200
    pages: int = 100
    sheets: int = 16
    rows: int = 4000
    columns: int = 128
    cells: int = 50000
    text_chars: int = 250000
    blocks: int = 50000

    def __post_init__(self):
        for field, value in vars_for_limits(self).items():
            if type(value) is not int or not 1 <= value <= Limits.__dataclass_fields__[field].default:
                raise ValueError(f"Invalid or excessive limit: {field}")


def vars_for_limits(limits):
    return {name: getattr(limits, name) for name in Limits.__dataclass_fields__}


def assert_plain(path: Path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
        raise ValueError("Linked paths are forbidden")
    return info


def checked_root(root: Path) -> Path:
    if not stat.S_ISDIR(assert_plain(root).st_mode):
        raise ValueError("Expected a local directory root")
    for ancestor in root.absolute().parents:
        assert_plain(ancestor)
    return root.resolve(strict=True)


def _bounded_stream(stream, maximum):
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular local file")
    if info.st_size > maximum:
        raise LimitExceeded("File size limit exceeded")
    data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise LimitExceeded("File size limit exceeded")
    return data


def _read_descriptor(base, relative, maximum):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(base.anchor, flags)
    try:
        for part in (*base.parts[1:], *relative.parts[:-1]):
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        descriptor = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(descriptor, "rb") as stream:
            return _bounded_stream(stream, maximum)
    except OSError as error:
        if error.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise ValueError("Linked paths are forbidden") from None
        raise
    finally:
        os.close(directory)


def read_local(root: Path, relative: Path, maximum: int) -> bytes:
    if relative.anchor or not relative.parts or any(
        p in {".", ".."} or ":" in p or "\\" in p or "\x00" in p for p in relative.parts
    ):
        raise ValueError("Expected a relative path within the authorized root")
    base = checked_root(root)
    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
        return _read_descriptor(base, relative, maximum)
    candidate = base
    for part in relative.parts:
        candidate /= part
        info = assert_plain(candidate)
    if not stat.S_ISREG(info.st_mode) or not candidate.resolve(strict=True).is_relative_to(base):
        raise ValueError("Expected a regular file within the authorized root")
    with candidate.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError("Local file changed before opening")
        return _bounded_stream(stream, maximum)


def _reject(*_):
    raise ValueError("Forbidden XML declaration or external relationship")


def _cell_position(coordinate: str, limits: Limits):
    match = re.fullmatch(r"([A-Z]{1,3})([1-9][0-9]{0,6})", coordinate)
    if match is None:
        raise ValueError("Invalid worksheet coordinate")
    column = 0
    for letter in match[1]:
        column = column * 26 + ord(letter) - 64
    row = int(match[2])
    if column > limits.columns or row > limits.rows:
        raise LimitExceeded("Worksheet coordinate exceeds the limit")
    return row, column


def check_xml(data: bytes, spreadsheet_limits: Limits | None = None):
    parser = expat.ParserCreate(namespace_separator=" ")
    parser.StartDoctypeDeclHandler = _reject
    parser.EntityDeclHandler = _reject
    parser.ExternalEntityRefHandler = _reject

    depth = 0
    cell_count = 0
    merged_area = 0

    def start(tag, attrs):
        nonlocal depth, cell_count, merged_area
        depth += 1
        if depth > 128:
            raise LimitExceeded("XML depth limit exceeded")
        if tag.rsplit(" ", 1)[-1] == "Relationship" and attrs.get("TargetMode", "").lower() == "external":
            _reject()
        if spreadsheet_limits and tag.startswith("http://schemas.openxmlformats.org/spreadsheetml/2006/main "):
            local = tag.rsplit(" ", 1)[-1]
            if local == "c":
                cell_count += 1
                if attrs.get("r"):
                    _cell_position(attrs["r"], spreadsheet_limits)
            elif local == "row" and attrs.get("r"):
                _cell_position("A" + attrs["r"], spreadsheet_limits)
            elif local == "mergeCell":
                first, last = attrs["ref"].split(":")
                r1, c1 = _cell_position(first, spreadsheet_limits)
                r2, c2 = _cell_position(last, spreadsheet_limits)
                if r2 < r1 or c2 < c1:
                    raise ValueError("Invalid merged range")
                merged_area += (r2 - r1 + 1) * (c2 - c1 + 1)
            if cell_count + merged_area > spreadsheet_limits.cells:
                raise LimitExceeded("Worksheet cell limit exceeded")

    def end(_tag):
        nonlocal depth
        depth -= 1

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.Parse(data, True)
    return cell_count + merged_area


def preflight(data: bytes, suffix: str, limits: Limits):
    expected = {"docx": "word/document.xml", "xlsx": "xl/workbook.xml"}[suffix]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        if len(infos) > limits.archive_members or sum(i.file_size for i in infos) > limits.expanded_bytes:
            raise LimitExceeded("Archive expansion limit exceeded")
        names = set()
        cells = 0
        sheets = 0
        for info in infos:
            # ZipInfo.filename sanitizes separators and NULs on Windows.
            name = info.orig_filename
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name or "\x00" in name
                    or name.casefold() in names or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError("Unsafe archive member")
            names.add(name.casefold())
            if info.flag_bits & 1:
                raise PermissionError("Encrypted archive member")
            if info.file_size > max(1, info.compress_size) * limits.compression_ratio:
                raise LimitExceeded("Archive compression limit exceeded")
            if name.lower().endswith("vbaproject.bin"):
                raise ValueError("Macro-enabled package is excluded")
            if name.lower().endswith((".xml", ".rels")):
                with archive.open(info) as member:
                    xml = member.read(info.file_size + 1)
                sheet = suffix == "xlsx" and "/worksheets/" in name.lower() and name.lower().endswith(".xml")
                cells += check_xml(xml, limits if suffix == "xlsx" else None)
                sheets += int(sheet)
                if cells > limits.cells or sheets > limits.sheets:
                    raise LimitExceeded("Workbook preflight bounds exceeded")
        if expected not in archive.namelist() or "[Content_Types].xml" not in archive.namelist():
            raise ValueError("Invalid package format")
