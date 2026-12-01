"""Read a bounded synthetic UTF-8 fixture from an explicitly supplied root."""

import stat
from pathlib import Path


def read_fixture(root: Path, relative: Path, *, max_bytes: int = 1_000_000) -> str:
    if (
        relative.anchor
        or ".." in relative.parts
        or any(":" in part for part in relative.parts)
        or relative.suffix.lower() != ".txt"
    ):
        raise ValueError("Expected a relative .txt fixture path")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")
    base = root.resolve(strict=True)
    if not base.is_dir():
        raise ValueError("Expected a directory root")
    candidate = base
    for part in relative.parts:
        candidate /= part
        info = candidate.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError("Linked fixture paths are forbidden")
    if not candidate.resolve(strict=True).is_relative_to(base) or not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular file inside the fixture root")
    with candidate.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Fixture exceeds the byte limit")
    return data.decode("utf-8")
