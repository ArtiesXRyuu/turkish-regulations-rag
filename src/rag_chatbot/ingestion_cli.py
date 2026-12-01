"""Local corpus commands. Output contains parser counts and classified metadata."""

import json
import os
import tempfile
from datetime import date
from pathlib import Path

from .corpus import Review, ingest, validate_manifest
from .document_input import Limits, assert_plain, read_local
from .document_parsers import inspect_local

DEFAULT_HOSTS = ("oidb.kku.edu.tr",)


def register(commands):
    for name in ("inspect-document", "ingest", "validate-manifest", "list-documents"):
        command = commands.add_parser(name, help="manage the local document registry")
        command.add_argument("--config", type=Path)
        command.add_argument("--input" if name != "list-documents" else "--manifest",
                             dest="input", type=Path, required=True)
        if name == "ingest":
            command.add_argument("--as-of", type=date.fromisoformat, required=True)
            command.add_argument("--reviews", type=Path)
            command.add_argument("--manifest-output", type=Path)


def _read_json(path: Path) -> dict:
    return json.loads(read_local(path.parent, Path(path.name), 8_000_000).decode("utf-8"))


def _config(path):
    if path is None:
        return Limits(), DEFAULT_HOSTS
    value = _read_json(path)
    if set(value) != {"version", "allowed_hosts", "limits", "ocr_enabled"} or value["version"] != "ingestion-v1":
        raise ValueError("Unsupported ingestion configuration")
    hosts = tuple(value["allowed_hosts"])
    if not hosts or len(set(hosts)) != len(hosts) or any(host not in DEFAULT_HOSTS for host in hosts):
        raise ValueError("Unverified allowlist host")
    if value["ocr_enabled"] is not False:
        raise ValueError("No OCR engine is configured")
    return Limits(**value["limits"]), hosts


def _save(path: Path, document: dict, root: Path):
    parent = path.parent
    for directory in (parent, *parent.absolute().parents):
        assert_plain(directory)
    destination = parent.resolve(strict=True) / path.name
    if destination.is_relative_to(root.resolve()) or destination.suffix.lower() != ".json":
        raise ValueError("Manifest output must be JSON outside the input directory")
    if destination.exists() or destination.is_symlink():
        assert_plain(destination)
        if not destination.is_file():
            raise ValueError("Expected a manifest file")
        validate_manifest(_read_json(destination), tuple(document["allowed_hosts"]))
    data = json.dumps(document, sort_keys=True, ensure_ascii=True, indent=2) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(args):
    limits, hosts = _config(args.config)
    if args.command == "inspect-document":
        return inspect_local(args.input.parent, Path(args.input.name), "inspection", limits).summary()
    if args.command == "ingest":
        reviews = {key: Review(**value) for key, value in _read_json(args.reviews).items()} if args.reviews else {}
        manifest = ingest(args.input, limits, args.as_of, hosts, reviews)
        if args.manifest_output is not None:
            _save(args.manifest_output, manifest, args.input)
        return manifest
    manifest = _read_json(args.input)
    validate_manifest(manifest, hosts)
    if args.command == "validate-manifest":
        return {"status": "PASS", "documents": len(manifest["documents"]), "schema": manifest["schema"]}
    return {"documents": [{key: row[key] for key in ("document_id", "source_path", "document_type",
                                                     "status", "ingestion_status", "eligibility_status",
                                                     "exclusion_reasons")} for row in manifest["documents"]]}
