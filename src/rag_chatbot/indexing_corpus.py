"""Consume only pinned PART 04 TEST_ONLY records and reviewed fictional additions."""

import hashlib
import json
from pathlib import Path

from .corpus import Review, ingest, validate_manifest
from .document_input import Limits, read_local
from .document_parsers import parse_bytes
from .synthetic import digest_json

PROFILE = "SYNTHETIC_TEST_ONLY"
HOSTS = ("oidb.kku.edu.tr",)
MANIFEST = Path("evidence/ingestion/document-manifest.json")
FIXTURES = Path("tests/fixtures/ingestion")
SUPPLEMENT = Path("data/evaluation/fixtures")
APPROVAL = Path("configs/indexing.yaml")
# Opaque identifier from the approved Part 05 fixture registry. Keep this
# namespace stable across checkouts without depending on the machine path.
SUPPLEMENT_SCOPE = "d93bc8101f9b25bc279fcfff0b391274a5125d1bffea19fdea80e726f98d9c23"


def read_json(root: Path, relative: Path, maximum=8_000_000):
    raw = read_local(root, relative, maximum)
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def load_development(root: Path, config: dict):
    from datetime import date

    trusted, _ = read_json(root, APPROVAL)
    if (config.get("corpus_profile") != PROFILE
            or config.get("part04_manifest_sha256") != trusted["part04_manifest_sha256"]
            or config.get("supplemental") != trusted["supplemental"]):
        raise ValueError("Only the approved synthetic corpus may be indexed")
    manifest, digest = read_json(root, MANIFEST)
    if digest != trusted["part04_manifest_sha256"]:
        raise ValueError("The accepted Part 04 evidence differs from its pinned digest")
    validate_manifest(manifest, HOSTS)
    supplemental = trusted["supplemental"]
    reviews = {name: Review(institution="Synthetic", title=f"Fictional {name}", synthetic=True,
                            family_id=name, version="1") for name in supplemental}
    # Check the exact declared filenames and hashes before parsing supplemental fixtures.
    supplement_root = root / SUPPLEMENT
    from .document_input import checked_root
    supplement_root = checked_root(supplement_root)
    if {path.name for path in supplement_root.iterdir()} != set(supplemental):
        raise ValueError("Supplemental directory differs from its approved inventory")
    for name, expected in supplemental.items():
        raw = read_local(supplement_root, Path(name), Limits().file_bytes)
        if not raw.startswith("KURGUSAL TEST BELGESİ".encode()) or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unapproved supplemental input")
    extra = ingest(supplement_root, Limits(), date.fromisoformat(manifest["as_of"]), HOSTS, reviews,
                   source_scope=SUPPLEMENT_SCOPE)
    selected = []
    for registry, source_root in ((manifest, root / FIXTURES), (extra, supplement_root)):
        for row in registry["documents"]:
            if row["eligibility_status"] != "TEST_ONLY":
                continue
            if (row["synthetic"] is not True or row["institution"] != "Synthetic" or row["ingestion_status"] != "SUCCESS"
                    or row["exclusion_reasons"] or row["duplicate_of"] or row["conflicts"] or row["risk_flags"]):
                raise ValueError("Source record fails synthetic eligibility checks")
            data = read_local(source_root, Path(row["source_path"]), Limits().file_bytes)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("Approved source bytes changed")
            result = parse_bytes(row["document_id"], row["document_type"], data, Limits())
            if result.status != "SUCCESS":
                raise ValueError(f"Approved fixture parsing did not succeed: {result.status}")
            selected.append((row, result.blocks))
    return selected, digest_json([digest, extra]), len(manifest["documents"]) - sum(
        row["eligibility_status"] == "TEST_ONLY" for row in manifest["documents"]
    )
