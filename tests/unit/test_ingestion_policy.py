import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path

from rag_chatbot.acquisition import acquire, normalize_url, public_addresses
from rag_chatbot.corpus import INSTITUTION, Review, ingest, validate_manifest
from rag_chatbot.document_input import LimitExceeded, Limits, check_xml, preflight
from rag_chatbot.document_parsers import inspect_local, parse_bytes
from rag_chatbot.document_structure import Structure

HOSTS = ("oidb.kku.edu.tr",)
AS_OF = date(2026, 12, 1)
URL = "https://oidb.kku.edu.tr/example.pdf"
PDF = b"%PDF-1.7\nsynthetic signature transport test\n"


def archive(entries):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as package:
        for path, value in entries.items():
            package.writestr(path, value)
    return data.getvalue()


class DocumentPolicyTests(unittest.TestCase):
    def test_turkish_structure_and_reference(self):
        s = Structure()
        self.assertEqual(s.block("BİRİNCİ BÖLÜM — Öğrenci").kind, "heading")
        self.assertEqual(s.block("GEÇİCİ MADDE 2 — İpek").article, "GEÇİCİ 2")
        self.assertEqual(s.block("EK MADDE 3 — Örnek").article, "EK 3")
        body = s.block("(1) Bu Yönetmeliğin 7 nci maddesinin ikinci fıkrası")
        self.assertEqual((body.paragraph, body.references), ("1", ("7",)))
        clause = s.block("a) Işık  İpek")
        self.assertEqual((clause.clause, clause.raw, clause.normalized), ("a", "a) Işık  İpek", "a) Işık İpek"))

    def test_local_paths_and_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "safe.txt").write_bytes(b"synthetic")
            for path in (Path("../outside.txt"), Path("missing.txt"), root / "safe.txt"):
                self.assertEqual(inspect_local(root, path, "test", Limits()).status, "CORRUPT")
            self.assertEqual(inspect_local(root, Path("safe.txt"), "test", Limits(file_bytes=3)).status, "LIMIT_EXCEEDED")
        self.assertEqual(parse_bytes("test", "xls", b"\xd0\xcf\x11\xe0", Limits()).status, "UNSUPPORTED")
        self.assertEqual(parse_bytes("test", "pdf", b"not a PDF", Limits()).status, "CORRUPT")
        self.assertEqual(parse_bytes("test", "pdf", b"", Limits()).status, "EMPTY")

    def test_archive_and_xml_limits(self):
        basic = {"[Content_Types].xml": "<Types/>", "word/document.xml": "<doc/>"}
        for name in ("../outside.txt", "C:/outside.txt"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                preflight(archive({**basic, name: "fiction"}), "docx", Limits())
        # The ZIP writer normalizes the Windows separator before writing.
        backslash = archive({**basic, "word/outside.txt": "fiction"}).replace(
            b"word/outside.txt", b"word\\outside.txt"
        )
        with self.assertRaises(ValueError):
            preflight(backslash, "docx", Limits())
        with self.assertRaises(LimitExceeded):
            preflight(archive(basic), "docx", Limits(archive_members=1))
        with self.assertRaises(LimitExceeded):
            preflight(archive({**basic, "word/large.bin": "x" * 3000}), "docx", Limits(compression_ratio=5))
        with self.assertRaises(LimitExceeded):
            preflight(archive(basic), "docx", Limits(expanded_bytes=5))
        for xml in ('<!DOCTYPE doc [<!ENTITY sample "fiction">]><doc>&sample;</doc>',
                    '<Relationships><Relationship TargetMode="External" Target="https://example.invalid"/></Relationships>'):
            with self.assertRaises(ValueError):
                check_xml(xml.encode())
        with self.assertRaises(ValueError):
            check_xml('<?xml version="1.0"?><!DOCTYPE doc><doc/>'.encode("utf-16"))
        with self.assertRaises(LimitExceeded):
            check_xml(b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><mergeCell ref="A1:Z100"/></worksheet>',
                      Limits(rows=5))

    def test_registry_reproducibility_and_rights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in {"a.txt": "MADDE 1", "a-copy.txt": "MADDE 1", "b.txt": "MADDE 2",
                                "privacy.txt": "İmza", "future.txt": "MADDE 5", "unknown.txt": "MADDE 6",
                                "rights.txt": "MADDE 7", "other.txt": "MADDE 8"}.items():
                (root / name).write_text(value, encoding="utf-8")
            official = Review(institution=INSTITUTION, institution_verified=True, title="Fictional title",
                              source_url=URL, source_verification_status="VERIFIED", rights_status="APPROVED",
                              personal_data_status="CLEARED", family_id="family", version="1", status="ACTIVE",
                              effective_from="2025-01-01", effective_evidence="Synthetic review")
            reviews = {
                "a.txt": official, "a-copy.txt": official,
                "b.txt": replace(official, version="2", effective_from="2025-06-01"),
                "privacy.txt": replace(official, family_id="privacy"),
                "future.txt": replace(official, family_id="future", effective_from="2027-01-01"),
                "rights.txt": replace(official, family_id="rights", rights_status="UNKNOWN"),
                "other.txt": replace(official, family_id="other", institution="Fictional Other"),
            }
            manifest = ingest(root, Limits(), AS_OF, HOSTS, reviews)
            self.assertEqual(manifest, ingest(root, Limits(), AS_OF, HOSTS, reviews))
            decoded = json.loads(json.dumps(manifest))
            validate_manifest(decoded, HOSTS)
            rows = {row["source_path"]: row for row in decoded["documents"]}
            self.assertEqual(rows["a.txt"]["sha256"], hashlib.sha256(b"MADDE 1").hexdigest())
            self.assertEqual(rows["a.txt"]["duplicate_of"], rows["a-copy.txt"]["document_id"])
            self.assertNotEqual(rows["a.txt"]["version_id"], rows["b.txt"]["version_id"])
            self.assertEqual(rows["b.txt"]["status"], "CONFLICTING")
            self.assertIn("PERSONAL_DATA_REVIEW", rows["privacy.txt"]["exclusion_reasons"])
            self.assertIn("PROCESSING_RIGHTS_UNVERIFIED", rows["rights.txt"]["exclusion_reasons"])
            self.assertIn("INSTITUTION_UNVERIFIED", rows["other.txt"]["exclusion_reasons"])
            self.assertEqual(rows["future.txt"]["status"], "FUTURE")
            self.assertEqual(rows["unknown.txt"]["status"], "UNKNOWN")
            rows["future.txt"]["eligibility_status"] = "ELIGIBLE"
            with self.assertRaises(ValueError):
                validate_manifest(decoded, HOSTS)

    def test_effective_period_boundaries_and_separate_rights(self):
        with self.assertRaises(ValueError):
            Review(effective_from="2026-01-01", effective_to="2025-01-01")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "old.txt").write_bytes(b"fiction old")
            (root / "new.txt").write_bytes(b"fiction new")
            current = Review(institution=INSTITUTION, institution_verified=True, source_url=URL,
                             source_verification_status="VERIFIED", title="Fictional title", family_id="cfg",
                             version="2", status="ACTIVE", effective_from="2026-12-01",
                             effective_evidence="Synthetic review", rights_status="APPROVED",
                             redistribution_status="DENIED", personal_data_status="CLEARED")
            old = replace(current, version="1", effective_from="2026-01-01", effective_to="2026-12-01")
            result = ingest(root, Limits(), AS_OF, HOSTS, {"old.txt": old, "new.txt": current})
            self.assertEqual([row["eligibility_status"] for row in result["documents"]], ["ELIGIBLE", "EXCLUDED"])
            self.assertEqual(result["documents"][0]["redistribution_status"], "DENIED")


class FakeResponse:
    def __init__(self, *, status=200, headers=None, peer_ip="1.1.1.1", chunks=(PDF,)):
        self.status = status
        self.headers = {"Content-Type": "application/pdf"} if headers is None else headers
        self.peer_ip = peer_ip
        self.content = chunks
        self.closed = False

    def chunks(self, size):
        for chunk in self.content:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def close(self):
        self.closed = True


class FakeTransport:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return next(self.responses)


class AcquisitionTests(unittest.TestCase):
    def run_acquire(self, transport, *, limits=Limits(), redirects=3, addresses=("1.1.1.1",)):
        return acquire(URL, HOSTS, limits, enabled=True, resolver=lambda _: addresses,
                       transport=transport, redirects=redirects)

    def test_url_and_addresses(self):
        self.assertEqual(normalize_url("https://OIDB.KKU.EDU.TR:443/example.pdf", HOSTS), URL)
        for url in ("http://oidb.kku.edu.tr/a", "https://oidb.kku.edu.tr.evil.invalid/a",
                    "https://user@oidb.kku.edu.tr/a", "https://oidb.kku.edu.tr:8443/a",
                    "https://oidb.kku.edu.tr/%2e%2e/x", "https://localhost/x"):
            with self.assertRaises(ValueError):
                normalize_url(url, HOSTS)
        for address in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "fe80::1",
                        "::ffff:127.0.0.1", "fc00::1", "224.0.0.1", "64:ff9b::a00:1"):
            with self.assertRaises(ValueError):
                public_addresses((address,))
        self.assertEqual(public_addresses(("2606:4700:4700::1111",)), ("2606:4700:4700::1111",))

    def test_redirect_pin_and_hash(self):
        first = FakeResponse(status=302, headers={"Location": "/other.pdf"})
        second = FakeResponse(headers={"Content-Type": "application/pdf; charset=binary", "Content-Length": str(len(PDF))})
        transport = FakeTransport(first, second)
        result = self.run_acquire(transport)
        self.assertTrue(first.closed and second.closed)
        self.assertEqual(result.sha256, hashlib.sha256(PDF).hexdigest())
        self.assertEqual(result.filename, result.sha256 + ".pdf")
        for _, kwargs in transport.calls:
            self.assertEqual(kwargs, {"ip": "1.1.1.1", "connect_timeout": 5, "read_timeout": 10})
        for redirect in ("https://evil.invalid/p.pdf", "//127.0.0.1/p.pdf"):
            with self.assertRaises(ValueError):
                self.run_acquire(FakeTransport(FakeResponse(status=302, headers={"Location": redirect})))
        with self.assertRaises(ValueError):
            self.run_acquire(FakeTransport(FakeResponse(status=301, headers={"Location": "/again.pdf"})), redirects=0)
        with self.assertRaises(ValueError):
            self.run_acquire(FakeTransport(FakeResponse(peer_ip="8.8.8.8")))

    def test_limits_invalid_content_timeout_and_default_off(self):
        with self.assertRaises(ValueError):
            acquire(URL, HOSTS, Limits())
        with self.assertRaises(ValueError):
            self.run_acquire(FakeTransport(), addresses=("1.1.1.1", "127.0.0.1"))
        for response in (FakeResponse(headers={"Content-Type": "text/html"}),
                         FakeResponse(chunks=(b"invalid",)),
                         FakeResponse(headers={"Content-Type": "application/pdf", "Content-Length": "1"})):
            with self.assertRaises(ValueError):
                self.run_acquire(FakeTransport(response))
        for response in (FakeResponse(), FakeResponse(headers={"Content-Type": "application/pdf", "Content-Length": "100"})):
            with self.assertRaises(LimitExceeded):
                self.run_acquire(FakeTransport(response), limits=Limits(file_bytes=10))
        timed = FakeResponse(chunks=(TimeoutError("fake timeout"),))
        with self.assertRaises(TimeoutError):
            self.run_acquire(FakeTransport(timed))
        self.assertTrue(timed.closed)
