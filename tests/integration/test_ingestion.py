import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rag_chatbot.document_input import Limits
from rag_chatbot.document_parsers import inspect_local

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "ingestion"
CONFIG = ROOT / "configs" / "ingestion.yaml"


def parse(name, limits=Limits()):
    return inspect_local(FIXTURES, Path(name), "fictional", limits)


def available(package):
    return importlib.util.find_spec(package) is not None


class ActualParserTests(unittest.TestCase):
    @unittest.skipUnless(available("pdfplumber"), "PDF parser optional dependency unavailable")
    def test_pdf_text_pages_and_table(self):
        result = parse("sample.pdf")
        self.assertEqual((result.status, result.parser_version, result.pages, result.empty_pages),
                         ("SUCCESS", "0.11.9", 3, (2,)))
        self.assertTrue(any("İpek, Işık" in b.raw and b.page == 1 and b.bbox for b in result.blocks))
        self.assertTrue(any(b.article == "EK 2" and b.page == 3 for b in result.blocks))
        self.assertTrue(any((b.row, b.column, b.raw) == (2, 1, "Çizelge") and b.bbox for b in result.blocks))
        self.assertTrue(all(b.printed_label is None for b in result.blocks))

    @unittest.skipUnless(available("pdfplumber"), "PDF parser optional dependency unavailable")
    def test_pdf_scan_password_corruption_and_limit(self):
        scan = parse("scan.pdf")
        self.assertEqual((scan.status, scan.pages, scan.ocr_pages), ("OCR_REQUIRED", 1, (1,)))
        self.assertEqual(parse("locked.pdf").status, "PASSWORD_PROTECTED")
        self.assertEqual(parse("broken.pdf").status, "CORRUPT")
        self.assertEqual(parse("sample.pdf", Limits(pages=2)).status, "LIMIT_EXCEEDED")

    @unittest.skipUnless(available("docx"), "DOCX parser optional dependency unavailable")
    def test_docx_body_order_structure_table_and_errors(self):
        result = parse("sample.docx")
        self.assertEqual((result.status, result.parser_version), ("SUCCESS", "1.2.0"))
        self.assertEqual([b.kind for b in result.blocks],
                         ["heading", "heading", "article", "paragraph", "paragraph", "cell", "cell", "cell", "cell", "article"])
        self.assertEqual(result.blocks[3].references, ("7",))
        self.assertEqual(result.blocks[4].clause, "a")
        self.assertEqual((result.blocks[7].row, result.blocks[7].column, result.blocks[7].raw), (2, 1, "Ölçüm"))
        self.assertEqual(result.blocks[-1].article, "GEÇİCİ 2")
        self.assertTrue(all(b.page is None for b in result.blocks))
        self.assertEqual(parse("empty.docx").status, "EMPTY")
        self.assertEqual(parse("broken.docx").status, "CORRUPT")

    @unittest.skipUnless(available("openpyxl"), "XLSX parser optional dependency unavailable")
    def test_xlsx_sheets_numeric_date_cells_merge_cache_and_errors(self):
        result = parse("sample.xlsx")
        self.assertEqual((result.status, result.parser_version), ("SUCCESS", "3.1.5"))
        self.assertEqual(result.worksheets, ("Kurgusal Ölçüm", "Boş", "İkinci"))
        cells = {(b.row, b.column): b for b in result.blocks if b.worksheet == result.worksheets[0]}
        self.assertEqual((cells[1, 1].raw, cells[1, 1].header), ("Başlık", True))
        self.assertEqual((cells[2, 2].raw, cells[2, 2].value_type), ("2", "int"))
        self.assertTrue(cells[2, 3].raw.startswith("2026-01-01"))
        self.assertEqual((cells[2, 4].formula, cells[2, 4].cached_value), ("=B2+3", "5"))
        self.assertEqual((cells[3, 4].formula, cells[3, 4].cached_value), ("=B2+4", None))
        self.assertEqual(cells[3, 2].raw, "")
        self.assertEqual(cells[4, 2].merged_range, "A4:B4")
        self.assertTrue(all(b.page is None for b in result.blocks))
        self.assertEqual(parse("empty.xlsx").status, "EMPTY")
        self.assertEqual(parse("broken.xlsx").status, "CORRUPT")
        self.assertEqual(parse("sample.xlsx", Limits(rows=2)).status, "LIMIT_EXCEEDED")


class IngestionCLI(unittest.TestCase):
    @staticmethod
    def cli(*args):
        import rag_chatbot

        package_parent = str(Path(rag_chatbot.__file__).resolve().parents[1])
        code = ("import runpy,sys; sys.path.append(sys.argv.pop(1)); "
                "runpy.run_module('rag_chatbot',run_name='__main__')")
        return subprocess.run([sys.executable, "-I", "-B", "-c", code, package_parent, *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True)

    def test_manifest_cli_determinism_and_redacted_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "manifest.json"
            command = ("ingest", "--input", FIXTURES, "--as-of", "2026-12-01",
                       "--reviews", FIXTURES / "reviews.json", "--config", CONFIG)
            first = self.cli(*command, "--manifest-output", output)
            self.assertEqual(first.returncode, 0, first.stderr)
            second = self.cli(*command)
            self.assertEqual(first.stdout, second.stdout)
            rows = json.loads(first.stdout)["documents"]
            by_path = {row["source_path"]: row for row in rows}
            self.assertEqual(by_path["broken.pdf"]["ingestion_status"],
                             "CORRUPT" if available("pdfplumber") else "DEPENDENCY_UNAVAILABLE")
            self.assertEqual(by_path["version-one.txt"]["status"], "CONFLICTING")
            self.assertIn("PERSONAL_DATA_REVIEW", by_path["privacy.txt"]["exclusion_reasons"])
            self.assertNotIn("doldurulmam", first.stdout)
            valid = self.cli("validate-manifest", "--input", output)
            self.assertEqual(json.loads(valid.stdout)["status"], "PASS")
            listing = self.cli("list-documents", "--manifest", output)
            self.assertEqual(len(json.loads(listing.stdout)["documents"]), len(rows))
            rejected = self.cli("validate-manifest", "--input", Path(directory) / "sensitive-value.json")
            self.assertEqual(rejected.returncode, 2)
            self.assertNotIn("sensitive-value", rejected.stderr)

    def test_import_does_not_load_parsers_or_network(self):
        import rag_chatbot

        source = """
import sys
sys.path.append(sys.argv[1])
def guard(event, args):
    if event.startswith(("socket.", "subprocess.")):
        raise AssertionError(event)
sys.addaudithook(guard)
import rag_chatbot.ingestion_cli
import rag_chatbot.acquisition
assert not {"docx","openpyxl","pdfplumber","torch","faiss"}.intersection(sys.modules)
"""
        result = subprocess.run([sys.executable, "-I", "-B", "-c", source,
                                 str(Path(rag_chatbot.__file__).resolve().parents[1])],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
