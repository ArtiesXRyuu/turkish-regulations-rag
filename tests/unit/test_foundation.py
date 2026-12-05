import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

from rag_chatbot.chunking import chunk_text
from rag_chatbot.config import Runtime, load_runtime
from rag_chatbot.generation import Generator
from rag_chatbot.ingestion import read_fixture
from rag_chatbot.preprocessing import article_headings, normalize
from rag_chatbot.retrieval import Retriever
from rag_chatbot.schemas import Chunk, DocumentMetadata, IndexMetadata, content_digest

PROJECT = Path(__file__).resolve().parents[2]
FIXTURES = PROJECT / "tests" / "fixtures"


class FoundationTests(unittest.TestCase):
    def test_unicode_and_whitespace(self):
        text = read_fixture(FIXTURES, Path("fictional-regulation.txt"))
        cleaned = normalize(text)
        self.assertIn("İpek, Işık, ıç, ş, ğ, ö, ü, ç; örnek sayı 1.", cleaned)
        self.assertNotIn("  ", cleaned)
        self.assertNotIn("\n\n\n", cleaned)
        self.assertEqual(normalize("A\r\nB\rC"), "A\nB\nC")

    def test_article_headings_and_metadata(self):
        text = read_fixture(FIXTURES, Path("fictional-regulation.txt"))
        self.assertEqual([label for _, label in article_headings(text)], ["1", "2", "3"])
        self.assertEqual(article_headings("Bir Madde 9\nMADDE 12/A — Ek")[-1][1], "12/A")
        chunks = chunk_text("fixture", text)
        self.assertEqual([chunk.article for chunk in chunks], [None, "1", "2", "3"])
        self.assertTrue(all(chunk.page is None for chunk in chunks))
        self.assertEqual(chunks, chunk_text("fixture", text))

    def test_character_limit_and_exact_overlap(self):
        text = "MADDE 1\n" + "ş" * 1100
        chunks = chunk_text("fixture", text, page=2)
        self.assertEqual(len(chunks[0].text), 500)
        for left, right in zip(chunks, chunks[1:]):
            self.assertEqual(left.text[-50:], right.text[:50])
        self.assertTrue(all(len(chunk.text) <= 500 and chunk.page == 2 for chunk in chunks))
        rebuilt = chunks[0].text + "".join(chunk.text[50:] for chunk in chunks[1:])
        self.assertEqual(rebuilt, text)
        self.assertEqual(len(chunk_text("fixture", "ö" * 500)), 1)

    def test_empty_and_invalid_input(self):
        self.assertEqual(chunk_text("fixture", " \n "), ())
        with self.assertRaises(ValueError):
            chunk_text("", "text")
        with self.assertRaises(TypeError):
            normalize(None)

    def test_metadata_validation(self):
        args = ("fiction", "Synthetic", "Fictional regulation", "0" * 64, "txt", "fixture")
        self.assertIsNone(DocumentMetadata(*args).effective_from)
        with self.assertRaises(ValueError):
            DocumentMetadata(*args, effective_from=date(2026, 2, 1), effective_to=date(2026, 1, 1))
        with self.assertRaises(ValueError):
            Chunk("id", "doc", "text", "0" * 64)
        with self.assertRaises(ValueError):
            Chunk("id", "doc", "text", content_digest("text"), page=0)
        with self.assertRaises(ValueError):
            IndexMetadata("model", 0, "cosine", "v1")

    def test_config(self):
        path = PROJECT / "configs" / "baseline.yaml"
        self.assertEqual(load_runtime(path), Runtime())
        data = json.loads(path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            invalid = Path(temp) / "invalid.yaml"
            for field, value in (("device", "cuda"), ("real_models", True), ("chunk_overlap", 500), ("chunk_size", True)):
                invalid.write_text(json.dumps({**data, "runtime": {**data["runtime"], field: value}}), encoding="utf-8")
                with self.subTest(field=field), self.assertRaises(ValueError):
                    load_runtime(invalid)

    def test_fixture_boundaries(self):
        for path in (Path("../secret.txt"), Path("fake.pdf"), FIXTURES / "fictional-regulation.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                read_fixture(FIXTURES, path)
        with self.assertRaises(FileNotFoundError):
            read_fixture(FIXTURES, Path("missing.txt"))
        with self.assertRaises(ValueError):
            read_fixture(FIXTURES, Path("fictional-regulation.txt"), max_bytes=10)
        with tempfile.TemporaryDirectory() as temp:
            local = Path(temp)
            (local / "empty.txt").write_bytes(b"")
            (local / "broken.txt").write_bytes(b"\xff")
            self.assertEqual(chunk_text("empty", read_fixture(local, Path("empty.txt"))), ())
            with self.assertRaises(UnicodeError):
                read_fixture(local, Path("broken.txt"))

    def test_cli(self):
        command = [sys.executable, "-I", "-m", "rag_chatbot"]
        result = subprocess.run([*command, "--help"], capture_output=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--check-config", result.stdout)
        result = subprocess.run([*command, "--check-config", str(PROJECT / "configs" / "baseline.yaml")], capture_output=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("500/50", result.stdout)

    def test_imports_have_no_external_side_effects(self):
        script = """
import importlib
import sys

def audit(event, args):
    if event.startswith(("socket.", "subprocess.")):
        raise AssertionError(event)
    if event == "import" and args[0].split(".")[0] in {"torch", "transformers", "faiss", "gradio"}:
        raise AssertionError(args[0])
    if event == "open" and isinstance(args[0], str):
        if args[2] & 3 or not args[0].endswith((".py", ".pyc", ".pyd", ".so")):
            raise AssertionError(args[0])

for name in ("argparse", "json", "dataclasses", "pathlib", "hashlib",
             "urllib.parse", "unicodedata", "typing", "stat"):
    importlib.import_module(name)
sys.addaudithook(audit)
importlib.import_module("rag_chatbot")
for name in ("__main__", "cli", "config", "schemas", "chunking",
             "preprocessing", "ingestion", "retrieval", "generation"):
    importlib.import_module("rag_chatbot." + name)
"""
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run(
                [sys.executable, "-IB", "-c", script], cwd=temp,
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_retrieval_and_generation_contracts_with_doubles(self):
        expected = chunk_text("fixture", "MADDE 1 — Örnek")

        class FixedRetriever:
            def retrieve(self, query: str, *, limit: int) -> tuple[Chunk, ...]:
                return expected[:limit] if query else ()

        class FixedGenerator:
            def generate(self, question: str, evidence: tuple[Chunk, ...]) -> str:
                return evidence[0].text if question and evidence else "Bilmiyorum"

        retriever: Retriever = FixedRetriever()
        generator: Generator = FixedGenerator()
        self.assertEqual(generator.generate("Örnek?", retriever.retrieve("Örnek?", limit=1)), expected[0].text)
        self.assertEqual(generator.generate("Örnek?", ()), "Bilmiyorum")
