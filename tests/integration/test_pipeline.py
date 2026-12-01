import importlib.util
import json
import subprocess
import sys
import unittest
from importlib.metadata import version
from pathlib import Path

from rag_chatbot.embeddings import HashEmbedder
from rag_chatbot.pipeline import Pipeline, Quote
from rag_chatbot.vectorstore import FaissDense

PROJECT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT / "configs" / "baseline.yaml"
FIXTURES = PROJECT / "tests" / "fixtures" / "baseline"


class PipelineIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = Pipeline(FIXTURES, CONFIG, backend="python-test-double")

    def test_known_unknown_and_multisource(self):
        known = self.pipeline.answer("MADDE 2 Zümrüt kartı nedir?")
        self.assertEqual(known["status"], "ANSWERED")
        library = next(doc for doc in self.pipeline.fixtures["documents"] if doc["path"] == "library.txt")
        self.assertEqual(known["sources"][0]["chunk_id"], library["chunk_ids"][-1])
        self.assertEqual(known["sources"][0]["document_id"], library["document_id"])
        self.assertEqual(known["sources"][0]["article"], "2")
        self.assertEqual(known["generation_mode"], "TEST_DOUBLE")
        self.assertEqual(known["answer"], known["sources"][0]["quote"])
        multiple = self.pipeline.answer("Zümrüt ve Kehribar")
        self.assertEqual(multiple["status"], "ANSWERED")
        self.assertEqual({source["title"] for source in multiple["sources"]}, {"Kurgusal Atölye", "Kurgusal Kütüphane"})
        for question in ("", "Mars yörüngesi nedir?", "Zümrüt ve pasaport nedir?", "MADDE 3 Zümrüt nedir?"):
            result = self.pipeline.answer(question)
            self.assertEqual(result["status"], "INSUFFICIENT_EVIDENCE")
            self.assertEqual(result["sources"], [])

    def test_reproducibility_and_modes(self):
        again = Pipeline(FIXTURES, CONFIG, backend="python-test-double")
        self.assertEqual(self.pipeline.manifest(), again.manifest())
        self.assertEqual(self.pipeline.answer("Kehribar"), again.answer("Kehribar"))
        for method in ("dense", "sparse", "hybrid"):
            hits = self.pipeline.retrieve("Kehribar", method)
            self.assertTrue(hits)
            self.assertTrue(all(hit.chunk_id in self.pipeline.chunks for hit in hits))
            if method != "hybrid":
                self.assertEqual(set(dict(hits[0].ranks)), {method})
        sparse = self.pipeline.retrieve("Kehribar", "sparse")
        workshop = self.pipeline.fixtures["documents"][1]
        self.assertEqual([hit.chunk_id for hit in sparse], [workshop["chunk_ids"][-1]])
        first, second = self.pipeline.fixtures["documents"][2:4]
        self.assertEqual(first["sha256"], second["sha256"])
        self.assertNotEqual(first["document_id"], second["document_id"])
        self.assertFalse(set(first["chunk_ids"]) & set(second["chunk_ids"]))
        self.assertFalse(self.pipeline.fixtures["documents"][-1]["chunk_ids"])

    def test_fabricated_source_returns_error(self):
        class ForgedGenerator:
            def quote(self, question, evidence):
                return (Quote("outside-context", "uydurma"),)

        pipeline = Pipeline(FIXTURES, CONFIG, backend="python-test-double", generator=ForgedGenerator())
        result = pipeline.answer("Zümrüt")
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["sources"], [])

    def test_cli_build_query_and_cross_process_rebuild(self):
        def run(*args):
            result = subprocess.run([sys.executable, "-I", "-m", "rag_chatbot", *args],
                                    cwd=PROJECT, check=True, text=True, capture_output=True)
            return json.loads(result.stdout)

        first = run("build-index")
        self.assertEqual(first, run("build-index"))
        self.assertEqual(first["index"], self.pipeline.manifest())
        result = run("query", "--question", "Kehribar")
        self.assertEqual(result["status"], "ANSWERED")
        self.assertEqual(result["dense_backend"], "PYTHON_DOT_PRODUCT_TEST_DOUBLE")

    def test_pipeline_import_remains_offline(self):
        code = """
import sys
def guard(event, args):
    if event.startswith(('socket.', 'subprocess.')):
        raise AssertionError(event)
    if event == 'open' and isinstance(args[0], str):
        if args[2] & 3 or args[0].endswith(('.txt', '.yaml', '.json', '.faiss')):
            raise AssertionError(args[0])
sys.addaudithook(guard)
import rag_chatbot.pipeline
assert not {'faiss', 'numpy', 'torch', 'transformers', 'gradio'}.intersection(sys.modules)
"""
        subprocess.run([sys.executable, "-IB", "-c", code], check=True)


@unittest.skipUnless(importlib.util.find_spec("faiss") and importlib.util.find_spec("numpy"),
                     "BLOCKED: native faiss-cpu and NumPy are unavailable")
class NativeFaissIntegration(unittest.TestCase):
    def test_native_package_index_mapping_and_reproducibility(self):
        import faiss

        self.assertTrue(version("faiss-cpu"))
        self.assertEqual(faiss.__version__, version("faiss-cpu"))
        pipeline = Pipeline(FIXTURES, CONFIG, backend="faiss")
        self.assertIsInstance(pipeline.dense.index, faiss.IndexFlatIP)
        hits = pipeline.retrieve("Kehribar fişi", "dense")
        self.assertEqual(len(hits), 4)
        workshop = pipeline.fixtures["documents"][1]
        self.assertEqual(hits[0].chunk_id, workshop["chunk_ids"][-1])
        self.assertEqual(hits, Pipeline(FIXTURES, CONFIG, backend="faiss").retrieve("Kehribar fişi", "dense"))
        self.assertEqual(pipeline.answer("Kehribar", "hybrid")["status"], "ANSWERED")

    def test_native_empty_index_and_dimension_validation(self):
        self.assertEqual(FaissDense((), HashEmbedder(8)).search("örnek", limit=1), ())

        class InvalidEmbedder:
            dimension = 8
            def embed(self, texts):
                return tuple((0.,) for _ in texts)

        index = FaissDense((), InvalidEmbedder())
        with self.assertRaises(ValueError):
            index.search("örnek", limit=1)
