import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

from rag_chatbot.advanced_chunks import Strategy, build_chunks
from rag_chatbot.embedding_providers import HashProvider
from rag_chatbot.index_lifecycle import Index, validate_index
from rag_chatbot.indexing_corpus import load_development, read_json

ROOT = Path(__file__).resolve().parents[2]


class CorpusIndexIntegration(unittest.TestCase):
    def cli(self, *arguments):
        import rag_chatbot

        site = str(Path(rag_chatbot.__file__).resolve().parents[1])
        bootstrap = "import sys,runpy;sys.path.append(sys.argv.pop(1));runpy.run_module('rag_chatbot',run_name='__main__')"
        result = subprocess.run([sys.executable, "-IB", "-c", bootstrap, site, *arguments],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    @unittest.skipUnless(importlib.util.find_spec("pdfplumber") and importlib.util.find_spec("docx")
                         and importlib.util.find_spec("openpyxl"), "Bundled document parsers required")
    def test_cli_approved_sources_and_fixed_development_set(self):
        output = self.cli("evaluate-embeddings")
        self.assertEqual(output["source_count"], 7)
        self.assertEqual(output["part04_records_excluded"], 14)
        self.assertEqual(output["provider"]["provider"], "HASH_TEST_DOUBLE")
        self.assertTrue(all(row["answerable_count"] == 30 and row["excluded_count"] == 4 for row in output["profiles"]))
        filtered = self.cli("query-index", "--question", "Çizelge", "--strategy", "parent-child",
                            "--filter", "document_type=xlsx", "--parent-budget", "500")
        self.assertTrue(filtered["records"])
        self.assertTrue(all(row["document_type"] == "xlsx" for row in filtered["records"]))
        self.assertLessEqual(sum(len(row["text"]) for row in filtered["expanded"]), 500)

    @unittest.skipUnless(importlib.util.find_spec("pdfplumber") and importlib.util.find_spec("docx")
                         and importlib.util.find_spec("openpyxl"), "Bundled document parsers required")
    def test_approved_manifest_and_reproducible_index(self):
        config, _ = read_json(ROOT, Path("configs/indexing.yaml"))
        sources, digest, excluded = load_development(ROOT, config)
        self.assertEqual(excluded, 14)
        self.assertTrue(all(row["eligibility_status"] == "TEST_ONLY" for row, _ in sources))
        strategy = Strategy("article", 500, 50)
        one = Index(build_chunks(sources, strategy), digest, HashProvider(128), config)
        second = Index(build_chunks(list(reversed(sources)), strategy), digest, HashProvider(128), config)
        validate_index(one.manifest, second.manifest)
        with self.assertRaises(ValueError):
            load_development(ROOT, {**config, "part04_manifest_sha256": "a" * 64})

    def test_index_imports_do_not_load_models_or_network(self):
        import rag_chatbot

        site = str(Path(rag_chatbot.__file__).resolve().parents[1])
        code = """
import sys
sys.path.append(sys.argv[1])
def guard(event, args):
    if event.startswith(("socket.", "subprocess.")):
        raise AssertionError(event)
sys.addaudithook(guard)
import rag_chatbot.indexing_cli
assert not {"torch","transformers","faiss","numpy"}.intersection(sys.modules)
"""
        result = subprocess.run([sys.executable, "-IB", "-c", code, site], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
