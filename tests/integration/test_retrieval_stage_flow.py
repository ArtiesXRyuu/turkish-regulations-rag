import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARSERS = all(importlib.util.find_spec(name) for name in ("pdfplumber", "docx", "openpyxl"))


class RetrievalFlow(unittest.TestCase):
    def cli(self, *args):
        import rag_chatbot

        site = str(Path(rag_chatbot.__file__).resolve().parents[1])
        code = "import sys,runpy;sys.path.append(sys.argv.pop(1));runpy.run_module('rag_chatbot',run_name='__main__')"
        result = subprocess.run([sys.executable, "-IB", "-c", code, site, *args], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    @unittest.skipUnless(PARSERS, "Bundled document parsers required")
    def test_frozen_ablation_counts_and_pretrained_blocker(self):
        result = self.cli("evaluate-retrieval")
        self.assertEqual((result["sources"], result["chunks"], result["question_count"]), (7, 17, 34))
        self.assertEqual(result["profiles"]["reranker_pretrained"]["status"], "BLOCKED")
        self.assertNotIn("ranking_metrics", result["profiles"]["reranker_pretrained"])
        self.assertEqual(result["profiles"]["reranker_test_double"]["reranker_applied"], 34)
        self.assertEqual(result["profiles"]["hybrid"]["abstention"]["expected"], 4)
        self.assertEqual(result["profiles"]["hybrid"]["abstention"]["actual"], 4)
        self.assertEqual(result["profiles"]["pool50"]["counts"]["dense_capacity"]["max"], 17)
        self.assertEqual(result["profiles"]["pool50"]["counts"]["requested_dense"]["max"], 50)
        self.assertEqual(result["profiles"]["hybrid"]["remaining_queries_ms"]["total_ms"]["n"], 33)
        self.assertEqual(result["profiles"]["hybrid"]["multi_source_complete"]["count"], 1)

    @unittest.skipUnless(PARSERS, "Bundled document parsers required")
    def test_source_identity_and_no_fallback_for_empty_authorized_set(self):
        result = self.cli("retrieve", "--question", "Pirinç pul", "--mode", "bm25",
                          "--filter", "document_type=txt")
        self.assertEqual(result["status"], "EVIDENCE_SELECTED")
        self.assertEqual(result["query"]["original"], "Pirinç pul")
        self.assertEqual(result["evidence"][0]["source_path"], "graduation.txt")
        context = result["context"][0]
        self.assertEqual(result["evidence"][0]["chunk_id"], context["chunk_id"])
        # A chunk may intersect more than one article. The cited phrase must
        # belong to article 8 even when the scalar article field is null.
        start = context["source_span"][0] + context["text"].index("pirinç pul")
        self.assertTrue(any(location["article"] == "8" and location["span"][0] <= start
                            and start + len("pirinç pul") <= location["span"][1]
                            for location in result["evidence"][0]["locations"]))
        empty = self.cli("retrieve", "--question", "Pirinç pul", "--filter", "institution=Other")
        self.assertEqual(empty["status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(empty["pool"], [])

    def test_import_offline(self):
        import rag_chatbot

        site = str(Path(rag_chatbot.__file__).resolve().parents[1])
        code = """
import sys
sys.path.append(sys.argv[1])
def guard(event, args):
    if event.startswith(("socket.", "subprocess.")):
        raise AssertionError(event)
sys.addaudithook(guard)
import rag_chatbot.retrieval_cli
assert not {"torch","transformers","faiss","numpy"}.intersection(sys.modules)
"""
        result = subprocess.run([sys.executable, "-IB", "-c", code, site], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
