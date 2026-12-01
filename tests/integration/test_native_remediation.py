import importlib.util
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

from rag_chatbot.advanced_chunks import Strategy, build_chunks
from rag_chatbot.embedding_providers import HashProvider
from rag_chatbot.embeddings import HashEmbedder
from rag_chatbot.index_lifecycle import Index, validate_index
from rag_chatbot.indexing_corpus import load_development
from rag_chatbot.retrieval_engine import candidates
from rag_chatbot.schemas import Chunk, content_digest
from rag_chatbot.vectorstore import FaissDense

ROOT = Path(__file__).resolve().parents[2]
NATIVE = all(importlib.util.find_spec(name) for name in ("faiss", "numpy", "pdfplumber", "docx", "openpyxl"))


@unittest.skipUnless(NATIVE, "Native remediation requires the document and FAISS profiles")
class NativeRemediationTests(unittest.TestCase):
    def test_filtered_native_index_parity_and_manifest(self):
        import faiss
        import numpy as np

        config = json.loads((ROOT / "configs/indexing.yaml").read_text())
        sources, digest, _ = load_development(ROOT, config)
        chunks = build_chunks(sources, Strategy("article", 500, 50))
        provider = HashProvider(config["dimension"])
        flat = Index(chunks, digest, provider, config, backend="faiss")
        reference = Index(chunks, digest, provider, config)
        self.assertIsInstance(flat.dense, faiss.IndexFlatIP)
        self.assertEqual(flat.dense.metric_type, faiss.METRIC_INNER_PRODUCT)
        self.assertEqual(flat.dense.ntotal, len(flat.rows))
        self.assertEqual(flat.manifest["chunk_ids"], list(flat.by_id))
        self.assertTrue(all(math.isclose(math.hypot(*vector), 1.0) for vector in flat.vectors))
        matrix = flat.dense.reconstruct_n(0, len(flat.rows))
        self.assertEqual(matrix.dtype, np.float32)
        self.assertTrue(matrix.flags.c_contiguous)
        np.testing.assert_allclose(matrix, np.asarray(flat.vectors, dtype=np.float32))
        allowed = candidates(flat.rows, {"document_type": "txt"})
        question = "gümüş zarf"
        for method in ("dense", "sparse", "hybrid"):
            with self.subTest(method):
                left = flat.search(question, method=method, allowed_ids=allowed, limit=2)
                right = reference.search(question, method=method, allowed_ids=allowed, limit=2)
                self.assertEqual([hit.chunk_id for hit in left], [hit.chunk_id for hit in right])
                self.assertEqual(len(left), 2 if method != "sparse" else 1)
                for native, python in zip(left, right, strict=True):
                    self.assertIn(native.chunk_id, allowed)
                    self.assertAlmostEqual(native.score, python.score, places=6)
        self.assertEqual(flat.search(question, allowed_ids=set()), ())
        with self.assertRaises(ValueError):
            flat.search(question, allowed_ids={"fabricated"})
        with self.assertRaises(ValueError):
            validate_index(flat.manifest, flat.manifest | {"vector_count": 0})
        validate_index(flat.manifest, Index(chunks, digest, provider, config, backend="faiss").manifest)

        tied_text = "Akademik kayıt"
        tied = tuple(Chunk(key, key, tied_text, content_digest(tied_text)) for key in ("b", "a"))
        self.assertEqual(FaissDense(tied, HashEmbedder(8)).search(tied_text, limit=1)[0].chunk_id, "a")

        class InvalidQuery(HashEmbedder):
            def embed(self, texts):
                return tuple((float("inf"),) * self.dimension if text == "invalid" else vector
                             for text, vector in zip(texts, super().embed(texts), strict=True))

        with self.assertRaises(ValueError):
            FaissDense(tied, InvalidQuery(8)).search("invalid", limit=2)

    def test_native_cli_builds_and_retrieves(self):
        def run(*args):
            proc = subprocess.run([sys.executable, "-IB", "-m", "rag_chatbot", *args], cwd=ROOT,
                                  capture_output=True, text=True, check=True)
            return json.loads(proc.stdout)

        baseline = run("build-index", "--backend", "faiss")
        manifest = run("build-vector-index", "--backend", "faiss")
        result = run("retrieve", "--backend", "faiss", "--config", "configs/retrieval-remediation.yaml",
                     "--question", "Gümüş zarf", "--filter", "document_type=txt")
        improved = run("retrieve", "--backend", "faiss", "--config", "configs/retrieval-part-06-6.yaml",
                       "--question", "Word örneğinin birinci maddesi hangi numaralı maddeye gönderme yapar?")
        self.assertEqual(baseline["index"]["dense_backend"], "FAISS_INDEX_FLAT_IP")
        self.assertEqual(manifest["dense_backend"], "FAISS")
        self.assertEqual(result["dense_backend"], "FAISS")
        self.assertEqual(result["status"], "EVIDENCE_SELECTED")
        self.assertTrue(all(row["chunk_id"] in manifest["chunk_ids"] for row in result["evidence"]))
        self.assertEqual(improved["query_derived_filters"], {"document_type": "docx"})
        self.assertEqual(improved["status"], "EVIDENCE_SELECTED")
