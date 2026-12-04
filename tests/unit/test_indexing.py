import copy
import hashlib
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from rag_chatbot.advanced_chunks import Strategy, build_chunks, expand_parents, project, validate_links
from rag_chatbot.development_eval import scores
from rag_chatbot.document_input import read_local
from rag_chatbot.document_structure import Structure
from rag_chatbot.embedding_providers import HashProvider, LocalSafetensorProvider, ModelSpec, checked_vector
from rag_chatbot.index_lifecycle import Index, VectorCache, activate, changes, validate_index
from rag_chatbot.schemas import content_digest
from rag_chatbot.synthetic import digest_json


CONFIG = {"corpus_profile": "SYNTHETIC_TEST_ONLY", "dimension": 128, "dense_k": 4,
          "sparse_k": 4, "final_k": 8, "rrf_constant": 60, "dense_weight": .7, "sparse_weight": .3}


def fixture(name="one.txt", term="Pirinç", version="v1"):
    state = Structure()
    blocks = (state.block("MADDE 1 — Türkçe", page=2),
              state.block("(1) " + "uzun metin " * 120 + term, page=2),
              state.block("a) Işık ıhlamur", page=2),
              state.block("Başlık", "cell", table="t1", row=1, column=1, header=True, page=2),
              state.block("Çizelge", "cell", table="t1", row=2, column=1, page=2),
              state.block("6", "cell", table="t1", row=2, column=2, page=2),
              state.block("EK MADDE 2 — Son", page=3))
    row = {"document_id": name, "source_path": name, "version_id": version, "title": "Synthetic",
           "sha256": content_digest(project(blocks)[0]), "institution": "Synthetic",
           "document_type": "txt", "status": "UNKNOWN", "effective_from": None, "effective_to": None,
           "source_url": None, "eligibility_status": "TEST_ONLY", "synthetic": True}
    return row, blocks


def make(sources, name="article", provider=None, cache=None):
    params = (500, 50) if name == "article" else (8, 2)
    manifest = build_chunks(sources, Strategy(name, *params))
    return Index(manifest, digest_json([row for row, _ in sources]), provider or HashProvider(128), CONFIG, cache=cache)


class ChunkTests(unittest.TestCase):
    def test_frozen_baseline_budget_and_repeatability(self):
        source = fixture()
        strategy = Strategy("article", 500, 50)
        left = build_chunks([source], strategy)
        self.assertEqual(left, build_chunks([source], strategy))
        self.assertIsNone(left["tokenizer"])
        parts = left["chunks"]
        self.assertTrue(all(0 < len(row["text"]) <= 500 for row in parts))
        self.assertEqual(parts[0]["text"][-50:], parts[1]["text"][:50])
        self.assertEqual(parts[0]["page"], 2)
        self.assertTrue(any(location["article"] == "EK 2" for row in parts for location in row["locations"]))

    def test_token_limit_overlap_and_empty_input(self):
        source = fixture()
        manifest = build_chunks([source], Strategy("token", 8, 2))
        rows = manifest["chunks"]
        self.assertTrue(manifest["tokenizer"]["is_test_double"])
        self.assertTrue(all(row["token_count"] <= 8 for row in rows))
        self.assertEqual(rows[0]["text"].split()[-2:], rows[1]["text"].split()[:2])
        self.assertEqual(build_chunks([(source[0], ())], Strategy("token", 8, 2))["chunks"], [])
        with self.assertRaises(ValueError):
            Strategy("token", 5, 5)

        class BadOffsets:
            identity = revision = "bad"
            def offsets(self, text):
                return ((0, 1),)

        with self.assertRaises(ValueError):
            build_chunks([source], Strategy("token", 8, 2), BadOffsets())

    def test_parent_child_spans_and_expansion_budget(self):
        manifest = build_chunks([fixture()], Strategy("parent-child", 8, 2))
        parents = manifest["parents"]
        rows = manifest["chunks"]
        self.assertTrue(any(row["clause"] == "a" for row in rows))
        long_parent = next(parent for parent in parents if len(parent["text"]) > 500)
        child = next(row for row in rows if row["parent_id"] == long_parent["chunk_id"])
        self.assertEqual(expand_parents([child], parents, len(child["text"])), [child])
        self.assertEqual(expand_parents([child], parents, len(long_parent["text"])), [long_parent])
        row = next(row for row in rows if row["table_id"] == "t1" and row["row"] == 2)
        self.assertEqual([loc["column"] for loc in row["locations"]], [1, 2])
        self.assertTrue(any(loc["header"] for parent in parents if parent["chunk_id"] == row["parent_id"]
                            for loc in parent["locations"]))
        for corrupt in (row | {"parent_id": "missing"}, row | {"document_id": "other"}):
            with self.assertRaises(ValueError):
                validate_links([corrupt], parents)

    def test_identity_changes_and_eligibility_guard(self):
        self.assertNotEqual(make([fixture("a.txt")]).manifest["chunk_ids"],
                            make([fixture("b.txt")]).manifest["chunk_ids"])
        self.assertNotEqual(make([fixture()]).manifest["chunk_ids"],
                            make([fixture(version="v2")]).manifest["chunk_ids"])
        self.assertNotEqual(make([fixture()]).manifest["chunk_ids"], make([fixture()], "token").manifest["chunk_ids"])
        record, blocks = fixture()
        with self.assertRaises(ValueError):
            make([(record | {"eligibility_status": "ELIGIBLE", "synthetic": False}, blocks)])


class IndexTests(unittest.TestCase):
    def test_embeddings_and_model_compatibility(self):
        provider = HashProvider(128)
        self.assertEqual(provider.embed_documents(("İPEK", "")),
                         (provider.embed_query("ipek"), (0.0,) * 128))
        self.assertAlmostEqual(math.hypot(*provider.embed_query("İpek")), 1)
        for invalid in ((0,), (float("nan"),) * 128, (float("inf"),) * 128, (1.0,) * 128):
            with self.assertRaises(ValueError):
                checked_vector(invalid, provider.spec)
        for incompatible in ({"metric": "l2"}, {"normalization": "none"}):
            with self.assertRaises(ValueError):
                replace(provider.spec, **incompatible)
        with self.assertRaises(ValueError):
            make([fixture()], provider=HashProvider(32))
        with self.assertRaises(ValueError):
            LocalSafetensorProvider(Path("."), provider.spec, {}, enabled=False)

    def test_local_model_revision_and_artifact_hash_mismatch_fail_closed(self):
        spec = ModelSpec(
            "LOCAL_PRETRAINED", "dbmdz/bert-base-turkish-cased",
            "b6e1de16c983e0f2c70664591ea3f22810072608", 768,
            "dbmdz/bert-base-turkish-cased", "b6e1de16c983e0f2c70664591ea3f22810072608",
            512, "mean",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inventory = {
                "config.json": hashlib.sha256(b"{}").hexdigest(),
                "model.safetensors": "18e29c6c61a046ab18fa48aeec3dce1285b09c5648d9ba68da1474940b9a9fcd",
                "vocab.txt": hashlib.sha256(b"test").hexdigest(),
            }
            (root / "config.json").write_bytes(b"{}")
            (root / "model.safetensors").write_bytes(b"not reviewed weights")
            (root / "vocab.txt").write_bytes(b"test")
            with self.assertRaisesRegex(ValueError, "Unverified local model inventory"):
                LocalSafetensorProvider(root, spec, inventory, enabled=True)
            from rag_chatbot.model_inventory import MODELS, artifact_hashes

            reviewed = artifact_hashes(MODELS["bert"]["files"])
            (root / "tokenizer_config.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Unexpected model artifact size"):
                LocalSafetensorProvider(root, spec, reviewed, enabled=True)
            with self.assertRaisesRegex(ValueError, "Unapproved model snapshot"):
                LocalSafetensorProvider(root, replace(spec, revision="0" * 40), inventory, enabled=True)

    def test_cache_hit_miss_corruption_and_mode_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provider = HashProvider(128)
            cache = VectorCache(root)
            first = cache.vectors(("İpek", "İpek", "Işık"), provider)
            self.assertEqual((cache.hits, cache.misses), (0, 2))
            self.assertEqual(first, cache.vectors(("İpek", "İpek", "Işık"), provider))
            self.assertEqual((cache.hits, cache.misses), (2, 2))
            cache.vectors(("İpek",), provider, mode="query")
            self.assertEqual(cache.misses, 3)
            for entry in root.iterdir():
                entry.write_bytes(b"x" * 131073)
            rebuilt = VectorCache(root)
            self.assertEqual(first, rebuilt.vectors(("İpek", "İpek", "Işık"), provider))
            self.assertEqual(rebuilt.rejected, 2)
            provider.spec = replace(provider.spec, revision="2")
            revised = VectorCache(root)
            revised.vectors(("İpek", "Çınar"), provider)
            self.assertEqual((revised.hits, revised.misses), (0, 2))

    def test_rebuild_changes_and_atomic_activation(self):
        first = make([fixture()])
        same = make([fixture()])
        validate_index(first.manifest, same.manifest)
        modified = make([fixture(term="Mercan", version="v2"), fixture("two.txt")])
        delta = changes(first.manifest, modified.manifest)
        self.assertEqual(delta["source_additions"], ["two.txt"])
        self.assertEqual(delta["source_updates"], ["one.txt"])
        with self.assertRaises(ValueError):
            validate_index(first.manifest, modified.manifest)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            activate(root, first)
            previous = (root / "active.json").read_bytes()
            with self.assertRaises(ValueError):
                make([fixture()], provider=HashProvider(4))
            self.assertEqual(previous, (root / "active.json").read_bytes())
            removed = make([fixture("two.txt")])
            self.assertEqual(changes(modified.manifest, removed.manifest)["source_removals"], ["one.txt"])
            activate(root, removed)
            self.assertEqual(json.loads((root / "active.json").read_bytes()), removed.manifest)
            self.assertTrue(all(removed.by_id[hit.chunk_id]["document_id"] == "two.txt"
                                for hit in removed.search("Pirinç")))

    def test_corruption_and_metadata_filters(self):
        index = make([fixture(), fixture("b.txt")], "parent-child")
        for method in ("dense", "sparse", "hybrid"):
            hits = index.search("Çizelge", method=method, filters={"document_id": "b.txt", "article": "1"})
            self.assertTrue(hits)
            self.assertTrue(all(index.by_id[hit.chunk_id]["document_id"] == "b.txt" for hit in hits))
        self.assertFalse(index.search("Çizelge", filters={"corpus_profile": "REAL"}))
        self.assertFalse(make([]).search("İpek"))
        for key, value in (("embedding_model_revision", "fake"), ("distance_metric", "l2"),
                           ("vector_count", -1), ("normalization", "disabled"), ("corpus_hash", "wrong")):
            old = copy.deepcopy(index.manifest)
            old[key] = value
            old["index_id"] = digest_json({k: v for k, v in old.items() if k != "index_id"})
            with self.assertRaises(ValueError):
                validate_index(old, index.manifest)
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            read_local(Path(directory), Path("../outside.json"), 32)

    def test_target_based_metrics(self):
        rows = [{"source_path": "a", "source_span": [0, 3]},
                {"source_path": "b", "source_span": [0, 15]},
                {"source_path": "b", "source_span": [0, 14]},
                {"source_path": "c", "source_span": [5, 12]}]
        targets = (("b", 2, 10), ("c", 6, 9))
        self.assertEqual(scores(rows, targets, 1), {"recall": 0, "mrr": 0, "ndcg": 0})
        result = scores(rows, targets, 4)
        self.assertEqual((result["recall"], result["mrr"]), (1, .5))
        self.assertAlmostEqual(result["ndcg"], (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)))
