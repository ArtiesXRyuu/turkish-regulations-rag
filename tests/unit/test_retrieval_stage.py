import math
import unittest
from dataclasses import replace
from pathlib import Path

from rag_chatbot.query_processing import analyze
from rag_chatbot.reranking import LexicalReranker, LocalBGEReranker, rerank
from rag_chatbot.retrieval_engine import RetrievalEngine, RetrievalProfile, candidates, select
from rag_chatbot.retrieval_evaluation import summary
from test_indexing import fixture, make


class QueryTests(unittest.TestCase):
    def test_unicode_numbers_and_references(self):
        original = " ＭＡＤＤＥ ７'nin ikinci fıkrası, a) bendi; EK MADDE ２; 2026-01-03; IŞIK İPEK "
        query = analyze(original)
        self.assertEqual(query.original, original)
        self.assertEqual(query.articles, ("7", "ek 2"))
        self.assertEqual(query.paragraphs, ("ikinci",))
        self.assertEqual(query.clauses, ("a",))
        self.assertIn("2026-01-03", query.normalized)
        self.assertIn("ışık ipek", query.normalized)
        self.assertEqual(analyze("7 nci madde").articles, ("7",))
        self.assertEqual(analyze("GEÇİCİ MADDE 3").articles, ("geçici 3",))

    def test_expansion_preserves_abbreviation_prohibition_and_empty(self):
        query = analyze("ÖİDB intibak 2026 Kırıkkale Üniversitesi yönergesi")
        self.assertEqual(query.institution, "Kırıkkale University")
        self.assertEqual(query.document_type_mention, "yönerge")
        self.assertTrue(query.expanded.startswith(query.normalized))
        self.assertIn("öğrenci işleri daire başkanlığı", query.expansions)
        self.assertIn("ders eşleştirme", query.expansions)
        denied = analyze("ÖİDB başvurusu 7 gün sonra yapılamaz, belge gerekli değildir")
        self.assertTrue(denied.contains_negation)
        self.assertEqual(denied.expanded, denied.normalized)
        self.assertEqual(analyze("  \t").normalized, "")
        retrieval = analyze("Kaçırılan sınavın yerine yapılan oturum ulaşımla hangi formla bildirilir?")
        self.assertIn("telafi sınavı", retrieval.expansions)
        self.assertIn("ulaşım", retrieval.expansions)
        self.assertIn("form", retrieval.expansions)
        self.assertEqual(analyze("Word örneği").document_type_mention, "docx")
        self.assertEqual(analyze("Excel örneği").document_type_mention, "xlsx")
        with self.assertRaises(ValueError):
            analyze("a" * 4001)


class RetrievalTests(unittest.TestCase):
    def test_independent_modes_provenance_and_filter(self):
        index = make([fixture(), fixture("b.txt", term="Mercan")], "parent-child")
        engine = RetrievalEngine(index)
        for mode in ("dense", "bm25", "hybrid"):
            output = engine.retrieve("Mercan", RetrievalProfile(mode=mode), filters={"document_id": "b.txt"})
            self.assertEqual(output["status"], "EVIDENCE_SELECTED")
            self.assertTrue(output["pool"])
            self.assertTrue(all(row["document_id"] == "b.txt" for row in output["pool"]))
            self.assertTrue(all(row["chunk_id"] in index.by_id for row in output["evidence"]))
            if mode == "dense":
                self.assertEqual(output["counts"]["sparse"], 0)
            elif mode == "bm25":
                self.assertEqual(output["counts"]["dense"], 0)
                self.assertEqual(output["pool"][0]["sparse_rank"], 1)
            else:
                origin = next(row for row in output["pool"] if len(row["contributions"]) == 2)
                value = .7 / (60 + origin["dense_rank"]) + .3 / (60 + origin["sparse_rank"])
                self.assertAlmostEqual(origin["fusion_score"], value)
                self.assertAlmostEqual(sum(origin["contributions"].values()), value)

    def test_empty_candidates_effective_period_and_mismatched_source(self):
        index = make([fixture()])
        engine = RetrievalEngine(index)
        for query, filters in (("", {}), ("Pirinç", {"institution": "Other"}), ("Pirinç", {"effective_on": "2026-12-01"})):
            result = engine.retrieve(query, RetrievalProfile(), filters=filters)
            self.assertEqual(result["status"], "INSUFFICIENT_EVIDENCE")
            self.assertEqual(result["context"], [])
        self.assertEqual(RetrievalEngine(make([])).retrieve("Pirinç", RetrievalProfile())["pool"], [])
        with self.assertRaises(ValueError):
            candidates([index.rows[0] | {"source_record_id": "spoof"}], {})
        with self.assertRaises(ValueError):
            candidates([index.rows[0] | {"eligibility_status": "ELIGIBLE"}], {})
        active = index.rows[0] | {"document_status":"ACTIVE", "effective_from":"2026-01-01", "effective_to":"2026-12-01"}
        self.assertTrue(candidates([active], {"effective_on": "2026-11-30"}))
        self.assertFalse(candidates([active], {"effective_on": "2026-12-01"}))

    def test_candidate_counts_dedup_and_context_budget(self):
        index = make([fixture()])
        profile = RetrievalProfile(dense_k=50, sparse_k=50, final_k=4, context_chars=500)
        result = RetrievalEngine(index).retrieve("Türkçe", profile)
        self.assertEqual(result["counts"]["requested_dense"], 50)
        self.assertLessEqual(result["counts"]["unique_pool"], len(index.rows))
        self.assertLessEqual(result["counts"]["final"], 4)
        self.assertLessEqual(result["counts"]["context_chars"], 500)
        first = index.rows[0]
        rows = {first["chunk_id"]: first, "copy": first | {"chunk_id": "copy"}}
        self.assertEqual(select(tuple(rows), rows, 8, 4000), (first["chunk_id"],))
        for weights in ((.7, .7), (.0, 1), (float("nan"), 1)):
            with self.assertRaises(ValueError):
                RetrievalProfile(weights=weights)

    def test_required_reranker_fallback_and_mode(self):
        index = make([fixture()])
        engine = RetrievalEngine(index)
        profile = RetrievalProfile()
        disabled = engine.retrieve("Türkçe", profile, reranker=LexicalReranker())
        self.assertEqual(disabled["reranker_status"], "DISABLED")
        fallback = engine.retrieve("Türkçe", replace(profile, rerank_mode="PRETRAINED_MODEL"))
        self.assertEqual(fallback["reranker_status"], "FALLBACK_UNAVAILABLE")
        self.assertEqual(fallback["pre_rerank_ids"], tuple(row["chunk_id"] for row in disabled["pool"]))
        with self.assertRaises(ValueError):
            engine.retrieve("Türkçe", replace(profile, rerank_mode="PRETRAINED_MODEL"), reranker=LexicalReranker())

    def test_explicit_document_type_inference_and_conflict(self):
        word_record, word_blocks = fixture("word.docx", term="Gönderme")
        word_record = word_record | {"document_type": "docx"}
        plain = fixture("plain.txt", term="Gönderme")
        engine = RetrievalEngine(make([(word_record, word_blocks), plain]))
        profile = RetrievalProfile(infer_document_type=True)
        inferred = engine.retrieve("Word örneğinde gönderme", profile)
        self.assertEqual(inferred["query_derived_filters"], {"document_type": "docx"})
        self.assertFalse(inferred["filter_conflict"])
        self.assertTrue(inferred["pool"])
        self.assertEqual({row["document_id"] for row in inferred["pool"]}, {"word.docx"})
        conflict = engine.retrieve("Word örneğinde gönderme", profile, filters={"document_type": "txt"})
        self.assertTrue(conflict["filter_conflict"])
        self.assertEqual(conflict["pool"], [])


class RerankerTests(unittest.TestCase):
    def test_stable_ranking_membership_and_limits(self):
        rows = {"a":{"text":"kurgusal"}, "b":{"text":"ipek"}, "c":{"text":"ipek"}}
        ids = ("a", "b", "c")
        self.assertEqual(rerank("İpek", (), rows, LexicalReranker(), 2)[2], "NO_CANDIDATES")
        self.assertEqual(rerank("İpek", ("b",), rows, LexicalReranker(), 2)[0], ("b",))
        ranked, scores, status = rerank("İpek", ids, rows, LexicalReranker(), 3)
        self.assertEqual((ranked, status), (("b", "c", "a"), "APPLIED"))
        self.assertEqual(set(scores), set(ids))
        self.assertEqual(rerank("İpek", ids, rows, LexicalReranker(), 1)[0], ids)
        self.assertEqual(rerank("x" * 4000, ids, rows, LexicalReranker(), 3)[2], "FALLBACK_INPUT_LIMIT")
        with self.assertRaises(ValueError):
            rerank("İpek", ("a", "a"), rows, LexicalReranker(), 2)
        with self.assertRaises(ValueError):
            LocalBGEReranker(Path("."), {}, enabled=False)

    def test_invalid_scores_unavailable_and_timeout_preserve_order(self):
        class Bad:
            spec = LexicalReranker.spec

            def __init__(self, outcome):
                self.outcome = outcome

            def score(self, query, candidates):
                if isinstance(self.outcome, Exception):
                    raise self.outcome
                return self.outcome

        rows = {"a":{"text":"a"}, "b":{"text":"b"}}
        for outcome, expected in (({"a": math.nan, "b": 1}, "FALLBACK_INVALID_SCORES"),
                                  ({"a": math.inf, "b": 1}, "FALLBACK_INVALID_SCORES"),
                                  ({"a": 0, "unknown": 1}, "FALLBACK_INVALID_SCORES"),
                                  (TimeoutError(), "FALLBACK_TIMEOUT"),
                                  (ImportError(), "FALLBACK_UNAVAILABLE")):
            order, scores, status = rerank("x", ("a", "b"), rows, Bad(outcome), 2)
            self.assertEqual((order, scores, status), (("a", "b"), {}, expected))

    def test_nearest_rank_latency_percentile(self):
        data = summary(list(range(1, 21)))
        self.assertEqual(data, {"n": 20, "median": 10.5, "p95": 19, "min": 1, "max": 20})
