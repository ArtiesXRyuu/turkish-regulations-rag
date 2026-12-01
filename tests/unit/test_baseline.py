import math
import unittest

from rag_chatbot.embeddings import HashEmbedder, tokens, validate_vector
from rag_chatbot.pipeline import Quote, build_context, validated_sources
from rag_chatbot.ranking import BM25, Hit, fuse
from rag_chatbot.schemas import Chunk, DocumentMetadata, content_digest
from rag_chatbot.vectorstore import TestDense


def chunk(key, text):
    return Chunk(key, "doc", text, content_digest(text), page=2, article="1")


class BaselineUnits(unittest.TestCase):
    def test_embedding_batch_normalization_and_empty(self):
        embedder = HashEmbedder(32)
        one, zero = embedder.embed(("İPEK IŞIK", ""))
        self.assertEqual((one, zero), embedder.embed(("ipek ışık", "")))
        self.assertEqual(len(one), 32)
        self.assertAlmostEqual(math.hypot(*one), 1)
        self.assertEqual(zero, (0,) * 32)
        self.assertEqual(embedder.embed(()), ())
        for vector in ((1,), (math.nan, 0), (math.inf, 0)):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                validate_vector(vector, 2)

    def test_bm25_turkish_and_ordering(self):
        self.assertEqual(tokens("I İ ı i İPEK IŞIK"), ("ı", "i", "ı", "i", "ipek", "ışık"))
        items = (chunk("b", "ışık kutu"), chunk("a", "ışık kutu"), chunk("c", "ipek"))
        bm25 = BM25(items)
        hits = bm25.search("IŞIK", limit=4)
        self.assertEqual([hit.chunk_id for hit in hits], ["a", "b"])
        self.assertAlmostEqual(hits[0].score, math.log1p(1.5 / 2.5) * 2.2 / (1 + 1.2 * (.25 + .75 * 2 / (5 / 3))))
        self.assertEqual(bm25.search("İPEK", limit=1)[0].chunk_id, "c")
        for query in ("", "olmayan"):
            self.assertEqual(bm25.search(query, limit=4), ())
        self.assertEqual(BM25(()).search("IŞIK", limit=4), ())

    def test_rank_fusion(self):
        first = (Hit("b", 25), Hit("a", 2), Hit("a", 1))
        second = (Hit("a", .1), Hit("c", 0))
        ranked = fuse((("dense", .7, first), ("sparse", .3, second)), constant=60, limit=4)
        self.assertEqual([hit.chunk_id for hit in ranked], ["a", "b", "c"])
        self.assertAlmostEqual(ranked[0].score, .7 / 62 + .3 / 61)
        self.assertEqual(ranked[0].ranks, (("dense", 2), ("sparse", 1)))
        ties = fuse((("dense", .5, (Hit("b", 50),)), ("sparse", .5, (Hit("a", 1),))), constant=60, limit=2)
        self.assertEqual([hit.chunk_id for hit in ties], ["a", "b"])
        self.assertEqual(fuse((("dense", .7, ()),), constant=60, limit=1), ())

    def test_context_and_citations(self):
        item = chunk("one", "İpek")
        doc = DocumentMetadata("doc", "Fiction", "Title", "a" * 64, "txt", "synthetic",
                               source_url="https://example.invalid/fixture")
        hits = (Hit("one", 1), Hit("one", 0))
        self.assertEqual(build_context(hits, {"one": item}, {"doc": doc}, 3), ())
        context = build_context(hits, {"one": item}, {"doc": doc}, 4)
        self.assertEqual(len(context), 1)
        source, = validated_sources((Quote("one", "İpek"),), context)
        self.assertEqual((source["page"], source["article"], source["title"], source["source_url"]),
                         (2, "1", "Title", doc.source_url))
        for bad in ((Quote("unknown", "İpek"),), (Quote("one", "başka"),),
                    (Quote("one", "İpek"), Quote("one", "İpek"))):
            with self.assertRaises(ValueError):
                validated_sources(bad, context)

    def test_dense_validation_and_shared_ids(self):
        items = (chunk("b", "ışık kutu"), chunk("a", "ışık kutu"))
        dense = TestDense(items, HashEmbedder())
        self.assertEqual([hit.chunk_id for hit in dense.search("ışık", limit=3)], ["a", "b"])
        with self.assertRaises(ValueError):
            TestDense((items[0], items[0]), HashEmbedder())
        with self.assertRaises(ValueError):
            dense.search("ışık", limit=0)

        class BadEmbedder:
            dimension = 2
            def embed(self, texts):
                return tuple((math.inf, 0) for _ in texts)

        with self.assertRaises(ValueError):
            TestDense(items, BadEmbedder())
