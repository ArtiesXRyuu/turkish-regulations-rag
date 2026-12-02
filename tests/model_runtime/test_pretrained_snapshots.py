"""Opt-in integration tests. Run only after locally verifying all snapshots."""

import math
import os
import unittest
from pathlib import Path

from rag_chatbot.embedding_providers import LocalSafetensorProvider, ModelSpec
from rag_chatbot.indexing_corpus import read_json
from rag_chatbot.model_worker import ModelWorker
from rag_chatbot.reranking import LocalBGEReranker
from rag_chatbot.source_support import LocalNLI

ROOT = Path(os.environ.get("RAG_PART_06_8_MODEL_ROOT", ".rag-models")).resolve()


def descriptor(name):
    data, checksum = read_json(ROOT, Path(f"part-06.7-{name}.json"), 131072)
    return ROOT / (checksum + "-snapshot"), data


class LocalPretrainedTests(unittest.TestCase):
    def test_bert_query_and_batch(self):
        self._embedding("bert", 768)

    def test_qwen_query_and_batch(self):
        self._embedding("qwen", 1024)

    def _embedding(self, name, dimension):
        import torch

        torch.set_num_threads(2)
        snapshot, data = descriptor(name)
        model = LocalSafetensorProvider(snapshot, ModelSpec(**data["spec"]), data["files"], enabled=True)
        documents = model.embed_documents(("İtiraz süresi beş iş günüdür.", ""))
        query = model.embed_query("İtiraz süresi nedir?")
        self.assertEqual(len(query), dimension)
        self.assertTrue(math.isclose(math.hypot(*query), 1, abs_tol=1e-5))
        self.assertTrue(math.isclose(math.hypot(*documents[0]), 1, abs_tol=1e-5))
        self.assertFalse(any(documents[1]))

    def test_bge_query_passage_cpu_through_persistent_worker(self):
        with ModelWorker(LocalBGEReranker, *descriptor("bge-reranker")) as model:
            scores = model.score("İtiraz süresi nedir?", (("supported", "İtiraz süresi beş iş günüdür."),
                                                        ("irrelevant", "Teleskop merceği temizlenir.")))
            self.assertEqual(set(scores), {"supported", "irrelevant"})
            self.assertTrue(all(map(math.isfinite, scores.values())))
            self.assertGreater(scores["supported"], scores["irrelevant"])

    def test_nli_entailment_contradiction_and_neutral(self):
        source = "İtiraz süresi beş iş günüdür."
        with ModelWorker(LocalNLI, *descriptor("nli")) as model:
            entails = model.score(source, source)
            contradicts = model.score(source, "İtiraz süresi beş iş günü değildir.")
            neutral = model.score(source, "Kapı cuma günü boyanır.")
            self.assertGreater(entails.entailment, entails.contradiction)
            self.assertGreater(contradicts.contradiction, entails.contradiction)
            self.assertGreater(neutral.neutral, entails.neutral)
