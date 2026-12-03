import unittest
from time import sleep

from rag_chatbot.advanced_chunks import Strategy, build_chunks
from rag_chatbot.document_structure import Structure
from rag_chatbot.model_worker import ModelWorker
from rag_chatbot.query_processing import analyze
from rag_chatbot.semantic_evidence import SemanticPolicy, assess_semantic, hypothesis, requirements
from rag_chatbot.source_support import SupportScores, label_order
from rag_chatbot.synthetic import digest_json


def source(key, text, article=1):
    structure = Structure()
    blocks = (structure.block(f"MADDE {article}"), structure.block(text))
    return ({"document_id": key, "version_id": key + "-v1", "sha256": digest_json(text),
             "source_path": key + ".txt", "source_url": None, "title": "Fictional " + key,
             "document_type": "txt", "status": "ACTIVE", "effective_from": "2026-01-01",
             "effective_to": None, "institution": "Synthetic", "eligibility_status": "TEST_ONLY",
             "synthetic": True}, blocks)


def chunks(*sources):
    return build_chunks(sources, Strategy("article", 500, 50))["chunks"]


class FixedVerifier:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, premise, proposition):
        self.calls.append((premise, proposition))
        return self.scores


class WorkerSpec:
    timeout_seconds = .1


class StalledModel:
    spec = WorkerSpec()

    def __init__(self, *, enabled):
        if not enabled:
            raise ValueError("Expected opt-in")

    def score(self, text):
        if text == "stall":
            sleep(30)
        return text


class SemanticEvidenceTests(unittest.TestCase):
    def test_declarative_hypothesis_preserves_subject_unit_and_conditions(self):
        question = analyze("Adayın itiraz başvurusu kaç iş günü içinde sonuçlandırılır?")
        part, = requirements(question)
        result = hypothesis(part, "beş iş günü")
        self.assertEqual(result, "adayın itiraz başvurusu beş iş günü içinde sonuçlandırılır.")
        self.assertEqual(label_order({2: "contradiction", 0: " NEUTRAL ", 1: "entailment"}),
                         ("neutral", "entailment", "contradiction"))
        with self.assertRaises(ValueError):
            label_order({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})
        with self.assertRaises(ValueError):
            SupportScores(float("nan"), 0, 1)

    def test_strict_nli_abstains_on_neutral_contradiction_or_missing_provider(self):
        rows = chunks(source("archive", "(1) Arşiv başvurusu beş iş günü içinde sonuçlandırılır."))
        question = analyze("Arşiv başvurusu kaç iş günü içinde sonuçlandırılır?")
        strict = SemanticPolicy(require_nli=True)
        self.assertEqual(assess_semantic(question, rows, rows, policy=strict).status, "MODEL_UNAVAILABLE")
        for scores, status in (
            (SupportScores(.1, .8, .1), "INSUFFICIENT_EVIDENCE"),
            (SupportScores(.1, .1, .8), "CONFLICTING_EVIDENCE"),
            (SupportScores(.94, .03, .03), "SUPPORTED_EVIDENCE"),
        ):
            verifier = FixedVerifier(scores)
            with self.subTest(status=status):
                actual = assess_semantic(question, rows, rows, policy=strict, verifier=verifier)
                self.assertEqual(actual.status, status)
                self.assertIn("beş iş günü", verifier.calls[0][1])
                self.assertNotIn("?", verifier.calls[0][1])
                for span in actual.spans.get(rows[0]["chunk_id"], []):
                    start, end = span["source_span"]
                    self.assertEqual(rows[0]["text"][start:end], span["text"])

    def test_source_constraints_precede_confident_model(self):
        rows = chunks(source("archive", "(1) Arşiv başvurusu beş iş günü içinde sonuçlandırılır."))
        verifier = FixedVerifier(SupportScores(1, 0, 0))
        for query in ("Adayın arşiv başvurusu kaç iş günü içinde sonuçlandırılır?",
                      "Arşiv başvurusu kaç takvim günü içinde sonuçlandırılır?",
                      "Arşiv başvurusu 9 iş günü içinde sonuçlandırılır mı?",
                      "MADDE 2 arşiv başvurusu kaç iş günü içinde sonuçlandırılır?"):
            with self.subTest(query=query):
                result = assess_semantic(analyze(query), rows, rows, verifier=verifier)
                self.assertFalse(result.spans)
        self.assertEqual(verifier.calls, [])
        withheld = assess_semantic(analyze("Arşiv başvurusu kaç iş günü içinde sonuçlandırılır?"),
                                   [], [], pool_available=False, verifier=verifier)
        self.assertEqual(withheld.status, "INELIGIBLE_SOURCE")

    def test_conflict_and_missing_second_proposition_clear_all_evidence(self):
        archive = source("archive", "(1) Arşiv başvurusu beş iş günü içinde sonuçlandırılır.")
        alternate = source("alternate", "(1) Arşiv başvurusu altı iş günü içinde sonuçlandırılır.")
        rows = chunks(archive, alternate)
        result = assess_semantic(analyze("Arşiv başvurusu kaç iş günü içinde sonuçlandırılır?"), rows[:1], rows)
        self.assertEqual(result.status, "CONFLICTING_EVIDENCE")
        self.assertEqual(result.spans, {})
        query = analyze("Arşiv başvurusu kaç iş günü içinde sonuçlandırılır ve yemek ücreti nedir?")
        result = assess_semantic(query, rows[:1], rows[:1])
        self.assertEqual(result.requirements, 2)
        self.assertEqual(result.spans, {})

    def test_scope_exception_and_temporal_requirements_are_preserved(self):
        rows = chunks(
            source("archive", "(1) Arşiv başvurusu yalnızca onay alındıktan sonra beş iş günü içinde sonuçlandırılır."),
            source("schedule", "(1) Arşiv sergisi 2027-04-12 tarihinde başlar."),
            source("policy", "(1) Pazar günleri hariç arşiv kapısı saat 11:20'de açılır."),
        )
        verifier = FixedVerifier(SupportScores(1, 0, 0))
        for question in ("Arşiv başvurusu kaç iş günü içinde sonuçlandırılır?",
                         "Arşiv sergisi 2028-04-12 tarihinde başlar mı?",
                         "Arşiv kapısı saat kaçta açılır?"):
            with self.subTest(question=question):
                result = assess_semantic(analyze(question), rows, rows, verifier=verifier)
                self.assertFalse(result.spans)
        self.assertEqual(verifier.calls, [])

    def test_table_units_include_same_sheet_headers_and_cell_offsets(self):
        record, _ = source("tables", "(1) Test.")
        record |= {"document_type": "xlsx", "source_path": "tables.xlsx", "title": "Fictional tables"}
        structure = Structure()
        blocks = tuple(
            structure.block(value, "cell", table=f"xlsx:{name}", row=row_id, column=column_id,
                            worksheet=name, header=row_id == 1)
            for name, sheet in (("Takvim", (("Öğe", "Tarih"), ("Optik prizma", "2027-04-12"))),
                               ("Envanter", (("Parça", "Renk"), ("Cam prizma", "sarı"))))
            for row_id, row in enumerate(sheet, 1) for column_id, value in enumerate(row, 1)
        )
        rows = chunks((record, blocks))
        result = assess_semantic(analyze("Excel Takvim sayfasındaki Optik prizma satırının tarihi nedir?"),
                                 rows, rows)
        self.assertEqual(result.status, "SUPPORTED_EVIDENCE")
        unit, = result.units
        self.assertEqual(unit["worksheet"], "Takvim")
        self.assertEqual({(cell["row"], cell["column"]) for cell in unit["source_cells"]},
                         {(1, 1), (1, 2), (2, 1), (2, 2)})
        self.assertTrue(any(span["text"] == "Optik prizma\n2027-04-12" for span in unit["spans"]))
        self.assertFalse(any("sarı" in span["text"] for span in unit["spans"]))

    def test_hard_worker_deadline_terminates_stalled_process(self):
        with ModelWorker(StalledModel, load_timeout=5) as worker:
            self.assertEqual(worker.score("ready"), "ready")
            with self.assertRaisesRegex(TimeoutError, "process deadline"):
                worker.score("stall")
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                worker.score("again")
