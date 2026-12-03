import unittest

from rag_chatbot.advanced_chunks import project
from rag_chatbot.document_structure import Structure
from rag_chatbot.retrieval_engine import RetrievalEngine, RetrievalProfile
from rag_chatbot.schemas import content_digest
from rag_chatbot.vectorstore import native_hits
from test_indexing import fixture, make


PROFILE = RetrievalProfile(evidence_policy="span-v1", dense_k=20, sparse_k=20)
PROFILE_V2 = RetrievalProfile(evidence_policy="span-v2", expansion=True, dense_k=20, sparse_k=20)
PROFILE_V3 = RetrievalProfile(evidence_policy="span-v3", expansion=True, dense_k=20, sparse_k=20)


def source(name, *lines, **overrides):
    row, _ = fixture(name)
    structure = Structure()
    blocks = tuple(structure.block(line) for line in lines)
    return row | {"sha256": content_digest(project(blocks)[0])} | overrides, blocks


class EvidenceAssessmentTests(unittest.TestCase):
    def test_each_coordinated_request_requires_its_own_span(self):
        index = make([
            source("red.txt", "MADDE 2 — Eğitim", "(1) Eğitim başvurusu kırmızı dosyada tutulur."),
            source("blue.txt", "MADDE 1 — Burs", "(1) Burs başvurusu mavi klasörde tutulur."),
        ])
        engine = RetrievalEngine(index)
        result = engine.retrieve("Eğitim dosyası ve burs klasörü nedir?", PROFILE)
        self.assertEqual(result["status"], "EVIDENCE_SELECTED")
        self.assertEqual({row["document_id"] for row in result["evidence"]}, {"red.txt", "blue.txt"})
        for citation, context in zip(result["evidence"], result["context"], strict=True):
            row = index.by_id[citation["chunk_id"]]
            for span in citation["support_spans"]:
                start, end = span["source_span"]
                origin = row["source_span"][0]
                self.assertEqual(span["text"], row["text"][start-origin:end-origin])
            self.assertEqual(context["text"], "\n".join(span["text"] for span in citation["support_spans"]))
        self.assertEqual(engine.retrieve("Eğitim dosyası ve burs klasörü nedir?", PROFILE,
                                         filters={"document_id": "red.txt"})["context"], [])

    def test_article_paragraph_clause_and_exact_anchors(self):
        engine = RetrievalEngine(make([source(
            "application.txt", "MADDE 3 — Başvuru",
            "(1) Başvuru süresi 2026 yılında beş iş günüdür.",
            "a) İade süresi bir gündür.",
            "(2) Başvuru süresi 2027 yılında yedi takvim günüdür.",
        )]))
        accepted = engine.retrieve("MADDE 3 birinci fıkrada 2026 başvuru süresi kaç iş günüdür?", PROFILE)
        self.assertEqual(accepted["status"], "EVIDENCE_SELECTED")
        self.assertIn("beş iş günüdür", accepted["context"][0]["text"])
        self.assertNotIn("yedi takvim", accepted["context"][0]["text"])
        for question in (
            "MADDE 3 ikinci fıkrada 2026 başvuru süresi kaç gündür?",
            "MADDE 3 a) bendinde 2026 başvuru süresi kaç gündür?",
            "MADDE 3 ikinci fıkrada 2027 başvuru süresi kaç iş günüdür?",
            "MADDE 3 başvuru süresi 2029 yılında kaç gündür?",
        ):
            with self.subTest(question):
                self.assertEqual(engine.retrieve(question, PROFILE)["context"], [])

    def test_source_polarity_exceptions_and_conflict(self):
        clear = source("clear.txt", "MADDE 4 — Değerlendirme", "(1) Dosya incelemesi notlandırma değildir.")
        engine = RetrievalEngine(make([clear]))
        denial = engine.retrieve("Dosya incelemesi notlandırma mıdır?", PROFILE)
        self.assertIn("değildir", denial["context"][0]["text"])
        self.assertEqual(engine.retrieve("Dosya incelemesi dışında notlandırma yapılır mı?", PROFILE)["context"], [])
        conflict = source("conflict.txt", "MADDE 4 — Değerlendirme", "(1) Dosya incelemesi notlandırmadır.")
        engine = RetrievalEngine(make([clear, conflict]))
        result = engine.retrieve("Dosya incelemesi notlandırma mıdır?", PROFILE)
        self.assertEqual(result["abstention_reason"], "CONFLICTING_SOURCE_SPANS")
        self.assertEqual(result["evidence"], [])
        with self.assertRaises(ValueError):
            make([source("obsolete.txt", "MADDE 1", "(1) Dosya incelenir.", status="REPEALED")])

    def test_native_result_identity_errors_fail_closed(self):
        for scores, positions in (
            ([1.0, 0.0], [-1, 0]),
            ([1.0, 0.0], [0, 0]),
            ([1.0, 0.0], [0, 2]),
            ([1.0, 0.0], [0.2, 1]),
            ([float("nan"), 0.0], [0, 1]),
            ([1.0], [0]),
        ):
            with self.subTest(positions), self.assertRaises(ValueError):
                native_hits(scores, positions, ("a", "b"), 2)

    def test_span_v2_bounded_paraphrases_and_structural_qualifier(self):
        engine = RetrievalEngine(make([
            source("calendar.txt", "EK MADDE 4 — Takvim", "(1) Sonuç panosu salı günü açılır."),
            source("exam.txt", "MADDE 2 — Sınav", "(1) Telafi sınavı cuma günü yapılır.",
                   "a) Sağlık mazereti için gümüş zarf kullanılır."),
            source("transfer.txt", "MADDE 5 — İntibak",
                   "(1) Ders eşleştirme kurulunun toplantısı perşembe günüdür."),
            source("graduation.txt", "MADDE 8 — Mezuniyet", "(1) Son adımda pirinç pul teslim edilir."),
            source("ceremony.txt", "EK MADDE 9 — Tören", "(1) Törende bronz rozet kullanılır."),
        ]))
        questions = (
            "Kaçırılan sınavın yerine yapılan oturum haftanın hangi günündedir?",
            "Sağlık gerekçeli mazeret için hangi zarf kullanılır?",
            "Ek takvimde duyuru ekranı haftanın hangi günü açılır?",
            "Tören sırasında hangi rozet kullanılır?",
            "Ders denkliği heyeti hangi gün toplanır?",
            "Uzun mezuniyet fıkrasının son adımında hangi pul teslim edilir?",
        )
        for question in questions:
            with self.subTest(question):
                self.assertEqual(engine.retrieve(question, PROFILE)["context"], [])
                result = engine.retrieve(question, PROFILE_V2)
                self.assertEqual(result["status"], "EVIDENCE_SELECTED")
                self.assertTrue(result["context"][0]["support_spans"])

    def test_span_v2_does_not_infer_unwritten_roles(self):
        engine = RetrievalEngine(make([
            source("practice.txt", "MADDE 2 — Staj", "b) Koruyucu mavi gözlük zorunludur."),
            source("calendar.txt", "MADDE 2 — Sınav", "a) Sağlık mazereti için gümüş zarf kullanılır."),
        ]))
        for question in ("Stajyerlerin gözlüklerine ilişkin zorunluluk nedir?",
                         "Sağlık mazereti olan adayın zarfı nedir?"):
            with self.subTest(question):
                self.assertEqual(engine.retrieve(question, PROFILE_V2)["context"], [])

    def test_span_v3_general_morphology_scope_and_container_language(self):
        engine = RetrievalEngine(make([
            source("calendar.txt", "MADDE 1 — Kayıt", "(1) Yenileme için mercan belgesi sunulur."),
            source("transfer.txt", "MADDE 6 — Yatay geçiş",
                   "(1) Bahar geçişinde başvuru zeytin kapısından alınır."),
            source("graduation.txt", "MADDE 8 — Mezuniyet",
                   "(1) Son adımda pirinç pul teslim edilir.",
                   "(2) Bitirme tutanağı için lacivert kapak seçilir."),
        ]))
        questions = (
            "Kayıt yenilemesi için sunulan belge hangisidir?",
            "Bahar dönemi yatay geçiş müracaatı hangi girişten alınır?",
            "Mezuniyet metninin son işleminde hangi pul teslim edilir?",
            "Bitirme tutanağında kullanılan kapak hangi renktir?",
        )
        for question in questions:
            with self.subTest(question):
                self.assertEqual(engine.retrieve(question, PROFILE_V2)["context"], [])
                self.assertEqual(engine.retrieve(question, PROFILE_V3)["status"], "EVIDENCE_SELECTED")

    def test_span_v3_keeps_unwritten_roles_numbers_and_exceptions_closed(self):
        engine = RetrievalEngine(make([
            source("practice.txt", "MADDE 2 — Staj", "b) Koruyucu mavi gözlük zorunludur."),
            source("calendar.txt", "MADDE 2 — Sınav", "a) Sağlık mazereti için gümüş zarf kullanılır."),
        ]))
        for question in (
            "Stajyerlerin gözlüklerine ilişkin zorunluluk nedir?",
            "Sağlık mazereti olan adayın zarfı nedir?",
            "2028 yılında sağlık mazereti için hangi zarf kullanılır?",
            "Sağlık mazereti dışındaki durumlarda gümüş zarf kullanılır mı?",
        ):
            with self.subTest(question):
                self.assertEqual(engine.retrieve(question, PROFILE_V3)["context"], [])
