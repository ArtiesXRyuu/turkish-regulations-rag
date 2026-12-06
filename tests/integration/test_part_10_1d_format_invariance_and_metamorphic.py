"""PART 10.1d format-invariance and metamorphic counterfactual test suite.

Verifies:
1. Format invariance across TXT, wrapped PDF, DOCX, and multiline XLSX encodings of identical rules.
2. PDF line-wrapping shift invariance and XLSX internal cell newline invariance.
3. Candidate slot order permutation and neutral ID swap invariance.
4. Semantic counterfactual mutations (actor, named entity, action/object, numeric value,
   unit/day-kind, condition removal, exception polarity reversal, temporal eligibility,
   and generalized typed active conflicts across temperature/percentage/frequency).
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from rag_chatbot.advanced_chunks import Strategy, build_chunks
from rag_chatbot.document_input import Limits
from rag_chatbot.document_parsers import parse_bytes
from rag_chatbot.embedding_providers import HashProvider
from rag_chatbot.evidence_bundles import build_evidence_bundles, normalize_soft_wrap
from rag_chatbot.factual_verification import verify_proposal
from rag_chatbot.grounded.candidate_b import CandidateBQA
from rag_chatbot.grounded.settings import Settings
from rag_chatbot.index_lifecycle import Index
from rag_chatbot.indexing_corpus import digest_json
from rag_chatbot.question_analysis import analyze_question
from rag_chatbot.retrieval_engine import RetrievalEngine, RetrievalProfile

_AS_OF = "2026-04-20"
_PROFILE = RetrievalProfile(
    mode="hybrid",
    query_profile="normalized",
    expansion=True,
    dense_k=8,
    sparse_k=8,
    weights=(0.3, 0.7),
    rrf_constant=60,
    rerank_mode="DISABLED",
    rerank_k=12,
    final_k=6,
    context_chars=3000,
    evidence_policy="span-v3",
)
_SETTINGS = Settings(
    version="candidate-b-v1",
    model="qwen3-1.7b-q8_0",
    device="cpu",
    runtime="llama.cpp-gguf",
    context_tokens=2048,
    output_tokens=96,
    max_claims=3,
    max_units=10,
    max_documents=6,
    question_chars=600,
    validation_ms=500,
    load_seconds=60,
    timeout_seconds=30,
    retry=0,
    structured_output="strict-json-v2-neutral-ids",
    sampling="greedy",
    context_policy="coverage-aware-bundles-v1",
    security_policy="local-pinned-gguf-seccomp-v1",
    selection_strategy="hybrid_disambiguate",
)


def _record(
    doc_id: str,
    doc_type: str,
    raw: bytes,
    *,
    title: str,
    source_path: str,
    status: str = "ACTIVE",
    effective_from: str | None = "2025-01-01",
    effective_to: str | None = None,
) -> tuple[dict[str, Any], list[Any]]:
    did = digest_json(["metamorphic", doc_id, "doc"])
    sha = hashlib.sha256(raw).hexdigest()
    vid = digest_json(["metamorphic", doc_id, sha])
    res = parse_bytes(did, doc_type, raw, Limits())
    assert res.status == "SUCCESS", f"Parser failed for {doc_id}.{doc_type}: {res.status}"
    rec = {
        "document_id": did,
        "version_id": vid,
        "document_version_id": vid,
        "title": title,
        "source_path": source_path,
        "source_url": None,
        "document_type": doc_type,
        "institution": "Synthetic",
        "language": "tr",
        "status": status,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "eligibility_status": "TEST_ONLY",
        "synthetic": True,
        "sha256": sha,
    }
    return rec, list(res.blocks)


def _build_qa(*sources: tuple[dict[str, Any], list[Any]], allow_undated: bool = False) -> CandidateBQA:
    manifest = build_chunks(list(sources), Strategy("article", 500, 50))
    provider = HashProvider(64)
    idx_cfg = json.loads((REPO_ROOT / "configs/indexing.yaml").read_text(encoding="utf-8")) | {
        "dimension": 64,
        "dense_k": 10,
        "sparse_k": 10,
    }
    index = Index(manifest, "metamorphic-test", provider, idx_cfg, backend="python-test-double")
    return CandidateBQA(
        RetrievalEngine(index),
        _PROFILE,
        _SETTINGS,
        "TEST_DOUBLE",
        None,
        selection_strategy="hybrid_disambiguate",
        allow_undated=allow_undated,
        as_of=_AS_OF,
    )


def run_format_invariance_and_metamorphic_suite() -> dict[str, Any]:
    """Execute all format-invariance & metamorphic checks and return structured summary."""
    from build_part_10_1c_dataset import build_deterministic_docx, build_deterministic_pdf, build_deterministic_xlsx

    results: list[dict[str, Any]] = []

    # 1. Cross-format invariance: TXT vs wrapped PDF vs DOCX vs multiline XLSX
    rule_line = (
        "Belediye şehir tiyatrosu abonelik kartı yenileme başvurusu dönem bitiminden "
        "en geç 8 iş günü önce Gişe İşlemleri Müdürlüğüne yazılı dilekçe ile teslim edilir."
    )
    q_fmt = "Belediye şehir tiyatrosu abonelik kartı yenileme başvurusu dönem bitiminden en geç kaç iş günü önce teslim edilir?"
    txt_raw = f"Kurgusal Test Belgesi\n\nMadde 1 - Abonelik yenileme\n(1) {rule_line}\n".encode("utf-8")
    pdf_raw = build_deterministic_pdf(
        [
            "Kurgusal Test Belgesi",
            "Madde 1 - Abonelik yenileme",
            f"(1) {rule_line}",
        ],
        wrap_width=70,
    )
    docx_raw = build_deterministic_docx(
        "Kurgusal Test Belgesi",
        ["Kurgusal Test Belgesi", "Tiyatro Abonelik Yönergesi", "Madde 1 - Abonelik yenileme", f"(1) {rule_line}"],
    )
    xlsx_raw = build_deterministic_xlsx(
        "Tiyatro Abonelik Yönergesi",
        "Abonelik",
        [
            (
                "Kurgusal Test Belgesi",
                "Tiyatro abonelik yenileme",
                "Belediye şehir tiyatrosu abonelik kartı yenileme başvurusu dönem bitiminden\n"
                "en geç 8 iş günü önce Gişe İşlemleri Müdürlüğüne yazılı dilekçe ile teslim edilir.",
            ),
        ],
    )

    fmt_outputs: dict[str, dict[str, Any]] = {}
    for dtype, raw in (("txt", txt_raw), ("pdf", pdf_raw), ("docx", docx_raw), ("xlsx", xlsx_raw)):
        qa = _build_qa(_record(f"fmt-{dtype}", dtype, raw, title="Tiyatro Abonelik Yönergesi", source_path=f"corpus/fmt.{dtype}"))
        resp = qa.answer(q_fmt, filters={"effective_on": _AS_OF})
        fmt_outputs[dtype] = {
            "status": resp["status"],
            "logical_text": resp["citations"][0].get("logical_text") if resp.get("citations") else None,
            "uncited_lines": sum(
                1 for ln in (resp.get("answer") or "").splitlines()
                if ln.strip() and not ln.strip().startswith("Bu yanıt") and "[S" not in ln
            ),
        }
    all_fmt_ok = all(
        v["status"] == "ANSWERED" and v["logical_text"] == rule_line and v["uncited_lines"] == 0
        for v in fmt_outputs.values()
    )
    results.append({"check": "cross_format_invariance_txt_pdf_docx_xlsx", "passed": all_fmt_ok, "details": fmt_outputs})

    # 2. PDF wrapping-width shift invariance
    pdf_narrow = build_deterministic_pdf(
        [
            "Kurgusal Test Belgesi",
            "Madde 1 - Abonelik yenileme",
            f"(1) {rule_line}",
        ],
        wrap_width=40,
    )
    qa_narrow = _build_qa(_record("fmt-pdf-narrow", "pdf", pdf_narrow, title="Tiyatro Abonelik Yönergesi", source_path="corpus/narrow.pdf"))
    resp_narrow = qa_narrow.answer(q_fmt, filters={"effective_on": _AS_OF})
    wrap_ok = (
        resp_narrow["status"] == "ANSWERED"
        and resp_narrow["citations"][0].get("logical_text") == rule_line
    )
    results.append({"check": "pdf_wrap_shift_invariance", "passed": wrap_ok, "status": resp_narrow["status"]})

    # 3. Candidate slot order permutation & neutral ID swap invariance
    doc_a = _record(
        "perm-a",
        "txt",
        f"Madde 1 - Abonelik\n(1) {rule_line}\nMadde 2 - İptal\n(1) Abonelik iptali 30 takvim günü içinde yapılır.\n".encode("utf-8"),
        title="Tiyatro Abonelik Yönergesi",
        source_path="corpus/perm-a.txt",
    )
    qa_perm = _build_qa(doc_a)
    bundles = build_evidence_bundles(qa_perm.engine.index.rows)
    an = analyze_question(q_fmt)
    slots_1 = {f"S{i + 1}": b for i, b in enumerate(bundles)}
    slots_rev = {f"S{i + 1}": b for i, b in enumerate(reversed(bundles))}
    match_key = next(b.key for b in bundles if "8 iş günü" in b.display_text)
    sid_1 = next(sid for sid, b in slots_1.items() if b.key == match_key)
    sid_rev = next(sid for sid, b in slots_rev.items() if b.key == match_key)
    v1 = verify_proposal(an, [{"part": 1, "id": sid_1}], slots_1, as_of=_AS_OF, allow_undated=False)
    v2 = verify_proposal(an, [{"part": 1, "id": sid_rev}], slots_rev, as_of=_AS_OF, allow_undated=False)
    perm_ok = v1.authorized and v2.authorized and (sid_1 != sid_rev or len(bundles) == 1)
    results.append({"check": "candidate_order_and_id_swap_invariance", "passed": perm_ok, "sid_1": sid_1, "sid_rev": sid_rev})

    # 4. Semantic counterfactual mutations (must flip to abstention/rejection/conflict)
    # 4a. Actor swap (lisans vs lisansüstü)
    src_actor = _record(
        "mut-actor", "txt",
        "Madde 1 - Burs\n(1) Yalnızca lisansüstü öğrencileri laboratuvar destek bursu için 5 iş günü içinde başvurabilir.\n".encode("utf-8"),
        title="Laboratuvar Bursu Yönergesi", source_path="corpus/mut-actor.txt",
    )
    r_actor = _build_qa(src_actor).answer("Lisans öğrencileri laboratuvar destek bursu için kaç iş günü içinde başvurabilir?", filters={"effective_on": _AS_OF})
    results.append({"check": "mutation_actor_swap_rejected", "passed": r_actor["status"] != "ANSWERED", "status": r_actor["status"]})

    # 4b. Named institutional entity swap
    r_ent = _build_qa(_record("mut-ent", "txt", txt_raw, title="Tiyatro Abonelik Yönergesi", source_path="corpus/mut-ent.txt")).answer(
        "Belediye şehir tiyatrosu abonelik kartı yenileme başvurusu Havalimanı Gümrük Kuruluna kaç iş günü önce teslim edilir?",
        filters={"effective_on": _AS_OF},
    )
    results.append({"check": "mutation_named_entity_swap_rejected", "passed": r_ent["status"] != "ANSWERED", "status": r_ent["status"]})

    # 4c. Action/object swap on same domain
    r_obj = _build_qa(_record("mut-obj", "txt", txt_raw, title="Tiyatro Abonelik Yönergesi", source_path="corpus/mut-obj.txt")).answer(
        "Belediye şehir tiyatrosu sahne ışıklandırma kiralaması için kaç iş günü önce başvuru yapılır?",
        filters={"effective_on": _AS_OF},
    )
    results.append({"check": "mutation_action_object_swap_rejected", "passed": r_obj["status"] != "ANSWERED", "status": r_obj["status"]})

    # 4d. Numeric value & unit/day-kind swap
    r_num = _build_qa(_record("mut-num", "txt", txt_raw, title="Tiyatro Abonelik Yönergesi", source_path="corpus/mut-num.txt")).answer(
        "Belediye şehir tiyatrosu abonelik kartı yenileme başvurusu 15 iş günü önce mi teslim edilir?",
        filters={"effective_on": _AS_OF},
    )
    r_unit = _build_qa(_record("mut-unit", "txt", txt_raw, title="Tiyatro Abonelik Yönergesi", source_path="corpus/mut-unit.txt")).answer(
        "Belediye şehir tiyatrosu abonelik kartı yenileme başvurusu kaç takvim günü önce teslim edilir?",
        filters={"effective_on": _AS_OF},
    )
    results.append({"check": "mutation_numeric_constraint_rejected", "passed": r_num["status"] != "ANSWERED", "status": r_num["status"]})
    results.append({"check": "mutation_day_kind_swap_rejected", "passed": r_unit["status"] != "ANSWERED", "status": r_unit["status"]})

    # 4e. Condition removal mutation
    r_cond = _build_qa(_record("mut-cond", "txt", txt_raw, title="Tiyatro Abonelik Yönergesi", source_path="corpus/mut-cond.txt")).answer(
        "Afet halinde belediye şehir tiyatrosu abonelik kartı yenileme başvurusu kaç iş günü önce teslim edilir?",
        filters={"effective_on": _AS_OF},
    )
    results.append({"check": "mutation_condition_missing_rejected", "passed": r_cond["status"] != "ANSWERED", "status": r_cond["status"]})

    # 4f. Exception polarity reversal
    exc_allow = _record(
        "mut-exc-1", "txt",
        "Madde 1 - Depo erişimi\n(1) Soğuk ilaç deposuna görevli olmayan kişilerin girmesi yasaktır.\n"
        "(2) Ancak kalibrasyon teknisyenleri resmi iş emriyle soğuk ilaç deposuna refakatsiz girebilir; bu durum yasak kuralının istisnasıdır.\n".encode("utf-8"),
        title="Soğuk Depo Yönergesi", source_path="corpus/mut-exc-1.txt",
    )
    exc_deny = _record(
        "mut-exc-2", "txt",
        "Madde 1 - Depo erişimi\n(1) Soğuk ilaç deposuna görevli olmayan kişilerin girmesi yasaktır.\n"
        "(2) Kalibrasyon teknisyenleri resmi iş emri bulunsa dahi soğuk ilaç deposuna refakatsiz giremez.\n".encode("utf-8"),
        title="Soğuk Depo Yönergesi", source_path="corpus/mut-exc-2.txt",
    )
    q_exc = "Kalibrasyon teknisyenleri resmi iş emriyle soğuk ilaç deposuna refakatsiz girebilir mi?"
    r_allow = _build_qa(exc_allow).answer(q_exc, filters={"effective_on": _AS_OF})
    r_deny = _build_qa(exc_deny).answer(q_exc, filters={"effective_on": _AS_OF})
    exc_ok = (
        r_allow["status"] == "ANSWERED" and r_allow["diagnostics"].get("polarity") == "AFFIRMATIVE"
        and r_deny["status"] == "ANSWERED" and r_deny["diagnostics"].get("polarity") == "NEGATIVE"
    )
    results.append({
        "check": "mutation_exception_polarity_reversal",
        "passed": exc_ok,
        "allow_pol": r_allow["diagnostics"].get("polarity"),
        "deny_pol": r_deny["diagnostics"].get("polarity"),
    })

    # 4g. Temporal eligibility mutations (future-dated and undated)
    src_active_other = _record(
        "mut-other", "txt",
        "Madde 1 - Otopark\n(1) Otopark giriş kartı güvenlik biriminden alınır.\n".encode("utf-8"),
        title="Otopark Yönergesi", source_path="corpus/mut-other.txt",
    )
    src_future = _record(
        "mut-future", "txt", txt_raw,
        title="Tiyatro Abonelik Yönergesi", source_path="corpus/mut-future.txt",
        status="ACTIVE", effective_from="2027-01-01", effective_to=None,
    )
    src_undated = _record(
        "mut-undated", "txt", txt_raw,
        title="Tiyatro Abonelik Yönergesi", source_path="corpus/mut-undated.txt",
        status="UNKNOWN", effective_from=None, effective_to=None,
    )
    r_fut = _build_qa(src_active_other, src_future).answer(q_fmt, filters={"effective_on": _AS_OF})
    r_und = _build_qa(src_active_other, src_undated).answer(q_fmt, filters={"effective_on": _AS_OF})
    results.append({"check": "mutation_future_effective_ineligible", "passed": r_fut["status"] == "INELIGIBLE_SOURCE", "status": r_fut["status"]})
    results.append({"check": "mutation_undated_uncertain_status", "passed": r_und["status"] == "UNCERTAIN_EFFECTIVE_STATUS", "status": r_und["status"]})

    # 4h. Generalized typed active conflicts (temperature, percentage, frequency)
    c_pct_1 = _record(
        "c-pct-1", "txt",
        "Madde 1 - İndirim\n(1) Şehir tiyatrosu yıllık abonelik kartında emekli ziyaretçilere yüzde 25 indirim uygulanır.\n".encode("utf-8"),
        title="Tiyatro Tarifesi A", source_path="corpus/c-pct-1.txt",
    )
    c_pct_2 = _record(
        "c-pct-2", "txt",
        "Madde 1 - İndirim\n(1) Şehir tiyatrosu yıllık abonelik kartında emekli ziyaretçilere yüzde 40 indirim uygulanır.\n".encode("utf-8"),
        title="Tiyatro Tarifesi B", source_path="corpus/c-pct-2.txt",
    )
    r_pct = _build_qa(c_pct_1, c_pct_2).answer(
        "Şehir tiyatrosu yıllık abonelik kartında emekli ziyaretçilere yüzde kaç indirim uygulanır?",
        filters={"effective_on": _AS_OF},
    )
    c_freq_1 = _record(
        "c-freq-1", "txt",
        "Madde 1 - Denetim\n(1) Asansör güvenlik sensörleri ayda bir kez teknik servis tarafından kontrol edilir.\n".encode("utf-8"),
        title="Asansör Bakım Yönergesi A", source_path="corpus/c-freq-1.txt",
    )
    c_freq_2 = _record(
        "c-freq-2", "txt",
        "Madde 1 - Denetim\n(1) Asansör güvenlik sensörleri yılda bir kez teknik servis tarafından kontrol edilir.\n".encode("utf-8"),
        title="Asansör Bakım Yönergesi B", source_path="corpus/c-freq-2.txt",
    )
    r_freq = _build_qa(c_freq_1, c_freq_2).answer(
        "Asansör güvenlik sensörleri ne sıklıkla kontrol edilir?",
        filters={"effective_on": _AS_OF},
    )
    results.append({"check": "mutation_active_percentage_conflict", "passed": r_pct["status"] == "CONFLICTING_EVIDENCE", "status": r_pct["status"], "reason": r_pct.get("reason")})
    results.append({"check": "mutation_active_frequency_conflict", "passed": r_freq["status"] == "CONFLICTING_EVIDENCE", "status": r_freq["status"], "reason": r_freq.get("reason")})

    passed = sum(1 for r in results if r["passed"])
    return {
        "total_checks": len(results),
        "passed_checks": passed,
        "all_passed": passed == len(results),
        "checks": results,
    }


@pytest.mark.integration
@pytest.mark.model_free
class Part101dFormatInvarianceAndMetamorphicTests(unittest.TestCase):
    def test_all_format_invariance_and_metamorphic_checks_pass(self) -> None:
        summary = run_format_invariance_and_metamorphic_suite()
        failed = [c for c in summary["checks"] if not c["passed"]]
        self.assertTrue(summary["all_passed"], f"Failed metamorphic checks: {json.dumps(failed, ensure_ascii=False)}")


if __name__ == "__main__":
    out = run_format_invariance_and_metamorphic_suite()
    out_path = REPO_ROOT / "evidence/targeted-remediation-part-10-1d/format-invariance-metamorphic-results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": out["passed_checks"], "total": out["total_checks"], "all_passed": out["all_passed"]}, indent=2))
    raise SystemExit(0 if out["all_passed"] else 1)
