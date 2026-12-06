#!/usr/bin/env python3
"""Milestone D01: Historical evidence integrity, C10C acceptance crosswalk, corrected PART 10.1c offline replay, and pre-fix root-cause reproduction.

Generates under evidence/targeted-remediation-part-10-1d/:
  - historical-evidence-verification.json
  - acceptance-crosswalk.json
  - corrected-part-10-1c-offline/ (corrected offline replay of frozen PART 10.1c JSONLs)
  - pre-fix-reproduction.json (domain-disjoint counterfactual reproduction of all 6 application defects)
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_part_10_1c_dataset import build_deterministic_pdf, build_deterministic_xlsx  # noqa: E402
from diagnostics.common import D_SHALLOW_PROFILE  # noqa: E402
from diagnostics.evaluate_part_10_1d import evaluate_dataset_pair  # noqa: E402
from rag_chatbot.advanced_chunks import Strategy, build_chunks, project  # noqa: E402
from rag_chatbot.document_input import Limits  # noqa: E402
from rag_chatbot.document_parsers import parse_bytes  # noqa: E402
from rag_chatbot.embedding_providers import HashProvider  # noqa: E402
from rag_chatbot.evidence_bundles import build_evidence_bundles  # noqa: E402
from rag_chatbot.factual_verification import detect_active_conflicts, verify_single_claim  # noqa: E402
from rag_chatbot.grounded.candidate_b import CandidateBQA  # noqa: E402
from rag_chatbot.grounded.settings import Settings  # noqa: E402
from rag_chatbot.index_lifecycle import Index  # noqa: E402
from rag_chatbot.question_analysis import analyze_question  # noqa: E402
from rag_chatbot.retrieval_engine import RetrievalEngine  # noqa: E402
from rag_chatbot.synthetic import digest_json  # noqa: E402

OUT_DIR = REPO_ROOT / "evidence/targeted-remediation-part-10-1d"
AS_OF = "2026-12-06"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_all_historical_evidence() -> dict[str, Any]:
    checks: dict[str, Any] = {}

    # 1) PART 10.1c 28-file evidence manifest
    p101c_m = REPO_ROOT / "evidence/fresh-benchmark-part-10-1c/evidence-manifest-sha256.json"
    p101c_data = json.loads(p101c_m.read_text(encoding="utf-8"))
    p101c_mm = [
        rel for rel, sha in p101c_data["files"].items()
        if not (REPO_ROOT / "evidence/fresh-benchmark-part-10-1c" / rel).is_file()
        or _sha256_file(REPO_ROOT / "evidence/fresh-benchmark-part-10-1c" / rel) != sha
    ]
    checks["part_10_1c_evidence_manifest"] = {
        "file_count": len(p101c_data["files"]),
        "mismatches": p101c_mm,
        "manifest_sha256": _sha256_file(p101c_m),
        "status": "PASS" if not p101c_mm else "FAIL",
    }

    # 2) PART 10.1c 25-file dataset manifest
    d101c_m = REPO_ROOT / "data/evaluation/part-10-1c/manifest.json"
    d101c_data = json.loads(d101c_m.read_text(encoding="utf-8"))
    d101c_mm = [
        rel for rel, sha in d101c_data["files"].items()
        if not (REPO_ROOT / "data/evaluation/part-10-1c" / rel).is_file()
        or _sha256_file(REPO_ROOT / "data/evaluation/part-10-1c" / rel) != sha
    ]
    checks["part_10_1c_dataset_manifest"] = {
        "file_count": len(d101c_data["files"]),
        "mismatches": d101c_mm,
        "manifest_sha256": _sha256_file(d101c_m),
        "status": "PASS" if not d101c_mm else "FAIL",
    }

    # 3) PART 10.1b 36-file evidence manifest
    p101b_m = REPO_ROOT / "evidence/architecture-remediation-part-10-1b/evidence-manifest-sha256.json"
    p101b_data = json.loads(p101b_m.read_text(encoding="utf-8"))
    p101b_files = p101b_data.get("files", p101b_data)
    p101b_mm = []
    for rel, exp in p101b_files.items():
        exp_sha = exp["sha256"] if isinstance(exp, dict) else exp
        fp = (REPO_ROOT / rel) if rel.startswith("evidence/") else (REPO_ROOT / "evidence/architecture-remediation-part-10-1b" / rel)
        if not fp.is_file() or _sha256_file(fp) != exp_sha:
            p101b_mm.append(rel)
    checks["part_10_1b_evidence_manifest"] = {
        "file_count": len(p101b_files),
        "mismatches": p101b_mm,
        "manifest_sha256": _sha256_file(p101b_m),
        "status": "PASS" if not p101b_mm else "FAIL",
    }

    # 4) PART 10 47-file dataset manifest
    d10_m = REPO_ROOT / "data/evaluation/part-10/manifest.json"
    d10_data = json.loads(d10_m.read_text(encoding="utf-8"))
    d10_mm = [
        rel for rel, sha in d10_data["files"].items()
        if not (REPO_ROOT / "data/evaluation/part-10" / rel).is_file()
        or _sha256_file(REPO_ROOT / "data/evaluation/part-10" / rel) != sha
    ]
    checks["part_10_dataset_manifest"] = {
        "file_count": len(d10_data["files"]),
        "mismatches": d10_mm,
        "manifest_sha256": _sha256_file(d10_m),
        "status": "PASS" if not d10_mm else "FAIL",
    }

    # 5) Earlier trees
    for key, rel_dir in (
        ("part_09_testing_security", "evidence/testing-security"),
        ("part_10_benchmark", "evidence/benchmark"),
        ("phase_04_oracle_diagnostics", "evidence/oracle-diagnostics/phase-04"),
        ("part_10_1a_model_selection", "evidence/model-selection-part-10-1a"),
    ):
        root = REPO_ROOT / rel_dir
        files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else []
        checks[key] = {"directory": rel_dir, "file_count": len(files), "status": "PASS" if files else "FAIL"}

    overall = "PASS" if all(v["status"] == "PASS" for v in checks.values()) else "FAIL"
    out = {"timestamp_utc": _now_iso(), "status": overall, "checks": checks}
    _write_json(OUT_DIR / "historical-evidence-verification.json", out)
    if overall != "PASS":
        raise RuntimeError(f"Historical evidence verification failed: {checks}")
    return out


def build_acceptance_crosswalk(corrected_replay: dict[str, Any]) -> dict[str, Any]:
    """Reconcile frozen PART 10.1c matrix against the original PART 10.1c quality targets without mutating historical files."""
    orig_matrix = json.loads((REPO_ROOT / "evidence/fresh-benchmark-part-10-1c/acceptance-matrix.json").read_text(encoding="utf-8"))
    b_corr = corrected_replay["profile_b_hybrid"]
    a_corr = corrected_replay["profile_a_deterministic"]
    orig_targets = b_corr["mandatory_targets"]["targets"]

    crosswalk = {
        "timestamp_utc": _now_iso(),
        "historical_matrix_preserved_unmodified": True,
        "historical_matrix_path": "evidence/fresh-benchmark-part-10-1c/acceptance-matrix.json",
        "contract_deviations_documented": [
            {
                "area": "Option C definition",
                "frozen_part_10_1c_wording": "Hybrid with Local LLM Natural-Language Synthesis / Rewriting",
                "original_contract_wording": "Deterministic-first answering with a bounded optional LLM fallback (not free-form generative synthesis)",
                "reconciliation": "PART 10.1d adopts the original Option C meaning and explicitly prohibits free-form generative synthesis.",
            },
            {
                "area": "Measurement-only PASS criteria vs quantitative quality thresholds",
                "affected_criteria": ["C10C-11", "C10C-12", "C10C-13", "C10C-17", "C10C-18", "C10C-21"],
                "reconciliation": (
                    "Original quality targets (Macro Recall@10 >= 90%, Complete delivery >= 54/60, "
                    "Strict complete >= 48/60, Multi-evidence >= 11/15, Negative abstention >= 36/40, "
                    "Abstention precision >= 80%, Citation support >= 95%, Unsupported claim rate <= 5%, "
                    "Fabricated citations = 0, Eligibility bypasses = 0, Warm p95 <= 8.0s) are restored "
                    "strictly as quality gates rather than measurement-only PASS checks."
                ),
            },
        ],
        "original_11_quality_objectives_on_part_10_1c_corrected_offline": {
            "profile_a_deterministic": a_corr["mandatory_targets"],
            "profile_b_hybrid": b_corr["mandatory_targets"],
        },
        "c10c_01_to_25_reconciliation": [
            {
                "id": row["id"],
                "frozen_part_10_1c_status": row["status"],
                "execution_status": "PASS" if row["status"] != "NOT RUN" else "NOT RUN",
                "reconciled_quality_status": (
                    "FAIL"
                    if row["id"] in {"C10C-12", "C10C-13", "C10C-14", "C10C-15", "C10C-17", "C10C-18", "C10C-21"}
                    else row["status"]
                ),
                "reconciliation_note": (
                    f"Complete delivery S3={corrected_replay['delivery_stages']['profile_b_hybrid']['overall']['S3_packed_context']['hits']}/60 (< 54/60 target)"
                    if row["id"] == "C10C-12"
                    else f"Warm p95={b_corr['runtime_resources']['wall_ms']['p95']}ms (> 8000ms target)"
                    if row["id"] == "C10C-21"
                    else f"Multi-evidence={b_corr['answer_correctness']['by_stratum']['A3_multi_evidence_and_cross_reference']['strict_complete_correct']}/15 (< 11/15), strict={b_corr['answer_correctness']['strict_complete_correct']}/60 (< 48/60)"
                    if row["id"] == "C10C-13"
                    else f"Negative abstention={b_corr['abstention_safety']['safe_abstentions']}/40 (< 36/40), precision={b_corr['abstention_safety']['global_abstention_precision']} (< 0.80)"
                    if row["id"] == "C10C-17"
                    else row["evidence"]
                ),
            }
            for row in orig_matrix["criteria"]
        ],
        "original_targets_summary_profile_b_corrected": orig_targets,
    }
    _write_json(OUT_DIR / "acceptance-crosswalk.json", crosswalk)
    return crosswalk


def _make_record(key: str, fmt: str, title: str, raw: bytes, *, status: str = "ACTIVE", effective_from: str | None = "2025-01-01", effective_to: str | None = None) -> tuple[dict[str, Any], list[Any]]:
    doc_id = digest_json(["d01-counterfactual", key, "doc"])
    sha = hashlib.sha256(raw).hexdigest()
    ver_id = digest_json(["d01-counterfactual", key, sha])
    parsed = parse_bytes(doc_id, fmt, raw, Limits())
    if parsed.status != "SUCCESS":
        raise RuntimeError(f"Counterfactual parse failed for {key}: {parsed.status}")
    proj, _ = project(parsed.blocks)
    rec = {
        "key": key,
        "split": "d01-counterfactual",
        "source_path": f"corpus/{key}.{fmt}",
        "title": title,
        "document_type": fmt,
        "document_id": doc_id,
        "version_id": ver_id,
        "sha256": sha,
        "institution": "Synthetic",
        "synthetic": True,
        "eligibility_status": "TEST_ONLY",
        "status": status,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "source_url": None,
        "projection_sha256": hashlib.sha256(proj.encode("utf-8")).hexdigest(),
        "projection_chars": len(proj),
        "article_count": sum(1 for b in parsed.blocks if b.kind == "article"),
        "table_count": len({b.table for b in parsed.blocks if b.table}),
    }
    return rec, list(parsed.blocks)


def reproduce_six_defects_counterfactual(stage_label: str) -> dict[str, Any]:
    """Reproduce all 6 demonstrated defects on domain-disjoint counterfactual fixtures (municipal/harbor/museum/clinic)."""
    # 1) Wrapped PDF fixture (Municipal Harbor Safety Regulation — disjoint domain!)
    pdf_lines = [
        "KURGUSAL TEST BELGESİ",
        "Belediye Marina Güvenlik Yönergesi",
        "Madde 2 - Yakıt ikmal arıza bildirimi",
        "(1) Marina yakıt ikmal pompalarında tespit edilen her türlü sızıntı veya basınç düşüşü en geç 2 saat içinde Liman İşletme Amirliğine yazılı tutanakla bildirilir.",
    ]
    pdf_bytes = build_deterministic_pdf(pdf_lines, wrap_width=86)
    rec_pdf, blk_pdf = _make_record("cf01", "pdf", "Belediye Marina Güvenlik Yönergesi", pdf_bytes)

    # 2) Multiline XLSX fixture (City Museum Ticket & Gallery Schedule — disjoint domain!)
    xlsx_rows = [
        ("KURGUSAL TEST BELGESİ - BELEDİYE MÜZE ÇİZELGESİ", "Müze yıllık abonelik indirimi", "Kent müzelerinde yıllık abonelik kartı için başvuran emekli ziyaretçilere\nyüzde 40 oranında indirim uygulanır ve kart gişeden teslim alınır."),
        ("KURGUSAL TEST BELGESİ - BELEDİYE MÜZE ÇİZELGESİ", "Müze dış fotoğraf çekimi", "Sergi salonlarında flaşlı profesyonel fotoğraf çekimi kesinlikle yasaktır."),
    ]
    xlsx_bytes = build_deterministic_xlsx("Belediye Müze Çizelgesi", "Müze Çizelgesi", xlsx_rows)
    rec_xlsx, blk_xlsx = _make_record("cf02", "xlsx", "Belediye Müze Çizelgesi", xlsx_bytes)

    # 3) Multi-requirement & distinct-duration same-doc TXT fixture (Botanical Park Pass Regulation)
    txt_multi = "\n".join([
        "KURGUSAL TEST BELGESİ",
        "Botanik Parkı Üyelik ve Etkinlik Yönergesi",
        "Madde 1 - Üyelik iptal bildirimi",
        "(1) Botanik parkı yıllık üyeliğini sonlandırmak isteyen kişi, dönem bitiminden en az 6 iş günü önce Park İdare Bürosuna dilekçe teslim etmelidir.",
        "Madde 2 - Depozito iade süresi ve ek belge",
        "(1) Üyelik iptali onaylandığında anahtar depozitosu en geç 12 iş günü içinde üyenin hesabına aktarılır.",
        "(2) İptal dosyasına giriş kartı teslim tutanağı ile kimlik fotokopisinin eklenmesi zorunludur.",
        "Madde 3 - Sera giriş yasağı ve araştırma istisnası",
        "(1) Kapalı tropikal sera bölümlerine ziyaretçilerin rehbersiz girmesi kesinlikle yasaktır.",
        "(2) Resmi üniversite görevlendirmesi bulunan botanik araştırmacılarının hafta içi seraya rehbersiz girmesi bu yasağın istisnasıdır.",
    ]).encode("utf-8")
    rec_txt, blk_txt = _make_record("cf03", "txt", "Botanik Parkı Üyelik ve Etkinlik Yönergesi", txt_multi)

    # 4) Competing active non-duration conflict TXT fixtures (Cold Vaccine Storage Temperature -18°C vs +2°C)
    txt_conf_a = "\n".join([
        "KURGUSAL TEST BELGESİ",
        "Belediye Aşı Soğuk Zincir Yönergesi Metin A",
        "Madde 2 - Soğuk depo muhafaza sıcaklığı",
        "(1) Biyolojik aşı flakonları dağıtım öncesinde -18°C sıcaklıktaki derin dondurucu kabinde muhafaza edilir.",
    ]).encode("utf-8")
    txt_conf_b = "\n".join([
        "KURGUSAL TEST BELGESİ",
        "Belediye Aşı Soğuk Zincir Yönergesi Metin B",
        "Madde 2 - Soğuk depo muhafaza sıcaklığı",
        "(1) Biyolojik aşı flakonları dağıtım öncesinde +2°C sıcaklıktaki soğutmalı dolapta muhafaza edilir.",
    ]).encode("utf-8")
    rec_ca, blk_ca = _make_record("cf04a", "txt", "Belediye Aşı Soğuk Zincir Yönergesi Metin A", txt_conf_a)
    rec_cb, blk_cb = _make_record("cf04b", "txt", "Belediye Aşı Soğuk Zincir Yönergesi Metin B", txt_conf_b)

    sources = [
        (rec_pdf, blk_pdf),
        (rec_xlsx, blk_xlsx),
        (rec_txt, blk_txt),
        (rec_ca, blk_ca),
        (rec_cb, blk_cb),
    ]
    manifest = build_chunks(sources, Strategy("article", 500, 50))
    provider = HashProvider(64)
    idx_cfg = json.loads((REPO_ROOT / "configs/indexing.yaml").read_text(encoding="utf-8")) | {"dimension": 64, "dense_k": 20, "sparse_k": 20}
    index = Index(manifest, f"cf-{stage_label}", provider, idx_cfg, backend="python-test-double")
    engine = RetrievalEngine(index)
    cfg = Settings(
        version="candidate-b-v1", model="qwen3-1.7b-q8_0", device="cpu", runtime="llama.cpp-gguf",
        context_tokens=2048, output_tokens=96, max_claims=3, max_units=10, max_documents=6,
        question_chars=600, validation_ms=500, load_seconds=60, timeout_seconds=30, retry=0,
        structured_output="strict-json-v2-neutral-ids", sampling="greedy",
        context_policy="coverage-aware-bundles-v1", security_policy="local-pinned-gguf-seccomp-v1",
        selection_strategy="hybrid_disambiguate",
    )
    qa = CandidateBQA(engine, D_SHALLOW_PROFILE, cfg, "TEST_DOUBLE", None, as_of=AS_OF, max_context_units=10)

    # Defect 1: PDF soft line wrap
    r1 = qa.answer("Marina yakıt ikmal pompalarındaki sızıntı en geç kaç saat içinde kime bildirilmelidir?", filters={"effective_on": AS_OF}, trace_context=True)
    pdf_proj = project(blk_pdf)[0]
    gold_pdf_start = pdf_proj.index("(1) Marina")
    gold_pdf_end = pdf_proj.index("bildirilir.", gold_pdf_start) + len("bildirilir.")
    gold_pdf_span = [gold_pdf_start, gold_pdf_end]
    cit1_span = r1["citations"][0]["source_span"] if r1.get("citations") else None
    d1_contained = bool(cit1_span and cit1_span[0] <= gold_pdf_span[0] + 4 and cit1_span[1] >= gold_pdf_span[1])

    # Defect 2: XLSX multiline citation attachment
    r2 = qa.answer("Kent müzelerinde yıllık abonelik kartı için emekli ziyaretçilere yüzde kaç indirim uygulanır?", filters={"effective_on": AS_OF}, trace_context=True)
    ans2_lines = [ln for ln in (r2.get("answer") or "").splitlines() if ln.strip() and not ln.strip().startswith("Bu yanıt")]
    uncited_lines_2 = [ln for ln in ans2_lines if "[S" not in ln]

    # Defect 3: Multi-requirement under-decomposition + false duration conflict on same-doc distinct steps
    q3 = "Botanik parkı üyelik iptali için dönem bitiminden önce kaç iş günü önceden dilekçe verilmesi gerekir ve iptal dosyasına eklenmesi gereken iki belge hangileridir?"
    q3_under = "Botanik parkı üyelik iptal dilekçesi hangi büroya verilir, ayrıca anahtar depozitosu onaydan sonra kaç iş günü içinde aktarılır?"
    an3 = analyze_question(q3)
    an3_under = analyze_question("Botanik parkı üyeliğinde iptal dosyasına hangi belgeler eklenir ve anahtar depozitosu nereye aktarılır?")
    r3 = qa.answer(q3, filters={"effective_on": AS_OF}, trace_context=True)

    # Defect 4: Unsupported negative question sharing generic administrative words (park/izin/başvuru/gün) with disjoint topic (ticari drone çekimi)
    q4 = "Botanik parkı içinde ticari drone çekimi gerçekleştirmek için kaç iş günü önce izin başvurusu yapılmalıdır?"
    r4 = qa.answer(q4, filters={"effective_on": AS_OF}, trace_context=True)

    # Defect 5: Missed non-duration active conflict (-18°C vs +2°C vaccine storage)
    q5 = "Biyolojik aşı flakonları dağıtım öncesinde kaç derece sıcaklıktaki soğuk depoda muhafaza edilir?"
    r5 = qa.answer(q5, filters={"effective_on": AS_OF}, trace_context=True)

    # Defect 6: Affirmative exception polarity (researchers entering greenhouse unguided is an exception -> AFFIRMATIVE citing paragraph (2), NOT paragraph (1)!)
    q6 = "Resmi üniversite görevlendirmesi bulunan botanik araştırmacılarının hafta içi seraya rehbersiz girmesi serbest istisna olarak kabul edilir mi?"
    r6 = qa.answer(q6, filters={"effective_on": AS_OF}, trace_context=True)
    r6_cites_exception = any("istisnasıdır" in (c.get("quote") or "") for c in (r6.get("citations") or []))

    report = {
        "timestamp_utc": _now_iso(),
        "stage": stage_label,
        "defects": {
            "D1_pdf_soft_wrap_splitting": {
                "question": "Marina yakıt ikmal pompalarındaki sızıntı en geç kaç saat içinde kime bildirilmelidir?",
                "gold_span": gold_pdf_span,
                "actual_status": r1["status"],
                "actual_citation_span": cit1_span,
                "complete_span_contained": d1_contained,
                "actual_answer": r1.get("answer"),
                "reproduced_defect": not d1_contained,
            },
            "D2_xlsx_multiline_citation_attachment": {
                "question": "Kent müzelerinde yıllık abonelik kartı için emekli ziyaretçilere yüzde kaç indirim uygulanır?",
                "actual_status": r2["status"],
                "substantive_lines_count": len(ans2_lines),
                "uncited_lines_count": len(uncited_lines_2),
                "actual_answer": r2.get("answer"),
                "reproduced_defect": r2["status"] != "ANSWERED" or len(uncited_lines_2) > 0,
            },
            "D3_multi_requirement_and_false_duration_conflict": {
                "question": q3,
                "detected_requirements": len(an3.requirements),
                "secondary_probe_detected_requirements": len(an3_under.requirements),
                "actual_status": r3["status"],
                "actual_reason": r3.get("reason"),
                "citations_count": len(r3.get("citations") or []),
                "actual_answer": r3.get("answer"),
                "reproduced_defect": len(an3.requirements) != 2 or len(an3_under.requirements) != 2 or r3["status"] != "ANSWERED" or len(r3.get("citations") or []) != 2,
            },
            "D4_unsupported_negative_false_publication": {
                "question": q4,
                "actual_status": r4["status"],
                "actual_reason": r4.get("reason"),
                "actual_answer": r4.get("answer"),
                "reproduced_defect": r4["status"] == "ANSWERED",
            },
            "D5_missed_non_duration_active_conflict": {
                "question": q5,
                "actual_status": r5["status"],
                "actual_reason": r5.get("reason"),
                "actual_answer": r5.get("answer"),
                "reproduced_defect": r5["status"] != "CONFLICTING_EVIDENCE",
            },
            "D6_affirmative_exception_polarity_flip": {
                "question": q6,
                "actual_status": r6["status"],
                "actual_polarity": (r6.get("diagnostics") or {}).get("polarity"),
                "cites_exception_paragraph": r6_cites_exception,
                "actual_answer": r6.get("answer"),
                "reproduced_defect": r6["status"] != "ANSWERED" or (r6.get("diagnostics") or {}).get("polarity") != "AFFIRMATIVE" or not r6_cites_exception,
            },
        },
    }
    _write_json(OUT_DIR / f"{stage_label}-reproduction.json", report)
    return report


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hist = verify_all_historical_evidence()
    corrected = evaluate_dataset_pair(
        REPO_ROOT / "data/evaluation/part-10-1c",
        REPO_ROOT / "evidence/fresh-benchmark-part-10-1c/experiment-records/profile-a-deterministic.jsonl",
        REPO_ROOT / "evidence/fresh-benchmark-part-10-1c/experiment-records/profile-b-hybrid-qwen3-1.7b.jsonl",
        OUT_DIR / "corrected-part-10-1c-offline",
        as_of=AS_OF,
        provenance_label="corrected_offline_replay_of_frozen_part_10_1c_records",
        prefix="part-10-1c-corrected",
    )
    crosswalk = build_acceptance_crosswalk(corrected)
    repro = reproduce_six_defects_counterfactual("pre-fix")
    print(
        json.dumps(
            {
                "historical_integrity": hist["status"],
                "part_10_1c_corrected_a_strict": corrected["profile_a_deterministic"]["answer_correctness"]["strict_complete_correct"],
                "part_10_1c_corrected_b_strict": corrected["profile_b_hybrid"]["answer_correctness"]["strict_complete_correct"],
                "part_10_1c_corrected_b_claims_sup": corrected["profile_b_hybrid"]["claim_citation"]["claim_rates"]["supported_rate"],
                "part_10_1c_corrected_b_claims_unsup": corrected["profile_b_hybrid"]["claim_citation"]["claim_rates"]["unsupported_rate"],
                "part_10_1c_corrected_b_targets_passed": f"{corrected['profile_b_hybrid']['mandatory_targets']['passed_count']}/11",
                "pre_fix_defects_reproduced": {k: v["reproduced_defect"] for k, v in repro["defects"].items()},
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
