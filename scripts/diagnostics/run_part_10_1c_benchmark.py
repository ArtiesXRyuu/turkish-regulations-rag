#!/usr/bin/env python3
"""Frozen PART 10.1c unseen benchmark execution harness for Profile A and Profile B.

STRICT LABEL ISOLATION:
- Reads ONLY data/evaluation/part-10-1c/{manifest.json,registry.json,questions.json,corpus/...}.
- NEVER opens or imports labels.json during execution.
- Preserves COMPLETE UNTRUNCATED answers, citations, retrieval top-10, packed context,
  raw model outputs, verification details, timings, tokens, and resource telemetry under
  evidence/fresh-benchmark-part-10-1c/experiment-records/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from diagnostics.common import D_SHALLOW_PROFILE, get_system_resources  # noqa: E402
from rag_chatbot.advanced_chunks import Strategy, build_chunks  # noqa: E402
from rag_chatbot.document_input import Limits  # noqa: E402
from rag_chatbot.document_parsers import parse_bytes  # noqa: E402
from rag_chatbot.embedding_providers import LocalSafetensorProvider, ModelSpec  # noqa: E402
from rag_chatbot.evidence_bundles import (  # noqa: E402
    build_evidence_bundles,
    pack_coverage_aware_context,
    retrieve_requirement_candidates,
)
from rag_chatbot.grounded.candidate_b import CandidateBQA  # noqa: E402
from rag_chatbot.grounded.gguf_runtime import (  # noqa: E402
    LocalGGUFGeneration,
    resolve_local_gguf_artifacts,
    verify_gguf_artifact,
    verify_runtime_tree,
)
from rag_chatbot.grounded.settings import Settings  # noqa: E402
from rag_chatbot.index_lifecycle import EXCLUDED_STATUSES, Index  # noqa: E402
from rag_chatbot.indexing_corpus import read_json  # noqa: E402
from rag_chatbot.model_inventory import MODELS, verify_artifacts  # noqa: E402
from rag_chatbot.model_worker import ModelWorker  # noqa: E402
from rag_chatbot.question_analysis import analyze_question  # noqa: E402
from rag_chatbot.retrieval_engine import RetrievalEngine, candidates as eligible_chunk_ids  # noqa: E402

DATASET_ROOT = REPO_ROOT / "data/evaluation/part-10-1c"
OUT_ROOT = REPO_ROOT / "evidence/fresh-benchmark-part-10-1c"
RECORDS_DIR = OUT_ROOT / "experiment-records"
AS_OF_DEFAULT = "2026-12-06"
TECHNICAL_FAILURE_STATUSES = {
    "TIMEOUT",
    "INTERNAL_ERROR",
    "MODEL_UNAVAILABLE",
    "INVALID_MODEL_OUTPUT",
    "DISABLED",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parent_rss_mib() -> float:
    # Linux ru_maxrss is in KiB
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss_kib / 1024.0, 2)


def _swap_used_mib() -> float:
    mem: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                mem[parts[0].rstrip(":")] = int(parts[1])
    except OSError:
        return 0.0
    return round(max(0, mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)) / 1024.0, 2)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def _parse_corpus_record(root: Path, record: dict[str, Any]) -> list[Any]:
    rel = Path(record["source_path"])
    if rel.is_absolute() or ".." in rel.parts or rel.parent != Path("corpus"):
        raise ValueError(f"Invalid corpus source_path: {rel}")
    path = root / rel
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Unexpected corpus file: {path}")
    raw = path.read_bytes()
    if _sha256_bytes(raw) != record["sha256"]:
        raise ValueError(f"Corpus SHA-256 mismatch: {rel}")
    res = parse_bytes(record["document_id"], record["document_type"], raw, Limits())
    if res.status != "SUCCESS":
        raise ValueError(f"Corpus parser failed for {rel}: {res.status}")
    return res.blocks


def verify_and_load_unlabeled_inputs(dataset_root: Path) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Load ONLY manifest, registry, questions, and corpus bytes — NEVER labels.json."""
    manifest_path = dataset_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _sha256_file(manifest_path)
    files = manifest["files"]

    for fname in ("registry.json", "questions.json"):
        if fname not in files:
            raise ValueError(f"Missing {fname} in dataset manifest")
        if _sha256_file(dataset_root / fname) != files[fname]:
            raise ValueError(f"Frozen dataset input changed: {fname}")

    registry = json.loads((dataset_root / "registry.json").read_text(encoding="utf-8"))
    questions = json.loads((dataset_root / "questions.json").read_text(encoding="utf-8"))

    for row in registry:
        sp = row["source_path"]
        if sp not in files:
            raise ValueError(f"Corpus file missing from manifest: {sp}")
        if _sha256_file(dataset_root / sp) != files[sp]:
            raise ValueError(f"Frozen corpus file changed: {sp}")

    return manifest_sha, registry, questions


def verify_application_not_modified() -> str:
    id_path = OUT_ROOT / "application-config-identities.json"
    if not id_path.is_file():
        raise RuntimeError("Missing frozen application-config-identities.json; run freeze_part_10_1c_protocol.py first")
    frozen = json.loads(id_path.read_text(encoding="utf-8"))
    for group in ("src_files_sha256", "config_files_sha256"):
        for rel, exp_sha in frozen[group].items():
            actual = _sha256_file(REPO_ROOT / rel)
            if actual != exp_sha:
                raise RuntimeError(f"Application/config file modified after protocol freeze: {rel}")
    return str(frozen["combined_application_sha256"])


def build_frozen_index(dataset_root: Path, registry: list[dict[str, Any]], manifest_sha: str) -> tuple[RetrievalEngine, dict[str, Any]]:
    t0 = time.perf_counter()
    models_root = REPO_ROOT / ".rag-models"
    bert_desc, bert_chk = read_json(models_root, Path("part-06.7-bert.json"), 131072)
    bert_snap = models_root / f"{bert_chk}-snapshot"
    verify_artifacts(bert_snap, MODELS["bert"]["files"])
    bert_spec = ModelSpec(**bert_desc["spec"])
    bert_provider = LocalSafetensorProvider(bert_snap, bert_spec, bert_desc["files"], enabled=True)

    sources = [
        (row, _parse_corpus_record(dataset_root, row))
        for row in registry
        if row["status"] not in EXCLUDED_STATUSES
    ]
    chunk_manifest = build_chunks(sources, Strategy("article", 500, 50))
    idx_config = json.loads((REPO_ROOT / "configs/indexing.yaml").read_text(encoding="utf-8")) | {
        "dimension": bert_provider.spec.dimension,
        "dense_k": 20,
        "sparse_k": 20,
    }
    index = Index(chunk_manifest, manifest_sha, bert_provider, idx_config, backend="faiss")
    engine = RetrievalEngine(index)
    build_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    meta = {
        "bert_model_id": bert_spec.model_id,
        "bert_revision": bert_spec.revision,
        "indexed_documents": len(sources),
        "indexed_chunks": len(index.rows),
        "index_backend": "faiss",
        "index_build_ms": build_ms,
    }
    return engine, meta


def _capture_readonly_delivery_trace(
    engine: RetrievalEngine,
    question: str,
    as_of: str,
    settings: Settings,
    max_context_units: int = 10,
) -> dict[str, Any]:
    """Read-only trace of retrieval top-10, candidate bundle pool, and packed slots (no gold labels)."""
    ret = engine.retrieve(question, D_SHALLOW_PROFILE, filters={"effective_on": as_of})
    top10 = []
    for rank, item in enumerate(ret.get("pool", [])[:10], 1):
        span = item.get("source_span") or [item.get("span_start", 0), item.get("span_end", 0)]
        top10.append(
            {
                "rank": rank,
                "chunk_id": item.get("chunk_id"),
                "document_id": item.get("document_id"),
                "document_version_id": item.get("document_version_id"),
                "source_path": item.get("source_path"),
                "title": item.get("title"),
                "document_status": item.get("document_status"),
                "score": round(float(item.get("score", 0.0)), 6),
                "dense_score": round(float(item.get("dense_score", 0.0)), 6) if item.get("dense_score") is not None else None,
                "sparse_score": round(float(item.get("sparse_score", 0.0)), 6) if item.get("sparse_score") is not None else None,
                "span_start": int(span[0]) if len(span) == 2 else 0,
                "span_end": int(span[1]) if len(span) == 2 else 0,
            }
        )

    rows = engine.index.rows
    active_ids = eligible_chunk_ids(rows, {"effective_on": as_of})
    eligible_rows = [r for r in rows if r["chunk_id"] in active_ids]
    analysis = analyze_question(question)
    pool_keys: list[list[Any]] = []
    packed_slots: list[dict[str, Any]] = []
    if eligible_rows and analysis.requirements:
        ret_data = retrieve_requirement_candidates(
            engine, D_SHALLOW_PROFILE, analysis, eligible_rows, search_filters={"effective_on": as_of}
        )
        seen_keys: set[tuple[str, int, int]] = set()
        for rc_list in ret_data.get("per_requirement", {}).values():
            for rc in rc_list:
                if rc.bundle.key not in seen_keys:
                    seen_keys.add(rc.bundle.key)
                    pool_keys.append([rc.bundle.key[0], rc.bundle.key[1], rc.bundle.key[2]])
        packed = pack_coverage_aware_context(
            analysis,
            ret_data["per_requirement"],
            max_units=min(max_context_units, settings.max_units),
            max_per_requirement=5,
            context_tokens=settings.context_tokens,
            output_tokens=settings.output_tokens,
            id_prefix="S",
        )
        for sid, b in packed.slots.items():
            packed_slots.append(
                {
                    "id": sid,
                    "document_id": b.row["document_id"],
                    "document_version_id": b.row["document_version_id"],
                    "source_path": b.row["source_path"],
                    "title": b.row["title"],
                    "article": b.unit.article,
                    "source_span": [b.unit.span.start, b.unit.span.end],
                    "quote": b.unit.span.text,
                    "scope": [s.text for s in b.scope],
                    "qualifiers": [{"source_span": [q.start, q.end], "text": q.text} for q in b.sibling_qualifiers],
                    "cross_references": [
                        {
                            "referenced_article": x.referenced_article,
                            "target_version_id": x.target_version_id,
                            "target_title": x.target_title,
                            "target_span": list(x.target_span) if x.target_span else None,
                            "target_text": x.target_text,
                            "resolved": x.resolved,
                        }
                        for x in b.cross_references
                    ],
                }
            )
    return {
        "retrieval_top10": top10,
        "retrieval_pool_keys": pool_keys,
        "packed_context": packed_slots,
    }


def _settings_for_profile(profile: str, timeout_seconds: int) -> Settings:
    if profile == "deterministic":
        return Settings(
            version="candidate-b-v1",
            model="none-deterministic-bert-extractive",
            device="cpu",
            runtime="deterministic-candidate-b",
            context_tokens=2048,
            output_tokens=96,
            max_claims=3,
            max_units=10,
            max_documents=6,
            question_chars=600,
            validation_ms=500,
            load_seconds=60,
            timeout_seconds=timeout_seconds,
            retry=0,
            structured_output="none",
            sampling="deterministic",
            context_policy="coverage-aware-bundles-v1",
            security_policy="local-bert-only-no-llm",
            selection_strategy="hybrid_disambiguate",
        )
    return Settings(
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
        timeout_seconds=timeout_seconds,
        retry=0,
        structured_output="strict-json-v2-neutral-ids",
        sampling="greedy",
        context_policy="coverage-aware-bundles-v1",
        security_policy="local-pinned-gguf-seccomp-v1",
        selection_strategy="hybrid_disambiguate",
    )


def run_profile(
    profile: str,
    *,
    dataset_root: Path = DATASET_ROOT,
    as_of: str = AS_OF_DEFAULT,
    timeout_seconds: int = 90,
    resume: bool = True,
    max_questions: int | None = None,
) -> dict[str, Any]:
    app_sha = verify_application_not_modified()
    manifest_sha, registry, questions = verify_and_load_unlabeled_inputs(dataset_root)
    if max_questions is not None:
        questions = questions[:max_questions]

    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    if profile == "deterministic":
        jsonl_path = RECORDS_DIR / "profile-a-deterministic.jsonl"
        meta_path = RECORDS_DIR / "profile-a-run-metadata.json"
        profile_id = "A_deterministic_bert_extractive"
    else:
        jsonl_path = RECORDS_DIR / "profile-b-hybrid-qwen3-1.7b.jsonl"
        meta_path = RECORDS_DIR / "profile-b-run-metadata.json"
        profile_id = "B_hybrid_candidate_b_qwen3_1_7b_q8_0"

    if not resume and jsonl_path.exists():
        jsonl_path.unlink()

    existing = {row["id"]: row for row in _load_jsonl(jsonl_path)}
    engine, index_meta = build_frozen_index(dataset_root, registry, manifest_sha)
    cfg = _settings_for_profile(profile, timeout_seconds)

    run_started = time.perf_counter()
    cold_load_ms = 0.0
    worker_network_denied: bool | None = None
    worker_respawns = 0
    worker: ModelWorker | None = None
    rdir: Path | None = None
    mpath: Path | None = None
    mkey: str | None = None

    def _start_worker() -> ModelWorker:
        nonlocal cold_load_ms, worker_network_denied
        if rdir is None or mpath is None or mkey is None:
            raise RuntimeError("Local GGUF artifacts were not resolved before worker startup")
        t_load = time.perf_counter()
        w = ModelWorker(LocalGGUFGeneration, rdir, mpath, mkey, cfg, load_timeout=60, network_denied=True)
        if cold_load_ms == 0.0:
            cold_load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)
        worker_network_denied = bool(getattr(w, "network_denied", False))
        if not worker_network_denied:
            w.close()
            raise RuntimeError("Worker network_denied was not enforced")
        return w

    try:
        if profile == "hybrid":
            rdir, mpath, mkey = resolve_local_gguf_artifacts(REPO_ROOT, "qwen3-1.7b-q8_0")
            verify_gguf_artifact(mpath, mkey)
            verify_runtime_tree(rdir)
            if len(existing) < len(questions):
                worker = _start_worker()

        qa = CandidateBQA(
            engine,
            D_SHALLOW_PROFILE,
            cfg,
            "TEST_DOUBLE" if profile == "deterministic" else "LOCAL_PRETRAINED",
            worker,
            selection_strategy="hybrid_disambiguate",
            as_of=as_of,
            max_context_units=10,
        )

        total = len(questions)
        for idx, q in enumerate(questions, 1):
            qid = q["id"]
            if qid in existing:
                continue

            if profile == "hybrid" and (worker is None or worker.dead):
                worker = _start_worker()
                qa.provider = worker
                worker_respawns += 1

            q_text = q["question"]
            trace = _capture_readonly_delivery_trace(engine, q_text, as_of, cfg, max_context_units=10)

            t0 = time.perf_counter()
            resp = qa.answer(q_text, filters={"effective_on": as_of}, trace_context=True)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            diag = resp.get("diagnostics") or {}

            status = str(resp.get("status", "INTERNAL_ERROR"))
            record = {
                "id": qid,
                "question": q_text,
                "profile": profile_id,
                "timestamp_utc": _now_iso(),
                "as_of": as_of,
                "status": status,
                "reason": resp.get("reason"),
                "mode": resp.get("mode"),
                "adapter_note": (
                    "Deterministic BERT+FAISS Candidate B extractive profile (0 LLM calls); "
                    "not a production promotion of TEST_DOUBLE"
                    if profile == "deterministic"
                    else "Hybrid Candidate B with local Qwen3-1.7B-GGUF:Q8_0 persistent seccomp worker"
                ),
                "model_revision": resp.get("model_revision"),
                "answer": resp.get("answer") or "",  # COMPLETE UNTRUNCATED ANSWER
                "answer_char_len": len(resp.get("answer") or ""),
                "citations": resp.get("citations") or [],
                "retrieval_top10": trace["retrieval_top10"],
                "retrieval_pool_keys": trace["retrieval_pool_keys"],
                "packed_context": trace["packed_context"],
                "prompt_visible_ids": diag.get("prompt_visible_ids", {}),
                "raw_model_outputs": diag.get("raw_model_outputs", []),
                "model_calls": int(diag.get("model_calls", 0)),
                "used_llm": int(diag.get("model_calls", 0)) > 0,
                "deterministic_requirements": int(diag.get("deterministic_requirements", 0)),
                "requirements_detected": int(diag.get("requirements", 0)),
                "is_yes_no_detected": bool(diag.get("is_yes_no", False)),
                "answer_types_detected": list(diag.get("answer_types", [])),
                "polarity": diag.get("polarity"),
                "verification_details": diag.get("verification_details", []),
                "output_valid": diag.get("output_valid"),
                "technical_failure": status in TECHNICAL_FAILURE_STATUSES,
                "timings_ms": {
                    "wall_ms": wall_ms,
                    "total_ms": diag.get("total_ms", wall_ms),
                    "question_analysis_ms": diag.get("question_analysis_ms"),
                    "retrieval_ms": diag.get("retrieval_ms"),
                    "bundle_construction_ms": diag.get("bundle_construction_ms"),
                    "context_packing_ms": diag.get("context_packing_ms"),
                    "selection_ms": diag.get("selection_ms"),
                    "polarity_ms": diag.get("polarity_ms"),
                    "verification_ms": diag.get("verification_ms"),
                    "rendering_ms": diag.get("rendering_ms"),
                    "generation_ms": diag.get("generation_ms"),
                    "prompt_eval_ms": diag.get("prompt_eval_ms"),
                },
                "tokens": {
                    "estimated_context_tokens": diag.get("estimated_context_tokens"),
                    "prompt_tokens_total": diag.get("prompt_tokens_total"),
                },
                "resources": {
                    "parent_rss_mib": _parent_rss_mib(),
                    "worker_peak_rss_mib": diag.get("peak_rss_mib"),
                    "swap_used_mib": _swap_used_mib(),
                    "worker_network_denied": worker_network_denied,
                },
            }
            _append_jsonl(jsonl_path, record)
            existing[qid] = record
            print(
                f"[{profile_id}] {idx:03d}/{total:03d} {qid} status={status} "
                f"calls={record['model_calls']} wall={wall_ms:.1f}ms ans_len={record['answer_char_len']}",
                flush=True,
            )
    finally:
        if worker is not None:
            worker.close()

    all_rows = _load_jsonl(jsonl_path)
    total_wall_s = round(time.perf_counter() - run_started, 2)
    metadata = {
        "timestamp_utc": _now_iso(),
        "profile": profile_id,
        "as_of": as_of,
        "dataset_manifest_sha256": manifest_sha,
        "application_config_sha256": app_sha,
        "labels_accessed_during_inference": False,
        "answers_truncated": False,
        "index_metadata": index_meta,
        "cold_load_ms": cold_load_ms,
        "worker_network_denied": worker_network_denied,
        "worker_respawns": worker_respawns,
        "completed_questions": len(all_rows),
        "total_model_calls": sum(int(r["model_calls"]) for r in all_rows),
        "questions_using_llm": sum(1 for r in all_rows if r["used_llm"]),
        "technical_failures": sum(1 for r in all_rows if r["technical_failure"]),
        "run_wall_seconds": total_wall_s,
        "records_path": jsonl_path.relative_to(REPO_ROOT).as_posix(),
        "records_sha256": _sha256_file(jsonl_path) if jsonl_path.exists() else None,
        "post_run_resources": get_system_resources(),
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen PART 10.1c benchmark profiles.")
    parser.add_argument("--profile", required=True, choices=("deterministic", "hybrid"))
    parser.add_argument("--dataset", type=Path, default=DATASET_ROOT)
    parser.add_argument("--as-of", default=AS_OF_DEFAULT)
    parser.add_argument("--timeout-seconds", type=int, default=90)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-questions", type=int, default=None)
    args = parser.parse_args()

    meta = run_profile(
        args.profile,
        dataset_root=args.dataset,
        as_of=args.as_of,
        timeout_seconds=args.timeout_seconds,
        resume=not args.no_resume,
        max_questions=args.max_questions,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
