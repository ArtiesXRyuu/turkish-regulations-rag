#!/usr/bin/env python3
"""PART 10.1d label-isolated benchmark runner using direct actual-execution telemetry.

STRICT LABEL ISOLATION:
- Reads ONLY <dataset_dir>/{manifest.json,registry.json,questions.json,corpus/...}.
- NEVER opens, reads, or imports labels.json during execution.
- Captures COMPLETE UNTRUNCATED answers, citations, actual retrieval top-10, actual
  candidate pool, actual packed slots, actual per-call LLM telemetry, routing decisions,
  conflict decisions, verification details, timings, tokens, and resource telemetry
  directly from CandidateBQA.answer(..., trace_context=True).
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
from rag_chatbot.retrieval_engine import RetrievalEngine  # noqa: E402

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
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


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


def verify_frozen_identities(identity_file: Path | None) -> str | None:
    if identity_file is None:
        return None
    frozen = json.loads(identity_file.read_text(encoding="utf-8"))
    for group in ("src_files_sha256", "config_files_sha256", "evaluator_files_sha256"):
        for rel, exp_sha in frozen.get(group, {}).items():
            actual = _sha256_file(REPO_ROOT / rel)
            if actual != exp_sha:
                raise RuntimeError(f"Frozen file modified after protocol freeze: {rel}")
    return str(frozen.get("combined_application_sha256"))


def build_index(dataset_root: Path, registry: list[dict[str, Any]], manifest_sha: str) -> tuple[RetrievalEngine, dict[str, Any]]:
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


def _settings(timeout_seconds: int) -> Settings:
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
    *,
    profile: str,
    dataset_root: Path,
    out_dir: Path,
    as_of: str,
    provenance_label: str,
    timeout_seconds: int = 90,
    resume: bool = True,
    start_idx: int = 0,
    end_idx: int | None = None,
    frozen_identity_file: Path | None = None,
) -> dict[str, Any]:
    app_sha = verify_frozen_identities(frozen_identity_file)
    manifest_sha, registry, questions = verify_and_load_unlabeled_inputs(dataset_root)

    out_dir.mkdir(parents=True, exist_ok=True)
    if profile == "deterministic":
        jsonl_path = out_dir / "profile-a-deterministic.jsonl"
        meta_path = out_dir / "profile-a-run-metadata.json"
        profile_id = "A_deterministic_bert_extractive_v2"
    else:
        jsonl_path = out_dir / "profile-b-hybrid-qwen3-1.7b.jsonl"
        meta_path = out_dir / "profile-b-run-metadata.json"
        profile_id = "B_hybrid_candidate_b_v2_qwen3_1_7b_q8_0"

    if not resume:
        if jsonl_path.exists():
            jsonl_path.unlink()
        if meta_path.exists():
            meta_path.unlink()

    prior_meta: dict[str, Any] = {}
    if resume and meta_path.exists():
        try:
            prior_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            prior_meta = {}

    existing = {row["id"]: row for row in _load_jsonl(jsonl_path)}
    existing_count_before = len(existing)
    segment_started_utc = _now_iso()
    segment_started = time.perf_counter()
    engine, index_meta = build_index(dataset_root, registry, manifest_sha)
    cfg = _settings(timeout_seconds)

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
            raise RuntimeError("Local GGUF artifacts not resolved")
        t_load = time.perf_counter()
        w = ModelWorker(LocalGGUFGeneration, rdir, mpath, mkey, cfg, load_timeout=60, network_denied=True)
        if cold_load_ms == 0.0:
            cold_load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)
        worker_network_denied = bool(getattr(w, "network_denied", False))
        if not worker_network_denied:
            w.close()
            raise RuntimeError("Worker network_denied was not enforced")
        return w

    selected_questions = questions[start_idx:end_idx]
    try:
        if profile == "hybrid":
            rdir, mpath, mkey = resolve_local_gguf_artifacts(REPO_ROOT, "qwen3-1.7b-q8_0")
            verify_gguf_artifact(mpath, mkey)
            verify_runtime_tree(rdir)
            if any(q["id"] not in existing for q in selected_questions):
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

        for idx, q in enumerate(selected_questions, start_idx + 1):
            qid = q["id"]
            if qid in existing:
                continue

            if profile == "hybrid" and (worker is None or worker.dead):
                worker = _start_worker()
                qa.provider = worker
                worker_respawns += 1

            q_text = q["question"]
            t0 = time.perf_counter()
            resp = qa.answer(q_text, filters={"effective_on": as_of}, trace_context=True)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            diag = resp.get("diagnostics") or {}

            status = str(resp.get("status", "INTERNAL_ERROR"))
            record = {
                "id": qid,
                "question": q_text,
                "profile": profile_id,
                "provenance": provenance_label,
                "timestamp_utc": _now_iso(),
                "as_of": as_of,
                "status": status,
                "reason": resp.get("reason"),
                "mode": resp.get("mode"),
                "model_revision": resp.get("model_revision"),
                "answer": resp.get("answer") or "",
                "citations": resp.get("citations") or [],
                "detected_requirements": diag.get("detected_requirements") or [],
                "actual_retrieval_top10": diag.get("actual_retrieval_top10") or [],
                "actual_candidate_pool_keys": diag.get("actual_candidate_pool_keys") or [],
                "actual_packed_slots": diag.get("actual_packed_slots") or [],
                "actual_per_call_telemetry": diag.get("actual_per_call_telemetry") or [],
                "deterministic_selected_slot_ids": diag.get("deterministic_selected_slot_ids") or {},
                "conflict_decision": diag.get("conflict_decision") or {},
                "routing_decision": diag.get("routing_decision") or {},
                "diagnostics": {
                    "architecture": diag.get("architecture"),
                    "selection_strategy": diag.get("selection_strategy"),
                    "requirements": diag.get("requirements"),
                    "is_yes_no": diag.get("is_yes_no"),
                    "answer_types": diag.get("answer_types"),
                    "output_valid": diag.get("output_valid"),
                    "model_calls": diag.get("model_calls", 0),
                    "deterministic_requirements": diag.get("deterministic_requirements", 0),
                    "polarity": diag.get("polarity"),
                    "context_units": diag.get("context_units", 0),
                    "estimated_context_tokens": diag.get("estimated_context_tokens", 0),
                    "prompt_tokens_total": diag.get("prompt_tokens_total", 0),
                    "prompt_visible_ids": diag.get("prompt_visible_ids") or {},
                    "raw_model_outputs": diag.get("raw_model_outputs") or [],
                    "verification_details": diag.get("verification_details") or [],
                    "timings_ms": {
                        "total_wall_ms": wall_ms,
                        "pipeline_total_ms": diag.get("total_ms"),
                        "question_analysis_ms": diag.get("question_analysis_ms"),
                        "retrieval_ms": diag.get("retrieval_ms"),
                        "bundle_construction_ms": diag.get("bundle_construction_ms"),
                        "context_packing_ms": diag.get("context_packing_ms"),
                        "selection_ms": diag.get("selection_ms"),
                        "generation_ms": diag.get("generation_ms", 0.0),
                        "prompt_eval_ms": diag.get("prompt_eval_ms", 0.0),
                        "polarity_ms": diag.get("polarity_ms"),
                        "verification_ms": diag.get("verification_ms"),
                        "rendering_ms": diag.get("rendering_ms"),
                    },
                    "resources": {
                        "parent_rss_mib": _parent_rss_mib(),
                        "worker_peak_rss_mib": diag.get("peak_rss_mib"),
                        "swap_used_mib": _swap_used_mib(),
                    },
                },
                "technical_failure": status in TECHNICAL_FAILURE_STATUSES,
            }
            _append_jsonl(jsonl_path, record)
            existing[qid] = record
            print(
                f"[{profile_id}] {idx:03d}/{len(questions)} {qid} -> {status} "
                f"(calls={diag.get('model_calls', 0)}, wall={wall_ms:.1f}ms)",
                flush=True,
            )
    finally:
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass

    all_rows = _load_jsonl(jsonl_path)
    segment_completed_utc = _now_iso()
    segment_wall_seconds = round(time.perf_counter() - segment_started, 2)
    questions_added = max(0, len(all_rows) - existing_count_before)
    cumulative_question_ms = sum(
        float(((r.get("diagnostics") or {}).get("timings_ms") or {}).get("total_wall_ms") or 0.0)
        for r in all_rows
    )
    cumulative_question_seconds = round(cumulative_question_ms / 1000.0, 2)

    prior_segments = list(prior_meta.get("execution_segments") or []) if resume else []
    current_segment = {
        "started_at_utc": segment_started_utc,
        "completed_at_utc": segment_completed_utc,
        "questions_before": existing_count_before,
        "questions_added": questions_added,
        "segment_wall_seconds": segment_wall_seconds,
        "index_build_ms": index_meta.get("index_build_ms", 0.0),
        "cold_load_ms": cold_load_ms,
        "worker_respawns": worker_respawns,
    }
    execution_segments = [*prior_segments, current_segment]
    all_questions_covered_by_segments = (
        sum(int(seg.get("questions_added", 0)) for seg in execution_segments) == len(all_rows)
        and all("segment_wall_seconds" in seg for seg in execution_segments)
    )
    total_elapsed_experiment_seconds = (
        round(sum(float(seg["segment_wall_seconds"]) for seg in execution_segments), 2)
        if all_questions_covered_by_segments
        else None
    )

    meta = {
        "profile_id": profile_id,
        "provenance": provenance_label,
        "dataset_root": str(dataset_root.relative_to(REPO_ROOT)),
        "dataset_manifest_sha256": manifest_sha,
        "frozen_application_sha256": app_sha,
        "as_of": as_of,
        "completed_at_utc": segment_completed_utc,
        "total_questions_recorded": len(all_rows),
        "total_dataset_questions": len(questions),
        "index_metadata": index_meta,
        "cold_load_ms": cold_load_ms,
        "worker_network_denied": worker_network_denied,
        "worker_respawns": worker_respawns,
        "last_segment_wall_seconds": segment_wall_seconds,
        "cumulative_question_processing_seconds": cumulative_question_seconds,
        "total_elapsed_experiment_seconds": total_elapsed_experiment_seconds,
        "run_wall_seconds": (
            total_elapsed_experiment_seconds if total_elapsed_experiment_seconds is not None else segment_wall_seconds
        ),
        "execution_segments": execution_segments,
        "timing_semantics_note": (
            "cumulative_question_processing_seconds sums per-question wall_ms across all JSONL rows; "
            "last_segment_wall_seconds measures only this invocation including initialization; "
            "total_elapsed_experiment_seconds sums recorded execution_segments only when complete (never reconstructed)."
        ),
        "environment": get_system_resources(),
        "records_file": str(jsonl_path.relative_to(REPO_ROOT)),
        "records_sha256": _sha256_file(jsonl_path) if jsonl_path.exists() else None,
        "strict_label_isolation": True,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Run PART 10.1d benchmark profile with strict label isolation.")
    ap.add_argument("--profile", choices=("deterministic", "hybrid"), required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--as-of", default="2026-12-06")
    ap.add_argument("--provenance", required=True)
    ap.add_argument("--timeout-seconds", type=int, default=90)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--frozen-identities", default=None)
    args = ap.parse_args()

    meta = run_profile(
        profile=args.profile,
        dataset_root=(REPO_ROOT / args.dataset_dir).resolve(),
        out_dir=(REPO_ROOT / args.out_dir).resolve(),
        as_of=args.as_of,
        provenance_label=args.provenance,
        timeout_seconds=args.timeout_seconds,
        resume=not args.no_resume,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
        frozen_identity_file=(REPO_ROOT / args.frozen_identities).resolve() if args.frozen_identities else None,
    )
    print(json.dumps({"profile": meta["profile_id"], "recorded": meta["total_questions_recorded"], "wall_s": meta["run_wall_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
