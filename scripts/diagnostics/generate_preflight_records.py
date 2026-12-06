#!/usr/bin/env python3
"""Generate PART 10.1a pre-experiment environment, inventory, preflight, runtime, and protocol records."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnostics.common import (
    MIN_DISK_HEADROOM_BYTES,
    MIN_RAM_HEADROOM_BYTES,
    SEED,
    TRANSFER_LIMIT_BYTES,
    check_resource_preflight,
    get_system_resources,
    sha256,
)
from scripts.diagnostics.gguf_runtime import LLAMA_CPP_RELEASE, OFFICIAL_GGUF_CATALOG

OUT_DIR = REPO_ROOT / "evidence/model-selection-part-10-1a"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = get_system_resources()
    manifest_sha = sha256((REPO_ROOT / "data/evaluation/part-10/manifest.json").read_bytes())

    # 1. environment.json
    env_doc = {
        "phase": "PART-10.1a",
        "measured_on_host": True,
        "hardware": res,
        "notes": [
            "CPU supports AVX, AVX2, and FMA only; AVX512_BF16 and AMX_BF16 are absent.",
            "Swap is excluded from safe inference RAM calculations.",
            "No GPU is attached; all experiments execute on CPU-only.",
        ],
    }
    (OUT_DIR / "environment.json").write_text(json.dumps(env_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. candidate-model-inventory.json
    inventory = {
        "phase": "PART-10.1a",
        "baseline_approved_models": {
            "embedding": {
                "model_id": "dbmdz/bert-base-turkish-cased",
                "revision": "b6e1de16c983e0f2c70664591ea3f22810072608",
                "format": "safetensors",
                "license": "mit",
                "status": "ALREADY_LOCAL_VERIFIED",
            },
            "generation_baseline": {
                "model_id": "Qwen/Qwen3-0.6B",
                "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
                "format": "safetensors",
                "license": "apache-2.0",
                "status": "ALREADY_LOCAL_VERIFIED",
            },
        },
        "candidate_models_evaluated_for_feasibility": [
            {
                "key": "qwen3-1.7b-safetensors",
                "model_id": "Qwen/Qwen3-1.7B",
                "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                "format": "safetensors",
                "dtype_in_cpu_transformers": "fp32 (no avx512_bf16)",
                "license": "apache-2.0",
                "disk_bytes_bf16": 4059000000,
                "estimated_peak_ram_bytes_fp32": int(7.4 * 1024**3),
                "feasible_in_current_vm": False,
                "reason": "FP32 CPU weights (~6.8 GiB) + KV cache exceed safe RAM headroom on 7.8 GiB host without AVX512_BF16.",
            },
            {
                "key": "qwen3-1.7b-q8_0",
                "model_id": OFFICIAL_GGUF_CATALOG["qwen3-1.7b-q8_0"]["model_id"],
                "revision": OFFICIAL_GGUF_CATALOG["qwen3-1.7b-q8_0"]["revision"],
                "filename": OFFICIAL_GGUF_CATALOG["qwen3-1.7b-q8_0"]["filename"],
                "format": "gguf",
                "quantization": "Q8_0",
                "license": "apache-2.0",
                "size_bytes": OFFICIAL_GGUF_CATALOG["qwen3-1.7b-q8_0"]["size_bytes"],
                "authoritative_sha256": OFFICIAL_GGUF_CATALOG["qwen3-1.7b-q8_0"]["sha256"],
                "estimated_peak_ram_bytes": OFFICIAL_GGUF_CATALOG["qwen3-1.7b-q8_0"]["estimated_peak_ram_bytes"],
                "feasible_in_current_vm": True,
                "role": "M3_PRIMARY_CANDIDATE",
            },
            {
                "key": "qwen3-4b-q4_k_m",
                "model_id": OFFICIAL_GGUF_CATALOG["qwen3-4b-q4_k_m"]["model_id"],
                "revision": OFFICIAL_GGUF_CATALOG["qwen3-4b-q4_k_m"]["revision"],
                "filename": OFFICIAL_GGUF_CATALOG["qwen3-4b-q4_k_m"]["filename"],
                "format": "gguf",
                "quantization": "Q4_K_M",
                "license": "apache-2.0",
                "size_bytes": OFFICIAL_GGUF_CATALOG["qwen3-4b-q4_k_m"]["size_bytes"],
                "authoritative_sha256": OFFICIAL_GGUF_CATALOG["qwen3-4b-q4_k_m"]["sha256"],
                "estimated_peak_ram_bytes": OFFICIAL_GGUF_CATALOG["qwen3-4b-q4_k_m"]["estimated_peak_ram_bytes"],
                "feasible_in_current_vm": True,
                "role": "M4_CONDITIONAL_ESCALATION",
            },
        ],
    }
    (OUT_DIR / "candidate-model-inventory.json").write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 3. model-resource-preflight.json
    preflight_1_7b_st = check_resource_preflight(
        artifact_bytes=4059000000,
        estimated_peak_ram_bytes=int(7.4 * 1024**3),
        cumulative_transfer_bytes=0,
        resources=res,
    )
    preflight_1_7b_gguf = check_resource_preflight(
        artifact_bytes=OFFICIAL_GGUF_CATALOG["qwen3-1.7b-q8_0"]["size_bytes"] + LLAMA_CPP_RELEASE["size_bytes"],
        estimated_peak_ram_bytes=OFFICIAL_GGUF_CATALOG["qwen3-1.7b-q8_0"]["estimated_peak_ram_bytes"],
        cumulative_transfer_bytes=0,
        resources=res,
    )
    preflight_4b_gguf = check_resource_preflight(
        artifact_bytes=OFFICIAL_GGUF_CATALOG["qwen3-4b-q4_k_m"]["size_bytes"],
        estimated_peak_ram_bytes=OFFICIAL_GGUF_CATALOG["qwen3-4b-q4_k_m"]["estimated_peak_ram_bytes"],
        cumulative_transfer_bytes=OFFICIAL_GGUF_CATALOG["qwen3-1.7b-q8_0"]["size_bytes"] + LLAMA_CPP_RELEASE["size_bytes"],
        resources=res,
    )
    preflight_doc = {
        "phase": "PART-10.1a",
        "limits": {
            "cumulative_transfer_limit_bytes": TRANSFER_LIMIT_BYTES,
            "min_ram_headroom_bytes": MIN_RAM_HEADROOM_BYTES,
            "min_disk_headroom_bytes": MIN_DISK_HEADROOM_BYTES,
        },
        "candidates": {
            "qwen3-1.7b-safetensors-fp32": preflight_1_7b_st,
            "qwen3-1.7b-gguf-q8_0": preflight_1_7b_gguf,
            "qwen3-4b-gguf-q4_k_m_after_1_7b": preflight_4b_gguf,
        },
    }
    (OUT_DIR / "model-resource-preflight.json").write_text(
        json.dumps(preflight_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 4. runtime-selection.json
    runtime_doc = {
        "phase": "PART-10.1a",
        "production_runtime_unchanged": {
            "backend": "transformers + torch (CPU)",
            "format": "safetensors_only",
            "trust_remote_code": False,
            "local_files_only": True,
            "network_isolation": "libseccomp deny_worker_network in ModelWorker",
            "modified_in_part_10_1a": False,
        },
        "experimental_diagnostic_runtime": {
            "backend": "ggml-org/llama.cpp prebuilt Linux x64 CPU binary",
            "release_tag": LLAMA_CPP_RELEASE["tag"],
            "asset": LLAMA_CPP_RELEASE["asset"],
            "asset_sha256": LLAMA_CPP_RELEASE["sha256"],
            "format": "official Qwen GGUF (SHA-256 verified against Hugging Face LFS digest)",
            "network_isolation": "kernel-enforced libseccomp deny_worker_network via subprocess preexec_fn",
            "storage_location": ".rag-models/ (gitignored, outside repository)",
            "rationale": (
                "Host CPU has AVX2/FMA without AVX512_BF16 and 7.8 GiB RAM. "
                "Full-precision transformers FP32 for Qwen3-1.7B (~6.8 GiB weights) fails RAM headroom. "
                "Pinned official llama.cpp + official Qwen GGUF preserves offline execution, SHA-256 verification, "
                "and seccomp network denial while keeping peak RAM <= 3.3 GiB."
            ),
        },
    }
    (OUT_DIR / "runtime-selection.json").write_text(
        json.dumps(runtime_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 5. diagnostic-protocol.json
    protocol = {
        "phase": "PART-10.1a",
        "split": "development",
        "dataset_manifest_sha256": manifest_sha,
        "question_counts": {"total": 60, "answerable": 40, "negative": 20},
        "randomization_seed": SEED,
        "experiments": {
            "M0": "Reference reproduction & audit on Qwen/Qwen3-0.6B (8 answerable + 4 negative)",
            "M1": "Controlled position & identifier bias on Qwen/Qwen3-0.6B (12 answerable x 4 arrangements A/B/C/D)",
            "M2": "Bounded task reformulation on Qwen/Qwen3-0.6B (M2-A per-req, M2-B top-3, M2-C pointwise, M2-D explicit polarity)",
            "M3": "Qwen/Qwen3-1.7B-GGUF:Q8_0 on frozen O3, O4 (balanced polarity v2), O6 + existing verifier audit",
            "M4": "Conditional Qwen/Qwen3-4B-GGUF:Q4_K_M if M3 misses Section 24 quality objectives and preflight passes",
        },
        "quality_objectives_section_24": {
            "o3_answerable_min": 32,
            "o4_answerable_min": 32,
            "multi_evidence_min": 7,
            "polarity_accuracy_min": 0.80,
            "o6_abstention_min": 16,
            "valid_json_rate_min": 0.95,
        },
        "budgets": {
            "context_tokens": 2048,
            "max_output_tokens": 256,
            "cpu_threads": 2,
            "diagnostic_timeout_seconds": 60,
            "production_p95_reference_ms": 8000,
        },
    }
    (OUT_DIR / "diagnostic-protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Generated 5 preflight/protocol records under evidence/model-selection-part-10-1a/")


if __name__ == "__main__":
    main()
