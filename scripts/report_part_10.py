#!/usr/bin/env python3
"""Score completed benchmark records and export traceable research results."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from unicodedata import normalize

from build_part_10_dataset import AS_OF, load, parsed, project, sha256, write_json
from rag_chatbot.evaluation.metrics import (
    SCORES, aggregate_rankings, contains, covered, distribution, paired_bootstrap, ranking, rate, wilson,
)
from rag_chatbot.synthetic import digest_json

TECHNICAL = {"TIMEOUT", "INTERNAL_ERROR", "MODEL_UNAVAILABLE", "DISABLED"}
ABSTENTIONS = {"INSUFFICIENT_EVIDENCE", "AMBIGUOUS_QUESTION", "CONFLICTING_EVIDENCE",
               "UNCERTAIN_EFFECTIVE_STATUS", "INELIGIBLE_SOURCE", "CONTEXT_BUDGET", "INVALID_MODEL_OUTPUT"}


def folded(text):
    return " ".join(re.findall(r"\w+", normalize("NFKC", text).replace("İ", "i").replace("I", "ı").casefold()))


def score_citation(citation, prompt, context, registry, projection, label, gold):
    source = registry.get(citation["source_path"])
    left, right = citation["source_span"]
    identifier = (any(unit["id"] == citation["id"] and unit["document_version_id"] == citation["document_version_id"]
                      and unit["source_span"] == citation["source_span"] for unit in context)
                  if context is not None else citation["id"] in {unit["id"] for unit in prompt})
    version = bool(source and
                   (citation["document_id"], citation["document_version_id"]) == (source["document_id"], source["version_id"]))
    active = bool(version and source["status"] == "ACTIVE" and source["effective_from"]
                  and source["effective_from"] <= AS_OF and (not source["effective_to"] or AS_OF < source["effective_to"]))
    excerpt, positions = projection.get(citation["source_path"], ("", ()))
    matches = [(a, b, block) for a, b, block in positions if a < right and b > left]
    span_valid = 0 <= left < right <= len(excerpt) and citation["quote"] == excerpt[left:right]
    location = bool(matches) and all(
        any(tuple(loc["span"]) == (a, b) and loc["page"] == block.page and loc["worksheet_name"] == block.worksheet
            and loc["row"] == block.row and loc["column"] == block.column for loc in citation["locations"])
        for a, b, block in matches)
    metadata = bool(version and span_valid and location and citation["title"] == source["title"]
                    and (citation["article"] is None or any(citation["article"] == block.article for _, _, block in matches)))
    aligned = [i for i, target in enumerate(gold) if contains(citation, target)]
    intact = [i for i in aligned if all(folded(term) in folded(citation["quote"])
                                      for term in label["propositions"][i]["required_terms"])]
    status = ("UNSUPPORTED" if not (identifier and metadata and active) else
              "SUPPORTED" if intact else
              "CONTRADICTED" if label.get("secondary_categories") == ["conflict"] else
              "PARTIALLY_SUPPORTED" if aligned else "UNRESOLVED_REVIEW_REQUIRED")
    return {"id": citation["id"], "source_path": citation["source_path"], "claim": citation["quote"],
            "span": [left, right], "document_version_id": citation["document_version_id"], "identifier_valid": identifier,
            "metadata_valid": metadata, "version_eligible": active, "span_valid": span_valid,
            "supported_propositions": intact, "support": status, "review_status": label["review_status"]}


def generation_case(raw, label, gold, ranking_score, registry, projection):
    status, diagnostics = raw["status"], raw["diagnostics"]
    observation = raw.get("prompt_observation") or {}
    prompt = observation.get("prompt_units", [])
    context = diagnostics.get("generation_context")
    if context is not None:
        locations = [entry | {"source_span": interval} for entry in context
                     for interval in (entry["source_span"], *entry["scope_spans"])]
        supported_in_prompt = covered(locations, gold)
    else:
        supported_in_prompt = [
            i for i, target in enumerate(gold)
            if any(target["quote"] in entry["text"] or any(target["quote"] in scope for scope in entry["scope"])
                   for entry in prompt)
        ]
    citations = [score_citation(ref, prompt, context, registry, projection, label, gold) for ref in raw["citations"]]
    parts = {i for ref in citations if ref["support"] == "SUPPORTED" for i in ref["supported_propositions"]}
    technical = status in TECHNICAL
    intentional = status in ABSTENTIONS - {"INVALID_MODEL_OUTPUT", "CONTEXT_BUDGET"}
    answered = status == "ANSWERED"
    complete = bool(gold) and answered and len(parts) == len(gold) and all(c["support"] == "SUPPORTED" for c in citations)
    if technical:
        classification = "TECHNICAL_FAILURE"
    elif complete:
        classification = "CORRECT_COMPLETE"
    elif answered and parts:
        classification = "CORRECT_PARTIAL"
    elif answered:
        classification = "UNSUPPORTED_OR_REVIEW_REQUIRED"
    elif label["answerable"]:
        classification = "FALSE_ABSTENTION"
    elif intentional:
        classification = "CORRECT_ABSTENTION"
    else:
        classification = "REJECTED_OUTPUT_OR_CONTEXT_LIMIT"
    if complete or (classification == "CORRECT_ABSTENTION" and status == label["expected_status"]):
        failure_stage = None
    elif technical:
        failure_stage = "runtime"
    elif answered:
        failure_stage = "citation_verification" if any(not (c["identifier_valid"] and c["metadata_valid"] and
                                                              c["version_eligible"]) for c in citations) else "answer_rubric"
    elif gold and not ranking_score["complete_at_10"]:
        failure_stage = "retrieval"
    elif gold and len(supported_in_prompt) < len(gold):
        failure_stage = "evidence_selection_or_context"
    elif not label["answerable"] and intentional:
        failure_stage = "abstention_status"
    else:
        failure_stage = "generation_or_factual_gate"
    return {"status": status, "reason": raw["reason"], "expected_status": label["expected_status"],
            "category": label["category"], "answerable": label["answerable"], "answered": answered,
            "classification": classification, "stage": failure_stage,
            "intentional_abstention": intentional,
            "technical_failure": technical, "status_matches": status == label["expected_status"],
            "inference_requested": bool(diagnostics.get("inference_requested")), "structured_valid": diagnostics.get("output_valid"),
            "candidate_claims": diagnostics.get("candidate_claims"), "reused_generation": observation.get("reused_generation", False),
            "required_in_prompt": len(supported_in_prompt),
            "observation": ("prompt version and span containment" if context is not None else
                            "prompt text match" if prompt else None),
            "required_evidence_units": len(gold), "correct_propositions": len(parts),
            "technical_or_context_rejection": technical or status in {"INVALID_MODEL_OUTPUT", "CONTEXT_BUDGET"},
            "claims": citations, "diagnostics": diagnostics, "worker_rss_mib": raw.get("rss_mib")}


def read_results(path, manifest, labels, registry, projection):
    with path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
        rows = [json.loads(line) for line in stream]
    if header["dataset_sha256"] != manifest or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Invalid result identity: {path}")
    scored = []
    for row in rows:
        label = labels[row["id"]]
        retrieval = row["retrieval"] or {}
        pool = retrieval.get("pool", [])
        gold = [item for item in label["evidence"] if item["grade"] == 2]
        metric = ranking(pool, label["evidence"])
        result = {"id": row["id"], "category": label["category"], "answerable": label["answerable"],
                  "ranking": metric, "retrieval_timings_ms": retrieval.get("timings_ms", {}),
                  "rerank_status": retrieval.get("rerank_status"), "pool_size": retrieval.get("candidate_count", 0),
                  "candidate_ids": retrieval.get("pre_rerank_ids", []), "top_ids": [v["chunk_id"] for v in pool],
                  "required_selected": len(covered(retrieval.get("selected_pool", []), gold)),
                  "required_preverified": len(covered(retrieval.get("delivered_spans", []), gold))}
        if "generation" in row:
            result["generation"] = generation_case(row["generation"], label, gold, metric, registry, projection)
        scored.append(result)
    return header, scored


def binary(count, total):
    return rate(count, total) | {"wilson_ci95": wilson(count, total)}


def generation_summary(rows):
    positives = [r for r in rows if r["answerable"]]
    negatives = [r for r in rows if not r["answerable"]]
    answers = [r for r in rows if r["answered"]]
    inference = [r for r in rows if r["inference_requested"]]
    correct = sum(r["classification"] == "CORRECT_COMPLETE" for r in positives)
    true_abstention = sum(r["intentional_abstention"] for r in negatives)
    false_abstention = sum(r["intentional_abstention"] for r in positives)
    claims = [c for r in answers for c in r["claims"]]
    support = Counter(c["support"] for c in claims)
    abstention_p = true_abstention + false_abstention
    directions = Counter((r["answerable"], r["answered"], r["intentional_abstention"]) for r in rows)
    stages = Counter(r["stage"] for r in rows if r["stage"])
    times = {name: distribution(r["diagnostics"][name] for r in rows if name in r["diagnostics"]
                                and r["diagnostics"][name] is not None and not r["reused_generation"])
             for name in ("total_ms", "retrieval_ms", "tokenization_ms", "first_token_ms", "generation_ms",
                          "citation_ms", "claim_verification_ms", "input_tokens", "output_tokens",
                          "tokens_per_second", "peak_rss_mib")}
    total = len(claims)
    unsupported = support["UNSUPPORTED"] + support["CONTRADICTED"]
    unresolved = support["UNRESOLVED_REVIEW_REQUIRED"] + support["PARTIALLY_SUPPORTED"]
    times["cached_total_ms"] = distribution(r["diagnostics"]["total_ms"] for r in rows if r["reused_generation"])
    return {
        "questions": len(rows), "answerable": len(positives), "negative": len(negatives),
        "strict_complete_answer": binary(correct, len(positives)), "answer_coverage": binary(len(answers), len(rows)),
        "partial_answers": sum(r["classification"] == "CORRECT_PARTIAL" for r in rows),
        "abstention_recall": binary(true_abstention, len(negatives)), "abstention_precision": binary(true_abstention, abstention_p),
        "abstention_f1": rate(2 * true_abstention, len(negatives) + abstention_p),
        "false_abstentions": false_abstention, "unsafe_negative_answers": sum(r["answered"] for r in negatives),
        "negative_expected_status_match": binary(sum(r["status_matches"] for r in negatives), len(negatives)),
        "technical_failures": sum(r["technical_failure"] for r in rows),
        "rejected_output_or_context_limits": sum(r["technical_or_context_rejection"] and not r["technical_failure"] for r in rows),
        "selective_risk": binary(len(answers) - correct, len(answers)),
        "correct_answer_rate_among_answers": binary(correct, len(answers)),
        "citation_id_validity": binary(sum(c["identifier_valid"] for c in claims), total),
        "citation_metadata_accuracy": binary(sum(c["metadata_valid"] for c in claims), total),
        "citation_support": binary(support["SUPPORTED"], total), "citation_completeness": binary(support["SUPPORTED"], total),
        "fabricated_or_ineligible_citation": binary(sum(not (c["identifier_valid"] and c["version_eligible"]) for c in claims), total),
        "published_claim_classes": dict(support), "groundedness": binary(support["SUPPORTED"], total),
        "unsupported_claim_rate": binary(unsupported, total), "unsupported_rate_upper_bound": rate(unsupported + unresolved, total),
        "cannot_resolve_support": unresolved,
        "context_complete_answerable": binary(sum(r["required_in_prompt"] == r["required_evidence_units"] for r in positives),
                                              len(positives)),
        "reused_generation_requests": sum(r["reused_generation"] for r in rows),
        "generation_attempts": len(inference), "structured_valid": binary(sum(r["structured_valid"] is True for r in inference),
                                                                           len(inference)),
        "rss_mib": distribution(r["worker_rss_mib"] for r in rows if r["worker_rss_mib"] is not None),
        "times": times, "failure_stages": dict(stages),
        "abstention_confusion": [dict(answerable=a, answered=b, intentional_abstention=c, count=n)
                                for (a, b, c), n in directions.items()],
    }


def write_csv(path, rows):
    if not rows:
        return
    headers = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, headers)
        writer.writeheader()
        writer.writerows(rows)


def summarize(directory, dataset, output, split):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset / "manifest.json"
    manifest = load(manifest_path)
    registry = {row["source_path"]: row for row in load(dataset / "registry.json") if row["split"] == split}
    label_name = f"{split}-labels.json"
    if sha256((dataset / label_name).read_bytes()) != manifest["files"][label_name]:
        raise ValueError("Changed scoring labels")
    labels = {row["id"]: row for row in load(dataset / label_name)}
    projections = {name: project(parsed(dataset, record)) for name, record in registry.items()}
    runs = {}
    for path in sorted(directory.glob(f"{split}-*.jsonl")):
        header, rows = read_results(path, sha256(manifest_path.read_bytes()), labels, registry, projections)
        runs[(header["phase"], header["profile"])] = header, rows
    retrieval_rows, generation_rows, latency_rows, failures, categories = [], [], [], [], []
    summary = {"split": split, "review": "provisional; independent review pending", "profiles": {}, "paired": {}}
    for (phase, name), (header, rows) in runs.items():
        key = f"{phase}-{name}"
        rank = aggregate_rankings(row["ranking"] for row in rows)
        entry = {"identity": header, "observed": len(rows), "planned": len(labels), "ranking": rank,
                 "retrieval_latency_ms": distribution(r["retrieval_timings_ms"]["total_ms"] for r in rows
                                                      if "total_ms" in r["retrieval_timings_ms"]),
                 "reranker_latency_ms": distribution(r["retrieval_timings_ms"]["rerank_ms"] for r in rows
                                                     if "rerank_ms" in r["retrieval_timings_ms"]),
                 "reranker_statuses": dict(Counter(r["rerank_status"] for r in rows if r["rerank_status"])),
                 "packed_candidate_count": distribution(r["pool_size"] for r in rows)}
        if phase == "generation" and rows:
            entry["generation"] = generation_summary([r["generation"] for r in rows])
            g = entry["generation"]
            names = ("strict_complete_answer", "groundedness", "citation_support", "abstention_recall", "unsupported_claim_rate")
            generation_rows.append({"profile": name, "observed": len(rows), **{k: g[k]["rate"] for k in names},
                                    **{f"{k}_n": g[k]["denominator"] for k in names},
                                    "p50_ms": (g["times"]["total_ms"] or {}).get("p50"),
                                    "p95_ms": (g["times"]["total_ms"] or {}).get("p95")})
        elif phase == "retrieval":
            retrieval_rows.append({"profile": name, "observed": len(rows), "answerable": rank["recall_at_10"]["denominator"],
                                   **{m: rank[m]["rate"] for m in rank}})
        summary["profiles"][key] = entry
        write_json(output / f"{key}-scores.json", rows)
        for category in sorted({r["category"] for r in rows}):
            group = [r for r in rows if r["category"] == category]
            categories.append({"phase": phase, "profile": name, "category": category, "n": len(group),
                               "recall_at_10": aggregate_rankings(r["ranking"] for r in group)["recall_at_10"]["rate"],
                               "complete_answer": sum(r.get("generation", {}).get("classification") == "CORRECT_COMPLETE"
                                                      for r in group) if phase == "generation" else None})
        for row in rows:
            gen = row.get("generation")
            rank_partial = row["ranking"] is not None and not row["ranking"]["complete_at_10"]
            if (gen and gen["stage"]) or (not gen and rank_partial):
                failures.append({"id": row["id"], "phase": phase, "profile": name, "category": row["category"],
                                 "stage": gen["stage"] if gen else "retrieval", "status": gen["status"] if gen else "MISS",
                                 "reason": gen["reason"] if gen else "MISSING_GOLD_SPAN",
                                 "severity": "high" if gen and gen["answered"] and not gen["answerable"] else "review",
                                 "expected_status": labels[row["id"]]["expected_status"],
                                 "expected_response": labels[row["id"]]["expected_response"]})
        resource_base = directory / f"{split}-{phase}-{name}.resources.json"
        for path in sorted([*directory.glob(f"{split}-{phase}-{name}.resume-*.resources.json"),
                            *([resource_base] if resource_base.is_file() else [])]):
            resource = load(path)
            if resource["identity"] != header:
                raise ValueError("Resource measurement identity differs")
            latency_rows.append({"phase": phase, "profile": name, "index_ms": resource["index_construction_ms"],
                                 "index_bytes": resource["index_bytes"], "chunks": len(resource["chunk_summary"]),
                                 "index_reused": resource.get("index_reused", False),
                                 "parse_ms": resource.get("document_parsing_ms"),
                                 "chunk_ms": resource.get("chunk_construction_ms"),
                                 "rss_mib": resource["rss_high_water_mib"], "model_load_ms": resource["model"]["load_ms"],
                                 "query_encode_p50_ms": (distribution(resource["query_encode_ms"]) or {}).get("p50"),
                                 "extra_reranking_p50_ms": (entry["reranker_latency_ms"] or {}).get("p50"),
                                 "requests": resource["fresh_requests"], "resume": resource["resume_session"]})
    for phase, name in runs:
        for baseline in ("A", "D"):
            if name == baseline or (phase, baseline) not in runs:
                continue
            control = {r["id"]: r for r in runs[(phase, baseline)][1]}
            variant = {r["id"]: r for r in runs[(phase, name)][1]}
            ids = [key for key in sorted(control.keys() & variant.keys()) if labels[key]["answerable"]]
            if phase == "retrieval":
                keys = ("recall_at_10", "ndcg_at_10")
                result = {key: paired_bootstrap([control[i]["ranking"][key] for i in ids],
                                                [variant[i]["ranking"][key] for i in ids]) for key in keys}
                if name == "E" and baseline == "D":
                    result["matched_candidate_pools"] = sum(control[i]["candidate_ids"] == variant[i]["candidate_ids"]
                                                            for i in control.keys() & variant.keys())
            else:
                def complete(table):
                    return [table[i]["generation"]["classification"] == "CORRECT_COMPLETE" for i in ids]
                result = {"strict_complete_answer": paired_bootstrap(complete(control), complete(variant))}
            summary["paired"][f"{phase}-{name}-vs-{baseline}"] = result
    write_json(output / "summary.json", summary)
    write_csv(output / "retrieval.csv", retrieval_rows)
    write_csv(output / "generation.csv", generation_rows)
    write_csv(output / "performance.csv", latency_rows)
    write_csv(output / "categories.csv", categories)
    write_csv(output / "failures.csv", failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "locked-test"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.results, args.dataset, args.out, args.split)


if __name__ == "__main__":
    main()
