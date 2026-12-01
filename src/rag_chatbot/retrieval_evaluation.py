"""Run comparable synthetic retrieval ablations on frozen Part 05 targets."""

import math
from dataclasses import asdict, replace
from statistics import fmean, median

from .development_eval import scores
from .reranking import LexicalReranker


def summary(values):
    ordered = sorted(values)
    return {"n": len(ordered), "median": median(ordered), "p95": ordered[math.ceil(.95 * len(ordered)) - 1],
            "min": ordered[0], "max": ordered[-1]}


def _profile(engine, labels, profile, filters, reranker=None):
    runs = {"ranked": [], "abstention": []}
    before, after, final = [], [], []
    timings, counts = {}, {}
    first_ms = None
    cutoffs = (1, 3, 4, 5, 8)
    for item, targets in labels:
        record = engine.retrieve(item["question"], profile, filters=filters, reranker=reranker)
        if first_ms is None:
            first_ms = record["latency_ms"]["total_ms"]
        else:
            for key, value in record["latency_ms"].items():
                timings.setdefault(key, []).append(value)
        for key, value in record["counts"].items():
            counts.setdefault(key, []).append(value)
        entry = {"id": item["id"], "status": record["status"], "abstention_reason": record["abstention_reason"],
                 "counts": record["counts"], "reranker_status": record["reranker_status"],
                 "candidate_ids": [row["chunk_id"] for row in record["pool"]],
                 "evidence_ids": [row["chunk_id"] for row in record["evidence"]]}
        if targets:
            lookup = engine.index.by_id
            ranked = [lookup[row["chunk_id"]] for row in record["pool"]]
            presented = [lookup[row["chunk_id"]] for row in record["evidence"]]
            capped = [lookup[key] for key in record["selected_ids"]]
            entry["metrics"] = {str(k): scores(capped, targets, k) for k in cutoffs}
            entry["hit4"] = entry["metrics"]["4"]["recall"] > 0
            entry["multi_source_complete"] = (scores(capped, targets, profile.final_k)["recall"] == 1
                                              if len({target[0] for target in targets}) > 1 else None)
            before.append(scores([lookup[key] for key in record["pre_rerank_ids"]], targets, 10)["recall"])
            after.append(scores(ranked, targets, 10)["recall"])
            final.append(scores(presented, targets, profile.final_k)["recall"])
            runs["ranked"].append(entry)
        else:
            runs["abstention"].append(entry)

    means = {str(k): {name: fmean(row["metrics"][str(k)][name] for row in runs["ranked"])
                     for name in ("recall", "mrr", "ndcg")} for k in cutoffs}
    multiple = [r["multi_source_complete"] for r in runs["ranked"] if r["multi_source_complete"] is not None]
    reranking = profile.rerank_mode != "DISABLED"
    applied = sum(row["reranker_status"] == "APPLIED" for row in runs["ranked"] + runs["abstention"])
    return {"settings": asdict(profile), "status": "PASS" if not reranking or applied == len(labels) else "FAIL",
            "ranking_metrics": means, "hit_rate4": fmean(row["hit4"] for row in runs["ranked"]),
            "multi_source_complete": {"count": len(multiple), "complete": sum(multiple)},
            "before_rerank_candidate_recall_at10": fmean(before), "after_rerank_candidate_recall_at10": fmean(after),
            "final_evidence_recall": fmean(final),
            "counts": {key: {"min": min(values), "max": max(values), "mean": fmean(values)} for key, values in counts.items()},
            "abstention": {"expected": len(runs["abstention"]),
                           "actual": sum(r["status"] == "INSUFFICIENT_EVIDENCE" for r in runs["abstention"]),
                           "false_abstention": sum(r["status"] == "INSUFFICIENT_EVIDENCE" for r in runs["ranked"]),
                           "answerable": len(runs["ranked"])},
            "first_profile_query_ms": first_ms, "remaining_queries_ms": {key: summary(values) for key, values in timings.items()},
            "reranker_applied": applied, "queries": runs}


def experiments(engine, labels, base, filters, policy, real=None):
    # Change individual factors relative to the baseline. A wider candidate
    # profile is the matched control for the optional reranker.
    baseline = replace(base, mode="hybrid", rerank_mode="DISABLED", expansion=False)
    wide = replace(baseline, dense_k=20, sparse_k=20)
    profiles = {
        "dense": replace(baseline, mode="dense"), "bm25": replace(baseline, mode="bm25"),
        "hybrid": baseline, "original_query": replace(baseline, query_profile="original"),
        "expanded": replace(baseline, expansion=True),
        "equal_weights": replace(baseline, weights=(.5, .5)),
        "sparse_weighted": replace(baseline, weights=(.3, .7)),
        "rrf_c20": replace(baseline, rrf_constant=20), "rrf_c100": replace(baseline, rrf_constant=100),
        "pool8": replace(baseline, dense_k=8, sparse_k=8), "pool20": wide,
        "pool50": replace(baseline, dense_k=50, sparse_k=50),
        "final4": replace(baseline, final_k=4), "final6": replace(baseline, final_k=6),
    }
    result = {key: _profile(engine, labels, profile, filters) for key, profile in profiles.items()}
    result["reranker_test_double"] = _profile(engine, labels, replace(wide, rerank_mode="TEST_DOUBLE"),
                                               filters, LexicalReranker())
    def delta(entry):
        control = result["pool20"]
        return {
            "control": "pool20",
            "rank_at4_delta": {name: entry["ranking_metrics"]["4"][name] - control["ranking_metrics"]["4"][name]
                               for name in ("recall", "mrr", "ndcg")},
            "added_median_ms": entry["remaining_queries_ms"]["total_ms"]["median"]
            - control["remaining_queries_ms"]["total_ms"]["median"],
        }
    result["reranker_test_double"]["gain_cost_observation"] = delta(result["reranker_test_double"])
    result["reranker_pretrained"] = {"status": "BLOCKED", "reason": "No verified local CPU reranker supplied"}
    if real is not None:
        model = _profile(engine, labels, replace(wide, rerank_mode="PRETRAINED_MODEL"), filters, real)
        result["reranker_pretrained"] = model | {"gain_cost_observation": delta(model),
                                                 "model_loading_ms": real.loading_ms, "weights_and_config_bytes": real.weight_bytes,
                                                 "runtime": real.runtime, "peak_incremental_ram_mib": None}
    return {"profiles": result, "gain_cost_policy": policy, "reranker_default": "DISABLED",
            "gain_cost_decision": "NOT RUN" if real is None else "INCOMPLETE_NO_PEAK_RAM_MEASUREMENT"}
