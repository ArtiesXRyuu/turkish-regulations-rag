"""Question-level evidence ranking, uncertainty and latency summaries."""

from math import ceil, log2, sqrt
from random import Random
from statistics import fmean, median


def contains(row, target):
    return (row["document_version_id"] == target["version_id"]
            and row["source_span"][0] <= target["span"][0] < target["span"][1] <= row["source_span"][1])


def covered(rows, targets):
    return {i for i, target in enumerate(targets) if any(contains(row, target) for row in rows)}


def dcg(grades):
    return sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))


def ranking(rows, targets):
    gold = {i for i, target in enumerate(targets) if target["grade"] == 2}
    if not gold:
        return None
    seen, judged = set(), set()
    gains, hits, recalls = [], [], []
    matches = []
    for rank, row in enumerate(rows[:10], 1):
        observed = covered((row,), targets)
        new = observed - seen
        hits.append(bool(new & gold))
        seen.update(observed)
        recalls.append(len(seen & gold))
        best = max(observed - judged, key=lambda i: (targets[i]["grade"], -i), default=None)
        gains.append(targets[best]["grade"] if best is not None else 0)
        if best is not None:
            judged.add(best)
        matches.append({"rank": rank, "new_target_indices": sorted(new), "graded_gain": gains[-1]})
    at5 = recalls[min(5, len(recalls)) - 1] if recalls else 0
    at10 = len(seen & gold)
    ideal = sorted((t["grade"] for t in targets), reverse=True)[:10]
    return {"precision_at_5": sum(hits[:5]) / 5, "recall_at_5": at5 / len(gold),
            "recall_at_10": at10 / len(gold), "mrr_at_10": next((1 / i for i, hit in enumerate(hits, 1) if hit), 0),
            "ndcg_at_10": dcg(gains) / dcg(ideal), "hit_at_1": bool(hits and hits[0]),
            "hit_at_5": any(hits[:5]), "hit_at_10": any(hits), "complete_at_10": at10 == len(gold),
            "gold": len(gold), "recovered_at_5": at5, "recovered_at_10": at10, "matches": matches}


SCORES = ("precision_at_5", "recall_at_5", "recall_at_10", "mrr_at_10", "ndcg_at_10",
          "hit_at_1", "hit_at_5", "hit_at_10", "complete_at_10")


def rate(count, denominator):
    return {"count": count, "denominator": denominator, "rate": count / denominator if denominator else None}


def aggregate_rankings(values):
    rows = [row for row in values if row is not None]
    return {name: rate(sum(row[name] for row in rows), len(rows)) for name in SCORES} | {
        "micro_recall_at_5": rate(sum(row["recovered_at_5"] for row in rows), sum(row["gold"] for row in rows)),
        "micro_recall_at_10": rate(sum(row["recovered_at_10"] for row in rows), sum(row["gold"] for row in rows)),
    }


def wilson(count, total):
    if not total:
        return None
    z = 1.959963984540054
    p = count / total
    denominator = 1 + z*z/total
    center = (p + z*z/(2*total)) / denominator
    radius = z * sqrt(p*(1 - p)/total + z*z/(4*total*total)) / denominator
    return [max(0, center - radius), min(1, center + radius)]


def paired_bootstrap(baseline, candidate, *, seed=1052, repetitions=2000):
    changes = [b - a for a, b in zip(baseline, candidate, strict=True)]
    if not changes:
        return None
    rng = Random(seed)
    deltas = sorted(fmean(rng.choices(changes, k=len(changes))) for _ in range(repetitions))
    return {"n": len(changes), "absolute_difference": fmean(changes), "seed": seed, "replicates": repetitions,
            "percentile_ci95": [deltas[int(.025 * repetitions)], deltas[ceil(.975 * repetitions) - 1]]}


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return {"n": len(values), "min": values[0], "p50": median(values), "p95": values[ceil(.95 * len(values)) - 1],
            "p99": values[ceil(.99 * len(values)) - 1], "max": values[-1]}
