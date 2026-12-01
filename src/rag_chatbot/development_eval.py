"""Rank-based metrics over fixed source and span labels."""

import math
from statistics import fmean, median
from time import perf_counter

from .advanced_chunks import project


def prepare_labels(dataset, sources):
    by_path = {row["source_path"]: project(blocks) for row, blocks in sources}
    identifiers = set()
    labels = []
    if dataset["version"] != "turkish-development-v1":
        raise ValueError("Unsupported development questions")
    for question in dataset["questions"]:
        key = question["id"]
        if key in identifiers or not question["question"].strip():
            raise ValueError("Duplicate or invalid development question")
        identifiers.add(key)
        expected = []
        for target in question["relevant"]:
            text, locations = by_path[target["path"]]
            span = target["span"]
            if not span:
                raise ValueError("Empty ground truth span")
            matches = []
            start = text.find(span)
            while start != -1:
                end = start + len(span)
                articles = {block.article for a, b, block in locations if a < end and b > start}
                if target["article"] in articles or target["article"] is None:
                    matches.append((start, end))
                start = text.find(span, start + 1)
            if len(matches) != 1:
                raise ValueError(f"Ground truth span must resolve uniquely: {key}")
            expected.append((target["path"], *matches[0]))
        if len(expected) != len(set(expected)):
            raise ValueError("Duplicate relevance target")
        labels.append((question, tuple(expected)))
    return labels


def scores(rows, targets, k):
    seen = set()
    reciprocal = gain = 0.0
    for rank, row in enumerate(rows[:k], 1):
        start, end = row["source_span"]
        matched = {target for target in targets if target[0] == row["source_path"]
                   and start <= target[1] and end >= target[2]} - seen
        if matched:
            if not reciprocal:
                reciprocal = 1 / rank
            # One binary gain per retrieved chunk that introduces a new target.
            gain += 1 / math.log2(rank + 1)
            seen.update(matched)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(targets)) + 1))
    return {"recall": len(seen) / len(targets), "mrr": reciprocal, "ndcg": gain / ideal}


def evaluate(index, labels, cutoffs):
    answerable, excluded, elapsed = [], [], []
    for item, targets in labels:
        if not targets:
            excluded.append({"id": item["id"], "category": item["category"]})
            continue
        start = perf_counter()
        hits = index.search(item["question"], limit=max(cutoffs))
        elapsed.append(1000 * (perf_counter() - start))
        ranked = [index.by_id[hit.chunk_id] for hit in hits]
        answerable.append({"id": item["id"], "category": item["category"], "targets": targets,
                           "hits": [hit.chunk_id for hit in hits],
                           "scores": {str(k): scores(ranked, targets, k) for k in cutoffs}})
    means = {str(k): {metric: fmean(row["scores"][str(k)][metric] for row in answerable)
                     for metric in ("recall", "mrr", "ndcg")} for k in cutoffs}
    return {"answerable_count": len(answerable), "excluded_count": len(excluded), "excluded": excluded,
            "mean": means, "median_query_ms": median(elapsed), "questions": answerable}
