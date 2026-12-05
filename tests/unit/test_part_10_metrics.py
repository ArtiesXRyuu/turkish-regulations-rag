"""Hand-calculated ranking, uncertainty and evidence coordinates."""

from math import log2

import pytest

from rag_chatbot.evaluation.metrics import aggregate_rankings, dcg, distribution, paired_bootstrap, ranking, wilson

pytestmark = pytest.mark.unit


def hit(version, start, end):
    return {"document_version_id": version, "source_span": [start, end]}


def target(version, start, end, grade=2):
    return {"version_id": version, "span": [start, end], "grade": grade}


def test_perfect_ranking_and_short_list_precision():
    out = ranking([hit("a", 0, 10), hit("b", 0, 12)], [target("a", 2, 6), target("b", 1, 6)])
    assert out["precision_at_5"] == 2 / 5
    assert out["recall_at_5"] == out["recall_at_10"] == out["ndcg_at_10"] == out["mrr_at_10"] == 1


def test_reversed_graded_ranking_and_reference_formula():
    out = ranking([hit("a", 0, 10), hit("b", 0, 10)], [target("a", 1, 4, 1), target("b", 2, 5)])
    assert out["mrr_at_10"] == 1 / 2
    assert out["ndcg_at_10"] == pytest.approx((1 + 3 / log2(3)) / (3 + 1 / log2(3)))
    assert dcg([2, 1]) == pytest.approx(3 + 1 / log2(3))


def test_duplicate_rank_has_no_second_gain():
    out = ranking([hit("a", 0, 8), hit("a", 1, 8), hit("b", 0, 9)],
                  [target("a", 1, 6), target("b", 1, 8)])
    assert [item["graded_gain"] for item in out["matches"]] == [2, 0, 2]
    assert out["precision_at_5"] == 2 / 5
    assert out["ndcg_at_10"] == pytest.approx((3 + 3 / 2) / (3 + 3 / log2(3)))


def test_partial_overlap_wrong_version_and_mrr_truncation():
    truth = [target("a", 2, 6), target("b", 0, 5)]
    ranked = [hit("a", 3, 7), hit("old-a", 0, 7)] + [hit("other", 0, 6)] * 8 + [hit("b", 0, 5)]
    out = ranking(ranked, truth)
    assert out["recall_at_10"] == out["mrr_at_10"] == out["ndcg_at_10"] == 0
    assert not out["complete_at_10"]


def test_empty_no_gold_and_many_evidence_units_per_hit():
    assert ranking([], []) is None
    assert ranking([], [target("a", 0, 1)])["recall_at_10"] == 0
    out = ranking([hit("a", 0, 10)], [target("a", 0, 2), target("a", 7, 9)])
    assert out["complete_at_10"]
    assert out["precision_at_5"] == 1 / 5


def test_macro_and_micro_use_distinct_denominators():
    a = ranking([hit("a", 0, 4)], [target("a", 1, 3)])
    b = ranking([hit("a", 0, 4)], [target("a", 1, 3), target("b", 1, 3), target("c", 1, 3)])
    summary = aggregate_rankings([a, b, None])
    assert summary["recall_at_10"]["rate"] == pytest.approx(2 / 3)
    assert summary["recall_at_10"]["denominator"] == 2
    assert summary["micro_recall_at_10"] == {"rate": .5, "denominator": 4, "count": 2}
    assert aggregate_rankings([None])["recall_at_10"]["rate"] is None


def test_uncertainty_and_nearest_rank_latency():
    assert wilson(0, 0) is None
    assert wilson(18, 20) == pytest.approx([0.69897, 0.97213], abs=1e-5)
    assert paired_bootstrap([0, 0], [1, 1])["percentile_ci95"] == [1, 1]
    assert distribution(range(1, 21)) == {"n": 20, "min": 1, "p50": 10.5, "p95": 19, "p99": 20, "max": 20}
