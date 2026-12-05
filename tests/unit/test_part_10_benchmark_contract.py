"""Benchmark protocol and reporting contracts without a model or index."""

import argparse
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import benchmark_part_10

    return benchmark_part_10


@pytest.fixture
def reporter(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import report_part_10

    return report_part_10


def test_inference_reads_only_questions_and_committed_registry(runner, tmp_path, monkeypatch):
    questions = tmp_path / "development-questions.json"
    questions.write_text(json.dumps([{"id": str(i), "question": "Kayıt ne zaman yapılır?"} for i in range(60)]))
    registry = tmp_path / "registry.json"
    registry.write_text("[]")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {p.name: runner.digest(p) for p in (questions, registry)}
                                   | {"development-labels.json": "never-opened"}}))
    original = runner.load
    opened = []

    def guarded(path):
        opened.append(path.name)
        assert "labels" not in path.name
        return original(path)

    monkeypatch.setattr(runner, "load", guarded)
    inputs, sources, digest, _ = runner.frozen_inputs(tmp_path, "development")
    assert len(inputs) == 60 and not sources
    assert digest == runner.digest(manifest)
    assert opened == ["manifest.json", "registry.json", "development-questions.json"]
    questions.write_text("[]")
    with pytest.raises(ValueError, match="Input bytes changed"):
        runner.frozen_inputs(tmp_path, "development")


def test_frozen_permission_required_and_development_rejects_it(runner):
    with pytest.raises(ValueError, match="explicit freeze"):
        runner.check_frozen(argparse.Namespace(split="locked-test", freeze=None), {})
    with pytest.raises(ValueError, match="Development commands reject"):
        runner.check_frozen(argparse.Namespace(split="development", freeze=Path("test.json")), {})


def test_resume_keeps_completed_outcomes_and_rejects_changed_identity(runner, tmp_path):
    path = tmp_path / "results.jsonl"
    identity = {"split": "test"}
    path.write_bytes(b'{"split":"test"}\n{"id":"first"}\n{"id":')
    assert runner.previous_cases(path, identity, True) == {"first"}
    assert path.read_bytes().endswith(b'{"id":"first"}\n')
    assert json.loads(path.with_suffix(".interrupted-tail.json").read_bytes())["preserved_hex"] == b'{"id":'.hex()
    with pytest.raises(ValueError, match="invariants differ"):
        runner.previous_cases(path, {"split": "changed"}, True)


def test_reranker_replay_binds_model_query_candidate_order_and_bytes(runner):
    from rag_chatbot.synthetic import digest_json

    inputs = (("a", "birinci"), ("b", "ikinci"))
    digest = digest_json(["descriptor", "yetkili kim?", inputs])
    replay = runner.ObservedReranker(records={digest: {"a": 1.0, "b": 2.0}}, model_identity="descriptor")
    assert replay.score("yetkili kim?", inputs) == {"a": 1.0, "b": 2.0}
    assert replay.last["reused_scores"]
    for changed in (inputs[::-1], (("a", "farklı"), inputs[1])):
        with pytest.raises(KeyError):
            replay.score("yetkili kim?", changed)


def test_abstention_failure_and_context_limit_have_distinct_denominators(reporter):
    expected = {"category": "unsupported", "answerable": False, "expected_status": "INSUFFICIENT_EVIDENCE"}
    replies = ("INSUFFICIENT_EVIDENCE", "TIMEOUT", "CONTEXT_BUDGET", "INVALID_MODEL_OUTPUT")
    rows = [reporter.generation_case({"status": status, "reason": None, "diagnostics": {}, "citations": []},
                                    expected, [], None, {}, {}) for status in replies]
    summary = reporter.generation_summary(rows)
    assert summary["abstention_recall"]["count"] == 1
    assert summary["abstention_recall"]["denominator"] == 4
    assert summary["abstention_precision"]["rate"] == 1
    assert summary["technical_failures"] == 1
    assert summary["rejected_output_or_context_limits"] == 2
    assert summary["citation_support"]["rate"] is None


def test_citation_support_uses_prompt_version_span_and_mandatory_terms(reporter):
    from types import SimpleNamespace

    quote = "İtiraz beş iş günü içinde yapılır."
    record = {"document_id": "d", "version_id": "v", "status": "ACTIVE",
              "effective_from": "2025-01-01", "effective_to": None, "title": "İtiraz"}
    location = {"span": [0, len(quote)], "page": None, "worksheet_name": None, "row": None, "column": None}
    citation = {"id": "E1", "source_path": "doc.txt", "document_id": "d", "document_version_id": "v",
                "source_span": [0, len(quote)], "quote": quote, "title": "İtiraz", "article": None,
                "locations": [location]}
    target = {"version_id": "v", "span": [0, len(quote)]}
    label = {"propositions": [{"required_terms": ["beş iş günü"]}], "review_status": "HUMAN_REVIEW_PENDING"}
    projection = {"doc.txt": (quote, [(0, len(quote), SimpleNamespace(page=None, worksheet=None, row=None, column=None))])}
    context = [{"id": "E1", "document_version_id": "v", "source_span": [0, len(quote)]}]
    registry = {"doc.txt": record}
    score = reporter.score_citation(citation, [], context, registry, projection, label, [target])
    assert score["support"] == "SUPPORTED" and score["metadata_valid"]
    swapped = [context[0] | {"document_version_id": "old"}]
    assert reporter.score_citation(citation, [], swapped, registry, projection, label, [target])["support"] == "UNSUPPORTED"
    label["propositions"][0]["required_terms"] = ["beş takvim günü"]
    assert reporter.score_citation(citation, [], context, registry, projection, label, [target])["support"] == "PARTIALLY_SUPPORTED"
