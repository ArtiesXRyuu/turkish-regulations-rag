"""Validate frozen source and label coordinates through actual document parsers."""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


def test_frozen_benchmark_projects_and_partitions():
    script = ROOT / "scripts/build_part_10_dataset.py"
    spec = importlib.util.spec_from_file_location("part_10_builder", script)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    partitions = builder.validate(ROOT / "data/evaluation/part-10")
    assert {key: [len(questions), len(labels), len(documents)]
            for key, (questions, labels, documents) in partitions.items()} == {
                "development": [60, 60, 17], "locked-test": [60, 60, 17],
            }
    assert {row["document_type"] for _, _, documents in partitions.values()
            for row in documents} == {"txt", "pdf", "docx", "xlsx"}
