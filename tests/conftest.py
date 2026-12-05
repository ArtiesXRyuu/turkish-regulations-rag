"""Classify historical contracts and make model downloads opt-in by execution."""

import pytest


def pytest_addoption(parser):
    parser.addoption("--actual-model", action="store_true", help="execute requested local pretrained tests")
    parser.addoption("--require-optional", action="store_true", help="report unavailable selected contracts as failures")


def pytest_collection_modifyitems(config, items):
    for item in items:
        relative = item.path.relative_to(config.rootpath / "tests")
        kind = relative.parts[0]
        if kind == "model_runtime":
            item.add_marker(pytest.mark.actual_model)
            item.add_marker(pytest.mark.slow)
            if not config.getoption("--actual-model"):
                item.add_marker(pytest.mark.skip(reason="Explicit --actual-model is required"))
        else:
            item.add_marker(pytest.mark.model_free)
            item.add_marker(getattr(pytest.mark, "e2e" if kind == "ui" else kind))
        if kind == "ui":
            item.add_marker(pytest.mark.network)
        if "test_descriptor_revision_and_inventory_rejected_before_loading" in item.nodeid:
            item.add_marker(pytest.mark.linux)
        if relative.name in {"test_native_remediation.py"} or "::NativeFaissIntegration::" in item.nodeid:
            item.add_marker(pytest.mark.native_faiss)
        if relative.name in {"test_ingestion.py", "test_indexing_flow.py", "test_grounded_generation.py",
                             "test_retrieval_stage_flow.py", "test_native_remediation.py"} and kind == "integration":
            item.add_marker(pytest.mark.documents)


def pytest_sessionfinish(session, exitstatus):
    if not session.config.getoption("--require-optional"):
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter and reporter.stats.get("skipped"):
        reporter.write_sep("=", "Required profile skipped selected contracts")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
