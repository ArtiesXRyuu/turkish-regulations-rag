"""Deterministic model-free unit tests for PART 10.1a diagnostic tooling."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnostics.common import (
    TRANSFER_LIMIT_BYTES,
    apply_permutation,
    check_resource_preflight,
    file_sha256,
    mcnemar_exact,
    normalize_polarity,
    paired_bootstrap_ci,
    parse_bundle_v2_json,
    parse_m2a_json,
    parse_m2c_json,
    parse_m2d_json,
    parse_prod_selection,
    percentile,
    score_negative,
    score_selection,
    wilson_ci,
)

pytestmark = pytest.mark.model_free


def _fake_source(ver: str, start: int, end: int) -> SimpleNamespace:
    return SimpleNamespace(
        row={"document_version_id": ver},
        unit=SimpleNamespace(span=SimpleNamespace(start=start, end=end)),
    )


def test_apply_permutation_all_four_arrangements() -> None:
    items = ["alpha", "beta", "gamma"]
    a, pat_a = apply_permutation(items, "A")
    assert a == [("E1", "alpha"), ("E2", "beta"), ("E3", "gamma")]
    assert pat_a == r"E[1-9][0-9]?"

    b, pat_b = apply_permutation(items, "B")
    assert b == [("E3", "gamma"), ("E2", "beta"), ("E1", "alpha")]
    assert pat_b == r"E[1-9][0-9]?"

    c, pat_c = apply_permutation(items, "C")
    assert c == [("S1", "alpha"), ("S2", "beta"), ("S3", "gamma")]
    assert pat_c == r"S[1-9][0-9]?"

    d, pat_d = apply_permutation(items, "D")
    assert d == [("E1", "gamma"), ("E2", "beta"), ("E3", "alpha")]
    assert pat_d == r"E[1-9][0-9]?"

    with pytest.raises(ValueError):
        apply_permutation(items, "Z")


def test_score_selection_separates_complete_partial_abstain_and_error() -> None:
    slot_map = {
        "E1": _fake_source("v1", 0, 50),
        "E2": _fake_source("v2", 10, 80),
        "E3": _fake_source("v3", 5, 40),
    }
    gold = [
        {"version_id": "v1", "span": [0, 50], "grade": 2},
        {"version_id": "v2", "span": [10, 80], "grade": 2},
    ]

    full = score_selection(
        [{"part": 1, "id": "E1"}, {"part": 2, "id": "E2"}],
        slot_map,
        gold,
        json_valid=True,
        abstained=False,
        technical_error=None,
    )
    assert full["complete_set_correct"] is True
    assert full["requirement_hits"] == 2
    assert full["partial_hit"] is False

    partial = score_selection(
        [{"part": 1, "id": "E1"}, {"part": 2, "id": "E3"}],
        slot_map,
        gold,
        json_valid=True,
        abstained=False,
        technical_error=None,
    )
    assert partial["complete_set_correct"] is False
    assert partial["requirement_hits"] == 1
    assert partial["partial_hit"] is True
    assert partial["wrong_selection"] is True

    # Technical failure must NEVER be counted as abstention
    err = score_selection([], slot_map, gold, json_valid=False, abstained=False, technical_error="TimeoutExpired")
    assert err["technical_failure"] is True
    assert err["abstained"] is False
    assert err["json_valid"] is False


def test_score_negative_never_conflates_error_or_invalid_json_with_abstention() -> None:
    ok_abs = score_negative([], json_valid=True, abstained=True, technical_error=None)
    assert ok_abs["outcome"] == "correct_abstention"
    assert ok_abs["correct_abstention"] is True

    bad_ans = score_negative([{"part": 1, "id": "E1"}], json_valid=True, abstained=False, technical_error=None)
    assert bad_ans["outcome"] == "wrong_answer"
    assert bad_ans["correct_abstention"] is False

    inv = score_negative([], json_valid=False, abstained=False, technical_error=None)
    assert inv["outcome"] == "invalid_json"
    assert inv["correct_abstention"] is False

    tech = score_negative([], json_valid=False, abstained=False, technical_error="TimeoutExpired")
    assert tech["outcome"] == "technical_failure"
    assert tech["correct_abstention"] is False


def test_parsers_and_polarity_normalization() -> None:
    st, claims = parse_prod_selection('{"status":"answer","claims":[{"part":1,"id":"S2"}]}', id_pattern=r"S[1-9][0-9]?")
    assert st == "answer" and claims == [{"part": 1, "id": "S2"}]

    st2, claims2 = parse_bundle_v2_json(
        '{"status":"answer","claims":[{"part":1,"id":"E4","polarity":"NEGATIVE"}]}'
    )
    assert st2 == "answer"
    assert claims2[0]["polarity"] == "NEGATIVE"

    assert normalize_polarity("rule") == "NOT_APPLICABLE"
    assert normalize_polarity("affirmative") == "AFFIRMATIVE"
    assert normalize_polarity("unknown_value") == "UNCERTAIN"

    assert parse_m2a_json('{"status":"answer","id":"E2"}') == ("answer", "E2")
    assert parse_m2a_json('{"status":"abstain","id":null}') == ("abstain", None)
    assert parse_m2c_json('{"verdict":"SUPPORTED"}') == "SUPPORTED"
    assert parse_m2d_json('{"polarity":"NEGATIVE"}') == "NEGATIVE"

    with pytest.raises(ValueError):
        parse_m2c_json('{"verdict":"MAYBE"}')


def test_statistical_helpers() -> None:
    lo, hi = wilson_ci(32, 40)
    assert 0.64 < lo < 0.70 and 0.88 < hi < 0.92
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(12, 0) < 0.001
    boot = paired_bootstrap_ci([0, 0, 0, 1, 1], [1, 1, 1, 1, 1], n_boot=500)
    assert boot["diff"] == 0.6 and boot["ci_low"] >= 0.0


def test_resource_preflight_gate() -> None:
    fake_res = {
        "ram_available_bytes": int(7.3 * 1024**3),
        "disk_free_bytes": int(50.0 * 1024**3),
    }
    ok = check_resource_preflight(
        artifact_bytes=int(1.7 * 1024**3),
        estimated_peak_ram_bytes=int(2.4 * 1024**3),
        cumulative_transfer_bytes=0,
        resources=fake_res,
    )
    assert ok["safe_to_proceed"] is True

    ram_fail = check_resource_preflight(
        artifact_bytes=int(4.0 * 1024**3),
        estimated_peak_ram_bytes=int(7.0 * 1024**3),
        cumulative_transfer_bytes=0,
        resources=fake_res,
    )
    assert ram_fail["safe_to_proceed"] is False
    assert ram_fail["checks"]["sufficient_ram_headroom"] is False

    transfer_fail = check_resource_preflight(
        artifact_bytes=int(3.0 * 1024**3),
        estimated_peak_ram_bytes=int(2.0 * 1024**3),
        cumulative_transfer_bytes=int(4.0 * 1024**3),
        resources=fake_res,
    )
    assert transfer_fail["safe_to_proceed"] is False
    assert transfer_fail["checks"]["within_transfer_budget"] is False
    assert TRANSFER_LIMIT_BYTES == int(6.5 * 1024**3)


def test_phase04_preservation_manifest_integrity() -> None:
    base = REPO_ROOT / "evidence/oracle-diagnostics/phase-04"
    manifest_path = base / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["files_preserved"] == 16
    for rel_path, meta in manifest["entries"].items():
        target = base / rel_path
        assert target.exists(), f"Missing preserved file: {rel_path}"
        assert target.stat().st_size == meta["bytes"]
        assert file_sha256(target) == meta["sha256"]


def test_safe_extract_tar_blocks_traversal_and_unsafe_links(tmp_path: Path) -> None:
    import io
    import tarfile

    from scripts.diagnostics.gguf_runtime import _safe_extract_tar

    # 1. Valid archive with regular file (+ in-root relative symlink on POSIX) succeeds
    ok_tar = tmp_path / "ok.tar.gz"
    with tarfile.open(ok_tar, "w:gz") as tf:
        data = b"hello"
        info = tarfile.TarInfo("pkg/lib.so.1")
        info.size = len(data)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(data))
        if sys.platform != "win32":
            sym = tarfile.TarInfo("pkg/lib.so")
            sym.type = tarfile.SYMTYPE
            sym.linkname = "lib.so.1"
            tf.addfile(sym)
    out_ok = tmp_path / "out_ok"
    _safe_extract_tar(ok_tar, out_ok)
    assert (out_ok / "pkg/lib.so.1").read_bytes() == b"hello"
    if sys.platform != "win32":
        assert (out_ok / "pkg/lib.so").is_symlink()

    # 2. Path traversal member is rejected
    bad_trav = tmp_path / "bad_trav.tar.gz"
    with tarfile.open(bad_trav, "w:gz") as tf:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unsafe tar member path"):
        _safe_extract_tar(bad_trav, tmp_path / "out_trav")

    # 3. Escaping symlink is rejected
    bad_sym = tmp_path / "bad_sym.tar.gz"
    with tarfile.open(bad_sym, "w:gz") as tf:
        sym = tarfile.TarInfo("pkg/evil")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "../../etc/passwd"
        tf.addfile(sym)
    with pytest.raises(ValueError, match="Unsafe symlink target"):
        _safe_extract_tar(bad_sym, tmp_path / "out_sym")

    # 4. Hardlink is rejected
    bad_lnk = tmp_path / "bad_lnk.tar.gz"
    with tarfile.open(bad_lnk, "w:gz") as tf:
        lnk = tarfile.TarInfo("pkg/hard")
        lnk.type = tarfile.LNKTYPE
        lnk.linkname = "pkg/lib.so.1"
        tf.addfile(lnk)
    with pytest.raises(ValueError, match="Unsupported tar member type"):
        _safe_extract_tar(bad_lnk, tmp_path / "out_lnk")
