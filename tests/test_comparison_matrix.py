"""Config-driven comparison matrix: pairing gates, variants, engines, and architectures."""
from __future__ import annotations

import json

import pytest

from scripts.capture import compare_matrix as matrix


def _config(template: dict, scenario: dict) -> dict:
    return {"templates": {"t": template}, "scenarios": {"s": {"template": "t", **scenario}}}


def _write(tmp_path, name: str, *, task="pipe@v0", engine="daft_ray", arch="aarch64",
           family="work", variant="default", elapsed=10.0, bundle="a" * 64,
           sha="deadbeef", profile="fair_e2e", lock_status="pass", output=100):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({
        "task_id": task,
        "engine_id": engine,
        "status": "ok",
        "timestamp_utc": "2026-10-27T00:00:00Z",
        "comparison": {"family": family, "variant": variant},
        "resources": {"arch": arch},
        "code_version": {"git_sha": sha},
        "perf_lock": {"profile": profile, "status": lock_status},
        "metrics": {
            "elapsed_s": elapsed,
            "input_rows": 800,
            "output_rows": output,
            "fixture_bundle": {"verified": True, "bundle_sha256": bundle},
        },
    }), encoding="utf-8")
    return path


def test_daft_native_vs_optimized_pairs_variants_on_same_frozen_input(tmp_path):
    _write(tmp_path, "native", variant="native", elapsed=12.0, profile="engine_best")
    _write(tmp_path, "optimized", variant="optimized", elapsed=6.0, profile="engine_best")
    config = _config(
        {"required_lock_profile": "engine_best", "match_on": ["family", "arch", "input_identity", "code_version"]},
        {"members": [
            {"name": "native", "selector": {"engine": "daft_ray", "variant": "native"}},
            {"name": "optimized", "selector": {"engine": "daft_ray", "variant": "optimized"}},
        ]},
    )
    report = matrix.compare(matrix.collect([tmp_path]), config, "s")
    assert report["status"] == "complete"
    assert report["complete"][0]["ratio"] == pytest.approx(0.5)
    assert "optimized/native" in matrix.render(report)


def test_dual_engine_per_member_contract_allows_divergent_output_counts(tmp_path):
    _write(tmp_path, "daft", engine="daft_ray", elapsed=15.0, output=400)
    _write(tmp_path, "dj", engine="datajuicer_native", elapsed=10.0, output=397)
    config = _config(
        {"required_lock_profile": "fair_e2e", "match_on": ["family", "arch", "input_identity", "code_version"]},
        {"semantic_contract": "per_member_expected_ids", "members": [
            {"name": "daft", "selector": {"engine": "daft_ray"}},
            {"name": "dj", "selector": {"engine": "datajuicer_native"}},
        ]},
    )
    report = matrix.compare(matrix.collect([tmp_path]), config, "s")
    assert report["status"] == "complete"
    assert report["complete"][0]["ratio"] == pytest.approx(10 / 15)


def test_cross_arch_without_x86_is_incomplete_not_a_ratio(tmp_path):
    _write(tmp_path, "arm", arch="aarch64", profile="arch_fair")
    config = _config(
        {"required_lock_profile": "arch_fair", "match_on": ["family", "engine", "variant", "input_identity", "code_version"]},
        {"members": [
            {"name": "arm", "selector": {"arch": "ARM"}},
            {"name": "x86", "selector": {"arch": "x86"}},
        ]},
    )
    report = matrix.compare(matrix.collect([tmp_path]), config, "s")
    assert report["status"] == "incomplete"
    assert not report["complete"]
    assert "x86: expected at least 1 result, found 0" in report["incomplete"][0]["errors"]


def test_different_frozen_bundles_never_pair(tmp_path):
    _write(tmp_path, "daft", engine="daft_ray", bundle="a" * 64)
    _write(tmp_path, "dj", engine="datajuicer_native", bundle="b" * 64)
    config = _config(
        {"required_lock_profile": "fair_e2e", "match_on": ["family", "arch", "input_identity", "code_version"]},
        {"members": [
            {"name": "daft", "selector": {"engine": "daft_ray"}},
            {"name": "dj", "selector": {"engine": "datajuicer_native"}},
        ]},
    )
    report = matrix.compare(matrix.collect([tmp_path]), config, "s")
    assert report["status"] == "incomplete"
    assert len(report["incomplete"]) == 2


def test_wrong_lock_profile_rejects_an_otherwise_matched_pair(tmp_path):
    _write(tmp_path, "daft", engine="daft_ray")
    _write(tmp_path, "dj", engine="datajuicer_native", profile="engine_best")
    config = _config(
        {"required_lock_profile": "fair_e2e", "match_on": ["family", "arch", "input_identity", "code_version"]},
        {"members": [
            {"name": "daft", "selector": {"engine": "daft_ray"}},
            {"name": "dj", "selector": {"engine": "datajuicer_native"}},
        ]},
    )
    report = matrix.compare(matrix.collect([tmp_path]), config, "s")
    assert report["status"] == "incomplete"
    assert "expected 'fair_e2e'" in report["incomplete"][0]["errors"][0]


def test_repeated_fair_runs_are_compared_by_median_and_require_stable_output(tmp_path):
    _write(tmp_path, "daft_1", engine="daft_ray", elapsed=12.0)
    _write(tmp_path, "daft_2", engine="daft_ray", elapsed=8.0)
    _write(tmp_path, "daft_3", engine="daft_ray", elapsed=10.0)
    _write(tmp_path, "dj_1", engine="datajuicer_native", elapsed=6.0)
    _write(tmp_path, "dj_2", engine="datajuicer_native", elapsed=4.0)
    _write(tmp_path, "dj_3", engine="datajuicer_native", elapsed=5.0)
    config = _config(
        {"required_lock_profile": "fair_e2e", "match_on": ["family", "arch", "input_identity", "code_version"]},
        {"members": [
            {"name": "daft", "selector": {"engine": "daft_ray"}},
            {"name": "dj", "selector": {"engine": "datajuicer_native"}},
        ]},
    )
    report = matrix.compare(matrix.collect([tmp_path]), config, "s")
    pair = report["complete"][0]
    assert pair["members"]["daft"]["elapsed_s"] == 10.0
    assert pair["members"]["daft"]["round_count"] == 3
    assert pair["ratio"] == pytest.approx(0.5)


def test_round_aggregate_with_metadata_drift_is_rejected(tmp_path):
    daft = _write(tmp_path, "daft", engine="daft_ray")
    _write(tmp_path, "dj", engine="datajuicer_native")
    doc = json.loads(daft.read_text(encoding="utf-8"))
    doc["rounds"] = {"measured": 3}
    doc["comparison_integrity"] = {"fixture_bundle_consistent": False}
    daft.write_text(json.dumps(doc), encoding="utf-8")
    config = _config(
        {"required_lock_profile": "fair_e2e", "match_on": ["family", "arch", "input_identity", "code_version"]},
        {"members": [
            {"name": "daft", "selector": {"engine": "daft_ray"}},
            {"name": "dj", "selector": {"engine": "datajuicer_native"}},
        ]},
    )
    report = matrix.compare(matrix.collect([tmp_path]), config, "s")
    assert report["status"] == "incomplete"
    assert "inconsistent fixture_bundle_consistent" in report["incomplete"][0]["errors"][0]


def test_arm_aggregate_does_not_hide_raw_x86_result(tmp_path):
    arm = _write(tmp_path, "arm_aggregate", arch="aarch64", profile="arch_fair")
    x86 = _write(tmp_path, "x86_raw", arch="x86_64", profile="arch_fair")
    doc = json.loads(arm.read_text(encoding="utf-8"))
    doc["rounds"] = {"measured": 3}
    arm.write_text(json.dumps(doc), encoding="utf-8")
    config = _config(
        {"required_lock_profile": "arch_fair", "match_on": ["family", "engine", "variant", "input_identity", "code_version"]},
        {"members": [
            {"name": "arm", "selector": {"arch": "ARM"}},
            {"name": "x86", "selector": {"arch": "x86"}},
        ]},
    )
    report = matrix.compare(matrix.collect([tmp_path]), config, "s")
    assert report["status"] == "complete"
    assert report["complete"][0]["members"]["x86"]["source"].endswith("x86_raw.json")


def test_config_validation_rejects_unknown_match_field():
    config = _config(
        {"match_on": ["not_a_fact"]},
        {"members": [
            {"name": "a", "selector": {"engine": "daft_ray"}},
            {"name": "b", "selector": {"engine": "datajuicer_native"}},
        ]},
    )
    with pytest.raises(matrix.ComparisonConfigError, match="match_on"):
        matrix.resolve_scenario(config, "s")
