"""fixture bundle 冻结：仓库冻结记录为权威，缺失或任一组成项不符即拒绝。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from runner.fixture_bundle import (FixtureBundleError, compute_bundle, enforce_for_task, load_record,
                                   verify)

ROOT = Path(__file__).parents[1]
FILES = {
    "lance": "fixtures/f.lance",
    "jsonl_mirror": "fixtures/f.jsonl",
    "manifest": "fixtures/f.manifest.json",
    "expected": "fixtures/f.expected.json",
    "fingerprint_sidecar": "fixtures/f.mirror.meta.json",
}


def _bundle(root: Path) -> None:
    lance = pytest.importorskip("lance")
    pa = pytest.importorskip("pyarrow")
    from runner.id_expectations import file_sha256
    from runner.input_fingerprint import content_fingerprint_generic

    rows = [{"text": "a b c d e f", "source_doc_id": 0}, {"text": "g h i j k l", "source_doc_id": 1}]
    fx = root / "fixtures"
    fx.mkdir(parents=True)
    lance.write_dataset(pa.Table.from_pylist(rows), str(fx / "f.lance"))
    (fx / "f.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (fx / "f.expected.json").write_text(json.dumps({"id_field": "source_doc_id", "expected_kept_ids": [0, 1],
                                                    "expected_dropped_ids": []}))
    (fx / "f.manifest.json").write_text(json.dumps({"expected_sha256": file_sha256(fx / "f.expected.json")}))
    (fx / "f.mirror.meta.json").write_text(json.dumps({"dataset_fingerprint": content_fingerprint_generic(rows),
                                                       "exported_at": "2026-10-26T00:00:00Z"}))


def _record(tmp_path: Path, **over) -> Path:
    rec = {"fixture_id": "f", "status": "pending", "files": FILES, "components": None,
           "bundle_sha256": None, "frozen": None, **over}
    p = tmp_path / "record.json"
    p.write_text(json.dumps(rec))
    return p


def _frozen(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    computed = compute_bundle(load_record(_record(tmp_path)), root)
    return _record(tmp_path, status="frozen", components=computed["components"],
                   bundle_sha256=computed["bundle_sha256"])


@pytest.fixture
def root(tmp_path):
    _bundle(tmp_path / "root")
    return tmp_path / "root"


def test_pending_record_is_refused(tmp_path, root):
    record = load_record(_record(tmp_path))
    errors = verify(record, compute_bundle(record, root))
    assert errors and "no frozen value" in errors[0]


def test_frozen_bundle_passes(tmp_path, root):
    record = load_record(_frozen(tmp_path))
    assert verify(record, compute_bundle(record, root)) == []


@pytest.mark.parametrize("target, edit, error", [
    ("f.jsonl", lambda t: t.replace("a b c", "a b x"), "jsonl_sha256"),
    ("f.expected.json", lambda t: t.replace("[0, 1]", "[0]"), "expected_sha256"),
    ("f.manifest.json", lambda t: t[:-1] + ', "x": 1}', "manifest_sha256"),
])
def test_any_changed_component_is_refused(tmp_path, root, target, edit, error):
    record = load_record(_frozen(tmp_path))
    p = root / "fixtures" / target
    p.write_text(edit(p.read_text()))
    assert any(e.startswith(error) for e in verify(record, compute_bundle(record, root)))


def test_editing_manifest_and_expected_together_is_still_refused(tmp_path, root):
    """复核指出的缺口：两份外部文件一起改，自洽但与仓库冻结值不符。"""
    from runner.id_expectations import file_sha256

    record = load_record(_frozen(tmp_path))
    fx = root / "fixtures"
    (fx / "f.expected.json").write_text(json.dumps({"id_field": "source_doc_id", "expected_kept_ids": [0],
                                                    "expected_dropped_ids": [1]}))
    (fx / "f.manifest.json").write_text(json.dumps({"expected_sha256": file_sha256(fx / "f.expected.json")}))
    computed = compute_bundle(record, root)
    assert computed["consistency"]["manifest_expected_sha256_matches"]          # internally consistent…
    errors = verify(record, computed)
    assert any(e.startswith("expected_sha256") for e in errors)                  # …but not the frozen bundle
    assert any(e.startswith("manifest_sha256") for e in errors)


def test_changed_lance_content_and_stale_sidecar_are_refused(tmp_path, root):
    lance = pytest.importorskip("lance")
    pa = pytest.importorskip("pyarrow")
    record = load_record(_frozen(tmp_path))
    lance.write_dataset(pa.Table.from_pylist([{"text": "z", "source_doc_id": 9}]),
                        str(root / "fixtures" / "f.lance"), mode="overwrite")
    errors = verify(record, compute_bundle(record, root))
    assert any(e.startswith("lance_content_fingerprint") for e in errors)
    assert any("sidecar_fingerprint_matches_lance" in e for e in errors)
    assert any("jsonl_content_matches_lance" in e for e in errors)


def test_hand_edited_record_is_refused(tmp_path, root):
    rec = json.loads(_frozen(tmp_path).read_text())
    rec["components"]["lance_rows"] = 3                       # edited without recomputing bundle_sha256
    p = tmp_path / "record.json"
    p.write_text(json.dumps(rec))
    errors = verify(load_record(p), compute_bundle(load_record(p), root))
    assert any("does not match its own components" in e for e in errors)


def test_enforce_refuses_and_debug_override_is_recorded_unverified(tmp_path, root):
    task = {"input": {"bundle_freeze": str(_record(tmp_path))}}
    with pytest.raises(FixtureBundleError, match="refused"):
        enforce_for_task(task, root=root)
    info = enforce_for_task(task, allow_unfrozen=True, root=root)
    assert info["verified"] is False and info["errors"]
    task_frozen = {"input": {"bundle_freeze": str(_frozen(tmp_path))}}
    assert enforce_for_task(task_frozen, root=root)["verified"] is True
    assert enforce_for_task({"input": {}}, root=root) is None


def test_repo_record_for_the_new_pipeline_is_declared_and_refuses_unfrozen_or_foreign_data(tmp_path, root):
    task = json.loads((ROOT / "tasks/pipeline_text_fineweb_minhash_lsh.json").read_text())
    assert task["input"]["bundle_freeze"] == "configs/fixture_freeze/text_neardup_s0.json"
    record = load_record(task["input"]["bundle_freeze"])
    assert set(record["files"]) >= {"lance", "jsonl_mirror", "manifest", "expected", "fingerprint_sidecar"}
    with pytest.raises(FixtureBundleError):
        enforce_for_task(task, root=tmp_path / "empty")


def test_freeze_cli_writes_checks_and_will_not_overwrite(tmp_path, root):
    rec = _record(tmp_path)
    cli = [sys.executable, str(ROOT / "scripts/data/freeze_fixture_bundle.py"), "--record", str(rec), "--root", str(root)]
    assert subprocess.run(cli + ["--check"], capture_output=True).returncode == 1          # pending
    assert subprocess.run(cli + ["--write"], capture_output=True).returncode == 0
    assert json.loads(rec.read_text())["status"] == "frozen"
    assert subprocess.run(cli + ["--check"], capture_output=True).returncode == 0
    p = root / "fixtures" / "f.expected.json"
    p.write_text(p.read_text().replace("[0, 1]", "[1, 0]"))
    assert subprocess.run(cli + ["--check"], capture_output=True).returncode == 1
    assert subprocess.run(cli + ["--write"], capture_output=True).returncode == 1          # no silent re-freeze


def test_golden_requires_run_to_have_used_the_frozen_bundle(tmp_path, root):
    from runner.golden_extract import _extract_fixture_bundle

    rec = _frozen(tmp_path)
    sha = json.loads(rec.read_text())["bundle_sha256"]
    assert _extract_fixture_bundle(str(rec), {"fixture_bundle": {"verified": True, "bundle_sha256": sha}}, str(root))["ok"]
    for ran in ({}, {"verified": False, "bundle_sha256": sha}, {"verified": True, "bundle_sha256": "0" * 64}):
        assert not _extract_fixture_bundle(str(rec), {"fixture_bundle": ran}, str(root))["ok"]


def test_emit_copies_verified_bundle_into_run_manifest():
    from scripts.pipelines.emit_run_manifest import build_run_manifest_entry

    task = {"task_id": "p@v0", "pipeline": []}
    result = {"status": "ok", "metrics": {"output_rows": 1, "fixture_bundle": {
        "freeze_record": "configs/fixture_freeze/x.json", "fixture_id": "x", "bundle_sha256": "ab", "verified": True,
        "errors": []}}}
    _, entry = build_run_manifest_entry(task, result_doc=result)
    assert entry["fixture_bundle"] == {"freeze_record": "configs/fixture_freeze/x.json", "fixture_id": "x",
                                       "bundle_sha256": "ab", "verified": True}
