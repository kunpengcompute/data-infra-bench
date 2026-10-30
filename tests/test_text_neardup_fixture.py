"""近重复 fixture 构建（纯函数）与按 ID 期望核对、golden 合同接入。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from runner.golden_acceptance import check_golden, validate_contract
from runner.id_expectations import compare_kept_ids
from scripts.data.build_text_neardup_fixture import build_rows, jaccard, pick_originals, shingles

ROOT = Path(__file__).parents[1]


def _doc(prefix: str, n: int = 250) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def _build(seed: int = 7):
    originals = [_doc(f"w{k}_") for k in range(12)]
    return build_rows(originals, clusters=4, seed=seed, min_variant_jaccard=0.93)


def test_rows_ids_and_expectations_are_consistent():
    rows, exp = _build()
    assert [r["source_doc_id"] for r in rows] == list(range(len(rows)))       # frozen, dense, in row order
    assert len(rows) == 12 + 4 * 4
    assert exp["kinds"] == {"original": 12, "exact": 4, "spacing": 4, "one_word": 4, "chain": 4}
    for c in exp["clusters"]:
        assert len(c["member_ids"]) == 5 and c["expected_kept"] == min(c["member_ids"])
    kept, dropped = set(exp["expected_kept_ids"]), set(exp["expected_dropped_ids"])
    assert not kept & dropped and kept | dropped == set(range(len(rows)))
    assert len(kept) == 12 and len(dropped) == 16


def test_build_is_deterministic_and_variants_stay_far_from_threshold():
    a, b = _build(seed=7), _build(seed=7)
    assert a == b
    rows, _ = a
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        if r["_group"]:
            by_group.setdefault(r["_group"], []).append(r)
    for members in by_group.values():
        orig = next(r for r in members if r["_kind"] == "original")
        for r in members:
            if r["_kind"] in ("exact", "spacing", "one_word"):
                assert jaccard(shingles(r["text"]), shingles(orig["text"])) >= 0.93


def test_originals_with_natural_near_duplicates_are_excluded():
    base = _doc("x")
    texts = [base, base.replace("x10 ", "zz "), _doc("y"), "short text"]
    picked = pick_originals(texts, n=2, min_words=200, max_jaccard=0.3)
    assert picked == [base, _doc("y")]
    with pytest.raises(ValueError, match="only 2 qualifying"):
        pick_originals(texts, n=3, min_words=200, max_jaccard=0.3)


def test_compare_kept_ids_reports_each_kind_of_mismatch():
    exp = {"id_field": "source_doc_id", "expected_kept_ids": [0, 2], "expected_dropped_ids": [1, 3]}
    assert compare_kept_ids(exp, [0, 2, 2])["ok"]                              # chunk duplicates are fine
    bad = compare_kept_ids(exp, [0, 1, 9])
    assert not bad["ok"]
    assert (bad["missing_expected_kept"], bad["kept_but_expected_dropped"], bad["unknown_ids"]) == (1, 1, 1)


def test_golden_contract_enforces_id_expectations():
    contract = {"pipeline_id": "p", "lance_outputs": ["x.lance"],
                "id_expectations": {"expected": "e.json", "manifest": "m.json", "id_field": "source_doc_id"}}
    assert validate_contract(contract) == []
    assert validate_contract({"pipeline_id": "p", "lance_outputs": ["x.lance"],
                              "id_expectations": {"expected": "e.json", "id_field": "source_doc_id"}})
    base = {"status": "ok", "output_rows": 2, "lance_readable": True}
    ok = {"readable": True, **compare_kept_ids(
        {"expected_kept_ids": [0], "expected_dropped_ids": [1]}, [0])}
    assert not [e for e in check_golden(contract, {**base, "id_expectation": ok}) if "ID" in e]
    wrong = {"readable": True, **compare_kept_ids(
        {"expected_kept_ids": [0], "expected_dropped_ids": [1]}, [0, 1])}
    assert any("按 ID 期望不符" in e for e in check_golden(contract, {**base, "id_expectation": wrong}))
    assert any("无法按 ID 核对" in e for e in check_golden(contract, base))


def test_candidate_is_registered_outside_the_strict_matrix():
    cls = json.loads((ROOT / "configs/pipeline_classification.json").read_text(encoding="utf-8"))
    assert cls["divergent_candidate"] == ["pipeline_text_fineweb_minhash_lsh"]
    strict = set(cls["core_business"]) | set(cls["framework_parity"]) | set(cls["engine_best"])
    assert "pipeline_text_fineweb_minhash_lsh" not in strict
    golden = json.loads((ROOT / "configs/golden_acceptance.json").read_text(encoding="utf-8"))
    from scripts.validation.check_golden_acceptance import build_contract
    assert validate_contract(build_contract(golden, "pipeline_text_fineweb_minhash_lsh")) == []


def _fixture_files(tmp_path, kept=(0,), dropped=(1,)):
    from runner.id_expectations import file_sha256

    exp = tmp_path / "f.expected.json"
    exp.write_text(json.dumps({"id_field": "source_doc_id", "expected_kept_ids": list(kept),
                               "expected_dropped_ids": list(dropped)}))
    man = tmp_path / "f.manifest.json"
    man.write_text(json.dumps({"expected_sha256": file_sha256(exp)}))
    return exp, man


class _View:
    def __init__(self, ids):
        self._ids = ids

    def count_rows(self):
        return len(self._ids)

    def schema(self):
        return None

    def column_values(self, name):
        assert name == "source_doc_id"
        return list(self._ids)


def _observe(tmp_path, exp, man, ids, versions=None, seen=None):
    from runner.golden_extract import extract_observed

    def reader(path, version=None):
        if seen is not None:
            seen.append(version)
        return _View(ids)

    contract = {"pipeline_id": "p", "lance_outputs": ["out.lance"],
                "id_expectations": {"expected": str(exp), "manifest": str(man), "id_field": "source_doc_id"}}
    run = {"status": "ok", "lance_outputs": {"main": "out.lance"}, "primary_output": "main"}
    if versions:
        run["lance_output_versions"] = versions
    return extract_observed(run, contract, root=str(tmp_path), lance_reader=reader)["id_expectation"]


def test_golden_rejects_a_modified_expected_file(tmp_path):
    exp, man = _fixture_files(tmp_path)
    assert _observe(tmp_path, exp, man, [0])["ok"]
    exp.write_text(exp.read_text().replace("[0]", "[0, 1]", 1))      # tamper after freezing
    obs = _observe(tmp_path, exp, man, [0])
    assert not obs["readable"] and "sha256" in obs["error"]


def test_golden_opens_outputs_at_the_recorded_run_version(tmp_path):
    exp, man = _fixture_files(tmp_path)
    seen: list = []
    _observe(tmp_path, exp, man, [0], versions={"main": 3}, seen=seen)
    assert seen == [3]


def test_recorded_version_reads_this_runs_data_after_path_is_overwritten(tmp_path):
    lance = pytest.importorskip("lance")
    pa = pytest.importorskip("pyarrow")
    from runner.golden_extract import _default_lance_reader

    uri = str(tmp_path / "out.lance")
    v1 = lance.write_dataset(pa.table({"source_doc_id": [0, 2]}), uri).version
    lance.write_dataset(pa.table({"source_doc_id": [7]}), uri, mode="overwrite")   # a later run
    assert _default_lance_reader(Path(uri), v1).column_values("source_doc_id") == [0, 2]


def test_dj_run_output_is_written_per_run_without_internal_fields(tmp_path):
    pytest.importorskip("lance")
    from runner.dj_native import _write_run_output_lance

    export = tmp_path / "export.jsonl"
    export.write_text("\n".join(json.dumps({"text": t, "source_doc_id": i, "__dj__stats__": {"x": 1}})
                                 for i, t in enumerate(["a", "b"])) + "\n")
    out = _write_run_output_lance(export, tmp_path / "run_output_main.lance")
    assert out["rows"] == 2 and out["written_by"] == "datajuicer_native" and out["version"] >= 1
    from runner.golden_extract import _default_lance_reader
    view = _default_lance_reader(Path(out["path"]), out["version"])
    assert view.column_values("source_doc_id") == [0, 1]
    assert "__dj__stats__" not in view.schema().names
