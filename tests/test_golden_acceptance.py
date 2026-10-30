"""golden acceptance 纯逻辑单测（设计裁定③ fail 条件）+ config 合法 + CLI dry gate。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from runner.golden_acceptance import check_golden, validate_contract

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _ok_result():
    return {
        "status": "ok", "output_rows": 10, "columns": {"text": "str", "embedding": "list"},
        "lance_readable": True, "fingerprints_ok": {"input_fingerprint": True},
        "vector_columns": {"embedding": {"dim": 384, "is_fixed_size_list": True}},
        "filter_kept": 8, "filter_dropped": 2, "parent_link_ok": {"chk": True},
    }


def _contract(**kw):
    base = {"pipeline_id": "p", "required_columns": ["text"], "required_fingerprints": ["input_fingerprint"]}
    base.update(kw)
    return base


def test_clean_pass():
    assert check_golden(_contract(), _ok_result()) == []


def test_status_not_ok_fails():
    r = _ok_result(); r["status"] = "error"
    assert any("status" in e for e in check_golden(_contract(), r))


def test_empty_output_fails_unless_allowed():
    r = _ok_result(); r["output_rows"] = 0
    assert any("output_rows" in e for e in check_golden(_contract(), r))
    assert check_golden(_contract(allow_empty=True), r) == []  # 明确允许空则放行


def test_missing_required_column_fails():
    r = _ok_result(); del r["columns"]["text"]
    assert any("required column" in e for e in check_golden(_contract(), r))


def test_vector_dim_mismatch_fails():
    r = _ok_result(); r["vector_columns"]["embedding"] = {"dim": 16, "is_fixed_size_list": True}
    assert any("维度" in e for e in check_golden(_contract(vector_columns={"embedding": 384}), r))


def test_vector_not_fixed_size_list_fails():
    r = _ok_result(); r["vector_columns"]["embedding"] = {"dim": 384, "is_fixed_size_list": False}
    assert any("fixed_size_list" in e for e in check_golden(_contract(vector_columns={"embedding": 384}), r))


def test_fingerprint_inconsistent_fails():
    r = _ok_result(); r["fingerprints_ok"]["input_fingerprint"] = False
    assert any("fingerprint" in e for e in check_golden(_contract(), r))


def test_parent_link_broken_fails():
    r = _ok_result(); r["parent_link_ok"]["video_frames"] = False
    assert any("断链" in e for e in check_golden(_contract(parent_link_checks=["video_frames"]), r))


def test_filter_effect_requires_kept_and_dropped():
    r = _ok_result(); r["filter_dropped"] = 0
    errs = check_golden(_contract(expected_filter_effect="has_kept_and_dropped"), r)
    assert any("剔除" in e for e in errs)


def test_lance_unreadable_fails():
    r = _ok_result(); r["lance_readable"] = False
    assert any("回读" in e for e in check_golden(_contract(lance_outputs=["x.lance"]), r))


def test_validate_contract_catches_bad_config():
    assert validate_contract({"expected_filter_effect": "wat"})  # 非法枚举
    assert validate_contract({"pipeline_id": "p", "vector_columns": {"e": 0}})  # 维度非正


def test_golden_config_is_valid_and_covers_core():
    golden = json.loads((_REPO_ROOT / "configs/golden_acceptance.json").read_text())
    cls = json.loads((_REPO_ROOT / "configs/pipeline_classification.json").read_text())
    from scripts.validation.check_golden_acceptance import build_contract  # noqa
    for pid in cls["core_business"]:
        c = build_contract(golden, pid)
        assert validate_contract(c) == [], f"{pid} contract 非法: {validate_contract(c)}"


def test_cli_dry_gate_passes_core_no_stub():
    # D2 已清零 → dry gate（contract 自检 + core 无 stub）应通过 exit 0
    r = subprocess.run([sys.executable, "scripts/validation/check_golden_acceptance.py"],
                       cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "golden acceptance 通过" in r.stdout


def test_missing_core_errors_only_in_full_mode():
    from scripts.validation.check_golden_acceptance import missing_core_errors
    core = ["a", "b", "c"]
    # dry 模式：不检查覆盖，即使 results 为空也无 [missing]
    assert missing_core_errors(core, {}, full_mode=False) == []
    # full 模式：缺的 core 逐条报 [missing]
    errs = missing_core_errors(core, {"a": {"status": "ok"}}, full_mode=True)
    assert len(errs) == 2 and all("[missing]" in e for e in errs)
    assert any("b" in e for e in errs) and any("c" in e for e in errs)
    # full 模式全覆盖：无 [missing]
    full = {pid: {"status": "ok"} for pid in core}
    assert missing_core_errors(core, full, full_mode=True) == []


def test_cli_full_mode_missing_core_fails(tmp_path):
    # full 模式（--result-json）给一个不覆盖任何 core 的空结果集 → 缺项闸必须 exit 3，
    # 不能退回 dry 静默放行。空 results 时 extract_observed 不会被调用，无需真 Lance。
    rj = tmp_path / "empty_results.json"
    rj.write_text(json.dumps({}), encoding="utf-8")
    r = subprocess.run([sys.executable, "scripts/validation/check_golden_acceptance.py",
                        "--result-json", str(rj)],
                       cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "[missing]" in r.stdout
    assert "mode=full" in r.stdout


def test_resolve_targets_single_batch_and_illegal():
    from scripts.validation.check_golden_acceptance import resolve_targets, missing_core_errors
    core = ["a", "b", "c"]
    # 单条成功：合法 ID → 只这一条；该条有 result 即覆盖满足（其余缺失无关）
    targets, err = resolve_targets(core, "b")
    assert targets == ["b"] and err is None
    assert missing_core_errors(targets, {"b": {"status": "ok"}}, full_mode=True) == []
    # 批次：未给 ID → 整个 core
    assert resolve_targets(core, None) == (core, None)
    # 非法 ID → 空 targets + 报错
    t2, e2 = resolve_targets(core, "zzz")
    assert t2 == [] and e2 and "不在 core set" in e2


def test_cli_illegal_pipeline_id_exit3(tmp_path):
    # 非法 ID：--pipeline-id 不属于 core set → exit 3，不静默降级
    rj = tmp_path / "r.json"; rj.write_text("{}", encoding="utf-8")
    r = subprocess.run([sys.executable, "scripts/validation/check_golden_acceptance.py",
                        "--pipeline-id", "not_a_real_core", "--result-json", str(rj)],
                       cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "不在 core set" in r.stdout


def test_cli_single_scope_only_demands_that_pipeline(tmp_path):
    # 单条 scope 关键行为（修 D4 逐条阻塞）：给了 --pipeline-id X 时，其余 core 缺失不导致失败。
    # 此处 X 自身也缺 result → 只报 1 条 [missing]，而非 11 条整批。
    core = json.loads((_REPO_ROOT / "configs/pipeline_classification.json").read_text())["core_business"]
    pid = core[0]
    rj = tmp_path / "r.json"; rj.write_text("{}", encoding="utf-8")
    r = subprocess.run([sys.executable, "scripts/validation/check_golden_acceptance.py",
                        "--pipeline-id", pid, "--result-json", str(rj)],
                       cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 3, r.stdout + r.stderr
    assert f"scope=single:{pid}" in r.stdout
    assert f"targets=1/{len(core)}" in r.stdout
    assert r.stdout.count("[missing]") == 1  # 只缺自己这一条，不被其余 core 拖累
