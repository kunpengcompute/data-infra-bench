"""D4 scale freeze 框架单测（设计 验收）：sidecar 度量 / 阈值 TBD 不解封 /
跨机 parity 一致 pass、篡改 fail / 六模态结构覆盖。真实文件系统度量（不需 daft/lance）。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from runner.scale_freeze import (
    build_sidecar,
    compare_sidecars,
    evaluate_thresholds,
    measure_path,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCALE_CFG = json.loads((_REPO_ROOT / "configs/scale_freeze.json").read_text())


def _fixed_now():
    return "2026-07-07T00:00:00Z"


def _no_lance(_path):  # 单测不探 Lance，注入 None
    return None


def _mk_input(tmp_path, name="in", contents=None):
    contents = contents or {"a.txt": b"hello", "sub/b.txt": b"world"}
    root = tmp_path / name
    for rel, data in contents.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    return root


# ---------------- 度量 ----------------

def test_measure_path_structured_evidence(tmp_path):
    root = _mk_input(tmp_path)
    m = measure_path(root)
    assert m["files"] == 2
    assert m["bytes"] == len(b"hello") + len(b"world")
    assert isinstance(m["sha256_rollup"], str) and len(m["sha256_rollup"]) == 64


def test_measure_deterministic_same_bytes(tmp_path):
    a = _mk_input(tmp_path, "a")
    b = _mk_input(tmp_path, "b")  # 相同内容 → rollup 必须一致
    assert measure_path(a)["sha256_rollup"] == measure_path(b)["sha256_rollup"]


def test_measure_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        measure_path(tmp_path / "nope")


# ---------------- 阈值：TBD 不解封 ----------------

def test_thresholds_tbd_status_and_no_unblock():
    sidecar = {"modality": "text", "rows": 100, "bytes": 999, "files": 3, "metrics": {}}
    ev = evaluate_thresholds(sidecar, _SCALE_CFG)  # 全 TBD
    assert ev["threshold_status"] == "TBD"
    assert ev["perf_unblocked"] is False


def test_thresholds_met_but_config_locked_stays_blocked():
    # 即便达标，unblock_perf=false（框架期）→ 不解封
    cfg = {"unblock_perf": False,
           "modalities": {"text": {"rows_min": 10, "bytes_min": 1, "files_min": 1}}}
    sidecar = {"modality": "text", "rows": 100, "bytes": 999, "files": 3, "metrics": {}}
    ev = evaluate_thresholds(sidecar, cfg)
    assert ev["threshold_status"] == "met"
    assert ev["perf_unblocked"] is False
    cfg2 = dict(cfg, unblock_perf=True)  # 显式解封才 True
    assert evaluate_thresholds(sidecar, cfg2)["perf_unblocked"] is True


def test_thresholds_below_flags_unmet():
    cfg = {"unblock_perf": True, "modalities": {"text": {"rows_min": 1000}}}
    sidecar = {"modality": "text", "rows": 100, "metrics": {}}
    ev = evaluate_thresholds(sidecar, cfg)
    assert ev["threshold_status"] == "below"
    assert any("rows=100" in u for u in ev["unmet_thresholds"])
    assert ev["perf_unblocked"] is False


def test_threshold_metric_from_metrics_block():
    cfg = {"unblock_perf": True, "modalities": {"audio": {"duration_s_min": 60}}}
    sidecar = {"modality": "audio", "metrics": {"duration_s": 30}}
    ev = evaluate_thresholds(sidecar, cfg)
    assert ev["threshold_status"] == "below"
    assert any("duration_s=30" in u for u in ev["unmet_thresholds"])


# ---------------- sidecar 组装 ----------------

def test_build_sidecar_shape(tmp_path):
    root = _mk_input(tmp_path)
    sc = build_sidecar("pipeline_text_vectorize_full_min", "text", root, _SCALE_CFG,
                       extra_metrics={"duration_s": None}, lance_probe_fn=_no_lance,
                       now_fn=_fixed_now, git_commit="abc123")
    for k in ("pipeline", "modality", "files", "bytes", "sha256_rollup", "rows",
              "partition_spec", "source_dataset", "source_version",
              "threshold_status", "perf_unblocked", "generated_at", "git_commit"):
        assert k in sc, k
    assert sc["threshold_status"] == "TBD" and sc["perf_unblocked"] is False
    assert sc["git_commit"] == "abc123"


# ---------------- parity gate ----------------

def _sidecar(tmp_path, name):
    root = _mk_input(tmp_path, name)
    return build_sidecar("pipeline_text_vectorize_full_min", "text", root, _SCALE_CFG,
                         lance_probe_fn=_no_lance, now_fn=_fixed_now, git_commit="c")


def test_parity_identical_pass(tmp_path):
    a = _sidecar(tmp_path, "arm")
    b = _sidecar(tmp_path, "x86")  # 相同内容
    assert compare_sidecars(a, b) == []


def test_parity_bytes_tamper_fails(tmp_path):
    a = _sidecar(tmp_path, "arm")
    b = _sidecar(tmp_path, "x86")
    b["bytes"] = a["bytes"] + 1
    assert any("bytes" in d for d in compare_sidecars(a, b))


def test_parity_sha256_tamper_fails(tmp_path):
    a = _sidecar(tmp_path, "arm")
    b = _sidecar(tmp_path, "x86")
    b["sha256_rollup"] = "deadbeef"
    assert any("sha256_rollup" in d for d in compare_sidecars(a, b))


def test_parity_partition_tamper_fails(tmp_path):
    a = _sidecar(tmp_path, "arm")
    b = _sidecar(tmp_path, "x86")
    b["partition_spec"] = {"num_fragments": 99}
    assert any("partition_spec" in d for d in compare_sidecars(a, b))


def test_parity_generated_at_and_commit_ignored(tmp_path):
    a = _sidecar(tmp_path, "arm")
    b = _sidecar(tmp_path, "x86")
    b["generated_at"] = "2099-01-01T00:00:00Z"
    b["git_commit"] = "different"
    assert compare_sidecars(a, b) == []  # 溯源字段不进 parity


# ---------------- config：六模态结构覆盖 ----------------

def test_scale_config_covers_six_modalities():
    mods = _SCALE_CFG["modalities"]
    assert set(mods) == {"text", "image", "audio", "video", "pdf", "ad"}
    for m, th in mods.items():
        assert any(k.endswith("_min") for k in th), f"{m} 无 _min 阈值字段"
    # 每条 core pipeline 都登记 modality（不把未登记 pipeline 当 scale）
    cls = json.loads((_REPO_ROOT / "configs/pipeline_classification.json").read_text())
    for pid in cls["core_business"]:
        assert pid in _SCALE_CFG["pipelines"], f"{pid} 未登记 scale modality"
        assert _SCALE_CFG["pipelines"][pid]["modality"] in mods


# ---------------- CLI parity gate 端到端 ----------------

def test_cli_parity_pass_and_fail(tmp_path):
    a = _sidecar(tmp_path, "arm")
    b = _sidecar(tmp_path, "x86")
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a))
    pb.write_text(json.dumps(b))
    r = subprocess.run([sys.executable, "scripts/validation/check_scale_parity.py",
                        "--a", str(pa), "--b", str(pb)],
                       cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "两机输入一致" in r.stdout and "仍暂停" in r.stdout  # TBD → 不解封

    b["bytes"] += 7
    pb.write_text(json.dumps(b))
    r2 = subprocess.run([sys.executable, "scripts/validation/check_scale_parity.py",
                         "--a", str(pa), "--b", str(pb)],
                        cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r2.returncode == 3
    assert "禁止" in r2.stdout
