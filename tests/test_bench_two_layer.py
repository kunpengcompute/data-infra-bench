"""bench_two_layer 纯聚合逻辑单测：分段中位数、correctness 一致性、speedup、digest 稳定。
子进程跑真链路是 IO 边界，不在此验证。
"""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
bench = importlib.import_module("scripts.bench.bench_two_layer")


def _rec(modality, obj, daft_fan, dj_fan, status="exact", gate_ok=True, final_ok=True, daft_seg=319, dj_seg=319):
    return {
        "modality": modality, "object_stage_s": obj, "daft_fanout_stage_s": daft_fan,
        "dj_fanout_stage_s": dj_fan, "count_compare_status": status, "gate_ok": gate_ok,
        "final_ok": final_ok, "daft_segments": daft_seg, "dj_segments": dj_seg,
        "daft_parallel": {"runner": "ray", "parallel": True},
    }


def test_aggregate_medians_and_speedup():
    recs = [_rec("audio", 10.0, 4.0, 24.0), _rec("audio", 12.0, 5.0, 26.0), _rec("audio", 11.0, 3.0, 25.0)]
    agg = bench.aggregate_rounds(recs)
    assert agg["object_stage_s_median"] == 11.0
    assert agg["daft_fanout_stage_s_median"] == 4.0
    assert agg["dj_fanout_stage_s_median"] == 25.0
    assert agg["daft_total_e2e_s_median"] == 14.0     # median([10+4,12+5,11+3])=median([14,17,14])=14
    assert agg["fanout_speedup_daft_over_dj"] == 6.25  # 25/4
    assert agg["correctness_stable"] is True
    # D8：object stage 是 Daft 共享 prep，不得拿去凑 DJ E2E → 无 dj_total_e2e 误导字段
    assert "dj_total_e2e_s_median" not in agg
    assert agg["dj_scope"] == "fanout_only"            # DJ 侧只测 fanout 段，口径自解释


def test_correctness_unstable_if_any_round_fails():
    recs = [_rec("audio", 10, 4, 24), _rec("audio", 10, 4, 24, gate_ok=False)]
    assert bench.aggregate_rounds(recs)["correctness_stable"] is False


def test_video_tolerance_counts_as_ok():
    recs = [_rec("video", 4, 13, 1.2, status="tolerance"), _rec("video", 4, 12, 1.1, status="tolerance")]
    agg = bench.aggregate_rounds(recs)
    assert agg["correctness_stable"] is True  # video 下 tolerance 合格


def test_video_fail_status_not_ok():
    recs = [_rec("video", 4, 13, 1.2, status="fail")]
    assert bench.aggregate_rounds(recs)["correctness_stable"] is False


def test_digest_stable_and_sensitive():
    p = {"modality": "audio", "spec_fingerprint": "sf", "source_object_fingerprint": "src",
         "engine_variant": "daft_ray", "arch": "aarch64", "aggregate": {"x": 1}}
    d1 = bench._bench_digest(p)
    d2 = bench._bench_digest(dict(p))
    assert d1 == d2 and len(d1) == 64
    p2 = dict(p); p2["source_object_fingerprint"] = "other"
    assert bench._bench_digest(p2) != d1


def test_empty_rounds_loud_fails():
    try:
        bench.aggregate_rounds([])
        assert False
    except ValueError:
        pass


def test_bench_cli_help():
    r = subprocess.run([sys.executable, "scripts/bench/bench_two_layer.py", "--help"],
                       cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "fair_e2e" in (r.stdout + r.stderr).lower()
