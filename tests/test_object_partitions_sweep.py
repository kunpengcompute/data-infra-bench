"""object_partitions N-sweep 的纯判读函数单测（不跑 daft）：字段归一 + 平台/回落点分析。

只测 sweep 的判读逻辑(_extract 三 runner 字段名归一、analyze 的 best_n/平台点/存活守恒)；
真跑曲线在 benchmark 主机上采集。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "objsweep", _REPO / "scripts/bench/sweep_object_partitions.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)


def test_extract_normalizes_video_fields():
    rec = {"object_stage_s": 1.5, "object_rows_in": 1000, "object_rows_surviving": 987,
           "object_parallel": {"object_partitions_requested": 64, "object_partitions_actual": 64}}
    ex = sweep._extract(rec)
    assert ex == {"object_stage_s": 1.5, "object_partitions_requested": 64,
                  "object_partitions_actual": 64, "objects_in": 1000, "surviving": 987}


def test_extract_normalizes_audio_fields():
    rec = {"object_stage_s": 2.0, "objects_in": 500, "surviving": 500,
           "object_parallel": {"object_partitions_requested": 8, "object_partitions_actual": 8}}
    ex = sweep._extract(rec)
    assert ex["objects_in"] == 500 and ex["surviving"] == 500
    assert ex["object_partitions_actual"] == 8


def _pt(n, s, surviving=100):
    return {"n_requested": n, "object_stage_s_median": s, "surviving": surviving,
            "object_partitions_actual": n}


def test_analyze_best_and_plateau():
    # 8→显著提速,16 仍提速,32 起收益 <5% → 平台自 16 开始;最优在最快点
    pts = [_pt(1, 10.0), _pt(8, 2.0), _pt(16, 1.0), _pt(32, 0.98), _pt(64, 0.97)]
    a = sweep.analyze(pts, knee_tol=0.05)
    assert a["best_n"] == 64
    assert a["plateau_starts_at_n"] == 16  # 16→32 改善 <5% → 平台起于 16
    assert a["surviving_conserved"] is True


def test_analyze_flags_regression_as_diminishing():
    # 高 N 回落(object_stage_s 反增)也算收益 <容差 → 平台/回落点被标出
    pts = [_pt(1, 10.0), _pt(8, 2.0), _pt(64, 3.0)]
    a = sweep.analyze(pts, knee_tol=0.05)
    assert a["best_n"] == 8
    assert a["plateau_starts_at_n"] == 8  # 8→64 变慢 → 自 8 起不再受益


def test_analyze_flags_surviving_drift():
    pts = [_pt(1, 10.0, surviving=100), _pt(8, 2.0, surviving=99)]
    a = sweep.analyze(pts, knee_tol=0.05)
    assert a["surviving_conserved"] is False
    assert a["surviving_values"] == [99, 100]
