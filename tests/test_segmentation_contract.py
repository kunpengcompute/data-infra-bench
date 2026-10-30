"""segmentation_contract 单测（纯 stdlib，可本地运行）——Q7 三把硬锁。"""
from __future__ import annotations

import pytest

from runner import segmentation_contract as sc


# ---- spec 规范化 / 指纹（硬锁 1）----

def test_spec_fingerprint_stable_and_param_sensitive():
    fp1 = sc.spec_fingerprint({"strategy": "uniform_fps", "fps": 1.0})
    fp2 = sc.spec_fingerprint({"strategy": "uniform_fps", "fps": 1.0})
    fp3 = sc.spec_fingerprint({"strategy": "uniform_fps", "fps": 2.0})
    assert fp1 == fp2 and fp1 != fp3 and len(fp1) == 64


def test_unknown_strategy_and_bad_params_raise():
    with pytest.raises(ValueError):
        sc.normalize_spec({"strategy": "magic"})
    with pytest.raises(ValueError):
        sc.normalize_spec({"strategy": "uniform_fps", "fps": 0})
    with pytest.raises(ValueError):
        sc.normalize_spec({"strategy": "fixed_count", "count": 0})


def test_is_plannable():
    assert sc.is_plannable({"strategy": "uniform_fps", "fps": 1})
    assert sc.is_plannable({"strategy": "whole"})
    assert not sc.is_plannable({"strategy": "keyframe"})


# ---- plan_segments 确定性（硬锁 2 基础）----

def test_plan_uniform_fps():
    segs = sc.plan_segments(5000, {"strategy": "uniform_fps", "fps": 1.0})
    assert [s["segment_index"] for s in segs] == [0, 1, 2, 3, 4]
    assert [s["start_ms"] for s in segs] == [0, 1000, 2000, 3000, 4000]
    assert all(s["start_ms"] == s["end_ms"] for s in segs)  # 帧是瞬时


def test_plan_fixed_count_midpoint():
    segs = sc.plan_segments(1000, {"strategy": "fixed_count", "count": 4})
    # 中点采样: (i+0.5)*1000/4 = 125,375,625,875
    assert [s["start_ms"] for s in segs] == [125, 375, 625, 875]


def test_plan_fixed_interval_clips():
    segs = sc.plan_segments(2500, {"strategy": "fixed_interval_ms", "interval_ms": 1000})
    assert [(s["start_ms"], s["end_ms"]) for s in segs] == [(0, 1000), (1000, 2000), (2000, 2500)]


def test_plan_whole():
    segs = sc.plan_segments(3333, {"strategy": "whole"})
    assert segs == [{"segment_index": 0, "start_ms": 0, "end_ms": 3333}]


def test_plan_keyframe_raises():
    with pytest.raises(ValueError):
        sc.plan_segments(5000, {"strategy": "keyframe"})


# ---- segment_plan_fingerprint（派生层同源锚，硬锁 2）----

def _objs():
    return [
        {"object_id": "v2", "duration_ms": 3000},
        {"object_id": "v1", "duration_ms": 5000},
    ]


def test_plan_fingerprint_order_independent_and_spec_bound():
    spec = {"strategy": "uniform_fps", "fps": 1.0}
    fp = sc.segment_plan_fingerprint(_objs(), spec)
    fp_shuf = sc.segment_plan_fingerprint(list(reversed(_objs())), spec)
    assert fp == fp_shuf and len(fp) == 64
    # 换 spec → 指纹变（展开倍率不同）
    fp2 = sc.segment_plan_fingerprint(_objs(), {"strategy": "uniform_fps", "fps": 2.0})
    assert fp != fp2


def test_plan_fingerprint_changes_with_duration():
    spec = {"strategy": "fixed_interval_ms", "interval_ms": 1000}
    base = sc.segment_plan_fingerprint(_objs(), spec)
    objs2 = _objs()
    objs2[0]["duration_ms"] = 9000  # 内容变 → 计划变
    assert sc.segment_plan_fingerprint(objs2, spec) != base


def test_plan_fingerprint_rejects_keyframe():
    with pytest.raises(ValueError):
        sc.segment_plan_fingerprint(_objs(), {"strategy": "keyframe"})


# ---- compare_derived_semantic（硬锁 3：语义比对，非 byte-exact）----

def test_semantic_count_exact_per_object():
    a = [{"object_id": "x", "boxes": 3}, {"object_id": "y", "boxes": 5}]
    b = [{"object_id": "x", "boxes": 3}, {"object_id": "y", "boxes": 5}]
    assert sc.compare_derived_semantic(a, b, key="boxes", kind="count") == []
    b[1]["boxes"] = 4
    errs = sc.compare_derived_semantic(a, b, key="boxes", kind="count")
    assert any("count mismatch" in e for e in errs)


def test_semantic_scalar_tolerance():
    a = [{"object_id": "x", "snr": 12.0}]
    b = [{"object_id": "x", "snr": 12.3}]
    assert sc.compare_derived_semantic(a, b, key="snr", kind="scalar", tol=0.5) == []
    assert sc.compare_derived_semantic(a, b, key="snr", kind="scalar", tol=0.1) != []


def test_semantic_embedding_cosine():
    a = [{"object_id": "x", "emb": [1.0, 0.0]}]
    b = [{"object_id": "x", "emb": [0.99, 0.01]}]  # 近似同向
    assert sc.compare_derived_semantic(a, b, key="emb", kind="embedding", tol=0.01) == []
    c = [{"object_id": "x", "emb": [0.0, 1.0]}]  # 正交
    assert sc.compare_derived_semantic(a, c, key="emb", kind="embedding", tol=0.01) != []


def test_semantic_id_set_mismatch_flagged():
    a = [{"object_id": "x", "boxes": 1}]
    b = [{"object_id": "y", "boxes": 1}]
    errs = sc.compare_derived_semantic(a, b, key="boxes", kind="count")
    assert any("id set mismatch" in e for e in errs)
