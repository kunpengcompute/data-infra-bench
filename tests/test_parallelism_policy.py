"""并行度策略 resolver 回归(设计裁定 2026-07-22 review §8 矩阵 + 决策表)。

纯逻辑,.venv 可跑。验三条评审底线:确定性、可解释、随规模缩放不退化成隐藏常数。
"""
from __future__ import annotations

import pytest

from runner.parallelism_policy import (
    Axis, DataSize, DecisionSource, DerivationRule, Engine, Invariants, OperatorSpec,
    ParallelismOverride, ParallelismPolicy, PipelineSpec, ResourceShape, RuleStatus, Scope,
    Source, StageKind, Unit,
    classify_axis, load_parallelism_policy, pipeline_spec_from_steps, resolve_parallelism,
)

POLICY = load_parallelism_policy()  # 加载真实 configs/parallelism_policy.json（含 schema 校验）


def _op(dj, cat, shape=(), vec=False):
    return OperatorSpec(dj, cat, ResourceShape(tuple(shape)), vec)


BARRIER = PipelineSpec((_op("clean_html_mapper", "mapper", ("cpu",)),
                        _op("document_deduplicator", "deduplicator")))
VECTORIZE = PipelineSpec((_op("whitespace_normalization_mapper", "mapper", ("cpu",)),
                          _op("bge_vectorize_mapper", "mapper", ("cpu",), vec=True)))
PURE_FILTER = PipelineSpec((_op("image_shape_filter", "filter"), _op("image_size_filter", "filter")))
AUDIO_2L = PipelineSpec((_op("audio_transcode_mapper", "mapper", ("cpu", "io")),), is_two_layer=True)


# ── 决策表 ──
def test_barrier_forces_n1_regardless_of_size_cpu():
    for rows, cpu in [(32000, 16), (10_000_000, 384), (1, 1)]:
        d = resolve_parallelism(BARRIER, DataSize(Unit.ROWS, rows, Source.MANIFEST), cpu, POLICY)
        assert d.value == 1 and d.source is DecisionSource.DERIVED
        assert d.rule_id == "barrier_n1_v1" and "barrier_n1_v1" in d.recommendations_applied


def test_into_partitions_uncalibrated_falls_back_system_default():
    # vectorize 结构 → primary into_partitions;into 规则是 draft → 系统默认 + warning(不假造 N)
    d = resolve_parallelism(VECTORIZE, DataSize(Unit.ROWS, 32000, Source.MANIFEST), 16, POLICY)
    assert d.axis is Axis.INTO_PARTITIONS and d.source is DecisionSource.SYSTEM_DEFAULT
    assert d.value is None and "no_active_rule" in d.warnings


def test_media_audio_segments_derived_and_scales():
    # two-layer + segments 单位 → media_fanout_audio_v1(active,设计裁定 2026-07-24):
    # ceil(segs/200) 封顶 min(cpu, peak_n_cap=64)
    def R(segs, cpu):
        return resolve_parallelism(AUDIO_2L, DataSize(Unit.SEGMENTS, segs, Source.MANIFEST), cpu, POLICY)
    def N(segs, cpu):
        return R(segs, cpu).value
    assert R(6412, 64).rule_id == "media_fanout_audio_v1"
    assert N(0, 16) == 1            # ceil(0/200)=0 → min 1
    assert N(200, 16) == 1
    assert N(400, 16) == 2         # ceil(400/200)=2
    assert N(6412, 16) == 16       # ceil(6412/200)=33 → cpu 封顶 16
    assert N(6412, 64) == 33       # ceil(6412/200)=33（< cpu64、< peak64）
    assert N(20000, 64) == 64      # ceil(20000/200)=100 → peak_n_cap=64 封顶
    assert N(400, 4) == 2          # cpu_budget 未压过 → 仍 2


def test_media_scene_split_objects_derived_and_peak_capped():
    # physical_segments + objects → media_fanout_video_segments_v1(scene,active,证据归位):
    # ceil(objs/16) 封顶 min(cpu, peak_n_cap=64)
    from runner.parallelism_policy import WorkloadKind
    def R(objs, cpu):
        return resolve_parallelism(AUDIO_2L, DataSize(Unit.OBJECTS, objs, Source.MANIFEST), cpu, POLICY,
                                   workload_kind=WorkloadKind.PHYSICAL_SEGMENTS)
    assert R(1000, 64).rule_id == "media_fanout_video_segments_v1"
    assert R(16, 16).value == 1              # ceil(16/16)=1
    assert R(1000, 64).value == 63           # ceil(1000/16)=63（< cpu64、< peak64）
    assert R(1000, 16).value == 16           # cpu 封顶 16
    assert R(2000, 64).value == 64           # ceil(2000/16)=125 → peak_n_cap=64 封顶


def test_media_keyframe_draft_falls_back_no_active_rule():
    # keyframe_frames 无 active 标定规则(media_fanout_video_v1 draft)→ system_default+warning,不臆造
    from runner.parallelism_policy import WorkloadKind
    d = resolve_parallelism(AUDIO_2L, DataSize(Unit.OBJECTS, 1000, Source.MANIFEST), 64, POLICY,
                            workload_kind=WorkloadKind.KEYFRAME_FRAMES)
    assert d.source is DecisionSource.SYSTEM_DEFAULT and "no_active_rule" in d.warnings


def test_media_fanout_unit_with_no_matching_rule_mismatch():
    # frames 单位既非 segments 也非 objects → 无匹配 input_unit 的 active 规则 → unit_mismatch
    d = resolve_parallelism(AUDIO_2L, DataSize(Unit.FRAMES, 500, Source.MANIFEST), 16, POLICY)
    assert d.source is DecisionSource.SYSTEM_DEFAULT and "unit_mismatch" in d.warnings


# ── 缺统计量 / 边界 ──
def test_unknown_size_deterministic_fallback():
    d = resolve_parallelism(AUDIO_2L, DataSize(Unit.SEGMENTS, None, Source.UNKNOWN), 16, POLICY)
    assert d.source is DecisionSource.DERIVED and d.value == POLICY.unknown_size_default
    assert "unknown_data_size" in d.warnings


def test_unknown_size_capped_by_small_cpu():
    d = resolve_parallelism(AUDIO_2L, DataSize(Unit.SEGMENTS, None, Source.UNKNOWN), 2, POLICY)
    assert d.value == 2  # min(unknown_default=4, cpu=2)


# ── override:不变式 vs 建议 ──
def test_override_exceeds_barrier_recommendation_flagged_not_rejected():
    ov = ParallelismOverride(Axis.INTO_PARTITIONS, 16, purpose="sweep")
    d = resolve_parallelism(BARRIER, DataSize(Unit.ROWS, 32000, Source.MANIFEST), 16, POLICY, override=ov)
    assert d.source is DecisionSource.OVERRIDE and d.value == 16
    assert d.exceeds_structural_recommendation and "override_exceeds_barrier_recommendation" in d.warnings


def test_illegal_override_axis_not_applicable_rejected():
    ov = ParallelismOverride(Axis.UDF_CONCURRENCY, 4)  # 纯 filter 无可并发 mapper → 不适用
    with pytest.raises(ValueError, match="不在适用轴集"):
        resolve_parallelism(PURE_FILTER, DataSize(Unit.ROWS, 100, Source.MANIFEST), 16, POLICY, override=ov)


def test_illegal_override_actor_total_cap_rejected():
    ov = ParallelismOverride(Axis.UDF_CONCURRENCY, 20)  # pools=1 × 20 = 20 > cpu 16
    with pytest.raises(ValueError, match="actor 总数不变式"):
        resolve_parallelism(BARRIER, DataSize(Unit.ROWS, 32000, Source.MANIFEST), 16, POLICY, override=ov)


def test_override_fanout_axis_mismatch_on_single_layer_rejected():
    ov = ParallelismOverride(Axis.FANOUT_PARTITIONS, 4)
    with pytest.raises(ValueError, match="不在适用轴集"):
        resolve_parallelism(BARRIER, DataSize(Unit.ROWS, 32000, Source.MANIFEST), 16, POLICY, override=ov)


# ── 确定性 / 可解释 / DataSize 校验 ──
def test_determinism():
    a = resolve_parallelism(AUDIO_2L, DataSize(Unit.SEGMENTS, 240, Source.MANIFEST), 16, POLICY)
    b = resolve_parallelism(AUDIO_2L, DataSize(Unit.SEGMENTS, 240, Source.MANIFEST), 16, POLICY)
    assert a == b


def test_every_decision_is_explainable():
    d = resolve_parallelism(AUDIO_2L, DataSize(Unit.SEGMENTS, 240, Source.MANIFEST), 16, POLICY)
    assert d.reason and d.rule_id and d.inputs and d.constraints


def test_datasize_validation():
    with pytest.raises(ValueError):
        DataSize(Unit.ROWS, -1, Source.MANIFEST)
    with pytest.raises(ValueError):
        DataSize(Unit.ROWS, 5, Source.UNKNOWN)     # unknown 却带 value
    with pytest.raises(ValueError):
        DataSize(Unit.ROWS, None, Source.MANIFEST)  # 非 unknown 却缺 value


def test_classifier_applicable_axes():
    c = classify_axis(VECTORIZE, Engine.DAFT_RAY)
    assert c.axis is Axis.INTO_PARTITIONS and Axis.UDF_CONCURRENCY in c.applicable_axes
    assert classify_axis(PURE_FILTER, Engine.DAFT_RAY).applicable_axes == (Axis.INTO_PARTITIONS,)
    assert classify_axis(AUDIO_2L, Engine.DAFT_RAY).stage_kind is StageKind.TWO_LAYER_FANOUT


# ── P0 加固:scope arch / 歧义拒绝 / active provenance ──
def _policy(rules=(), recs=(), unknown=4):
    return ParallelismPolicy("test", Invariants(1, True), tuple(recs), tuple(rules), unknown)


def _fanout_rule(rid, upp, arch=None):
    return DerivationRule(rid, Axis.FANOUT_PARTITIONS, Unit.SEGMENTS, upp, True, 1, None,
                          RuleStatus.ACTIVE, Scope("daft_ray", arch, None), {})


def test_arch_scoped_rule_not_matched_when_caller_arch_unknown():
    pol = _policy(rules=(_fanout_rule("arm_only", 24, arch="arm64"),))
    ds = DataSize(Unit.SEGMENTS, 240, Source.MANIFEST)
    d_none = resolve_parallelism(AUDIO_2L, ds, 16, pol, arch=None)   # arch 未知 → 不命中 arm 规则
    assert d_none.source is DecisionSource.SYSTEM_DEFAULT and "no_active_rule" in d_none.warnings
    d_arm = resolve_parallelism(AUDIO_2L, ds, 16, pol, arch="arm64")  # arch 匹配 → 推导
    assert d_arm.source is DecisionSource.DERIVED and d_arm.value == 10


def test_ambiguous_active_rules_rejected_no_implicit_priority():
    pol = _policy(rules=(_fanout_rule("a", 24), _fanout_rule("b", 12)))  # 两条 active 同 scope
    d = resolve_parallelism(AUDIO_2L, DataSize(Unit.SEGMENTS, 240, Source.MANIFEST), 16, pol)
    assert d.source is DecisionSource.SYSTEM_DEFAULT and "ambiguous_active_rules" in d.warnings


def test_loader_rejects_active_rule_missing_provenance(tmp_path):
    import json
    doc = {
        "version": "1.0.0", "invariants": {"min_value": 1, "enforce_actor_total_cap": True},
        "unknown_size_default": {"value": 4, "kind": "conservative_bootstrap"},
        "recommendations": [],
        "rules": [{"rule_id": "x", "axis": "fanout_partitions", "input_unit": "segments",
                   "units_per_partition": 24, "cpu_cap": True, "min_value": 1, "peak_n_cap": None,
                   "status": "active", "scope": {"engine": "daft_ray", "arch": None, "cpu_budget_range": None},
                   "evidence": {"basis": "no run/sha"}}],  # active 却缺 run+sha
    }
    fp = tmp_path / "parallelism_policy.json"  # tmp 无 schema 文件 → 跳过 jsonschema,走 provenance 检查
    fp.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="缺 evidence"):
        load_parallelism_policy(fp)


# ── ratify 后:两条 arch-scoped active into_partitions 规则(lock,设计裁定 2026-07-22)──
def _ip(rows, cpu, arch):
    return resolve_parallelism(VECTORIZE, DataSize(Unit.ROWS, rows, Source.MANIFEST), cpu, POLICY, arch=arch)


def test_lock_x86_into_partitions_resolved_n():
    # sweep 实测 ray_cpus=32 → 用 cpu=32;rows_per_partition=1000, peak_n_cap=24
    d = _ip(32000, 32, "x86_64")
    assert d.source is DecisionSource.DERIVED and d.value == 24  # ceil(32000/1000)=32 → cap peak 24
    assert _ip(8000, 32, "x86_64").value == 8                    # ceil(8000/1000)=8


def test_lock_arm_into_partitions_resolved_n():
    assert _ip(32000, 32, "aarch64").value == 16   # ceil(32000/2000)=16 (<peak 22)
    assert _ip(8000, 32, "aarch64").value == 4     # ceil(8000/2000)=4


def test_lock_unknown_arch_system_default():
    for a in (None, "riscv64"):
        d = _ip(32000, 32, a)
        assert d.source is DecisionSource.SYSTEM_DEFAULT and "no_active_rule" in d.warnings


def test_lock_no_scope_ambiguity_per_arch():
    # 给定 arch 只有该 arch 规则命中(另一条 arch scope 不匹配)→ 不产生歧义
    assert "ambiguous_active_rules" not in _ip(32000, 32, "x86_64").warnings
    assert "ambiguous_active_rules" not in _ip(32000, 32, "aarch64").warnings


def test_lock_scene_active_keyframe_draft():
    # 证据归位(设计裁定 2026-07-25):F=64/16 实测自 scene runner → scene 规则 active、keyframe 规则 draft
    from runner.parallelism_policy import WorkloadKind
    dv = resolve_parallelism(AUDIO_2L, DataSize(Unit.OBJECTS, 1000, Source.MANIFEST), 16, POLICY,
                             workload_kind=WorkloadKind.PHYSICAL_SEGMENTS)
    assert dv.source is DecisionSource.DERIVED and dv.rule_id == "media_fanout_video_segments_v1" and dv.value == 16
    active = {r.rule_id for r in POLICY.rules if r.status.value == "active"}
    assert "media_fanout_video_segments_v1" in active and "media_fanout_video_v1" not in active


def test_lock_override_priority_over_active_rule():
    ov = ParallelismOverride(Axis.INTO_PARTITIONS, 8, purpose="sweep")
    d = _ip_override = resolve_parallelism(
        VECTORIZE, DataSize(Unit.ROWS, 32000, Source.MANIFEST), 32, POLICY, arch="x86_64", override=ov)
    assert d.source is DecisionSource.OVERRIDE and d.value == 8  # override 压过推导的 24


# ── 归一化器(registry 集成) ──
def test_pipeline_spec_from_steps_normalizes():
    steps = [{"dj_ops": "clean_html_mapper", "category": "mapper"},
             {"dj_ops": "document_deduplicator", "category": "deduplicator"}]
    spec = pipeline_spec_from_steps(steps)
    assert len(spec.ops) == 2 and spec.ops[1].category == "deduplicator"
    d = resolve_parallelism(spec, DataSize(Unit.ROWS, 32000, Source.MANIFEST), 16, POLICY)
    assert d.value == 1  # 归一化后仍识别 barrier
