"""target_14 路由矩阵回归(设计裁定 2026-07-25 点4):14 条逐条断言 layer/主轴/workload_kind/rule_id/source。

验证**适用域正确**(不只 source=derived):
- 已标定结构 → derived + 对应 rule_id;
- 未标定结构(keyframe draft / generic_row 无规则)→ system_default + warning,不伪装 derived/optimal。
"""
from __future__ import annotations

import json
from pathlib import Path

from runner.parallelism_policy import (
    Axis, DataSize, DecisionSource, Engine, Source, Unit, WorkloadKind,
    classify_axis, load_parallelism_policy, pipeline_spec_from_steps, resolve_parallelism,
)

_REPO = Path(__file__).resolve().parents[1]
POLICY = load_parallelism_policy()

# 每条:期望 (two_layer, workload_kind, unit, source, rule_id 前缀)。
# 两层的 kind 由 runner 声明(clip/vectorize/full=keyframe_frames;scene/audio=physical_segments)。
# rule_id 前缀:into 规则按 arch 分(_x86_v1/_arm_v1),用前缀匹配。
_EXPECT = {
    # 单层 barrier → N=1
    "pipeline_text_fineweb_full_min":   (False, "barrier",           Unit.ROWS,     "derived",        "barrier_n1_v1"),
    "text_corpus_minhash_dedup":        (False, "barrier",           Unit.ROWS,     "derived",        "barrier_n1_v1"),
    "image_coco_audit":                 (False, "barrier",           Unit.ROWS,     "derived",        "barrier_n1_v1"),
    "pipeline_image_full_min":          (False, "barrier",           Unit.ROWS,     "derived",        "barrier_n1_v1"),
    "text_anti_join_test":              (False, "barrier",           Unit.ROWS,     "derived",        "barrier_n1_v1"),
    # 单层 vector_emit → into 标定
    "pipeline_text_vectorize_full_min": (False, "vector_emit",       Unit.ROWS,     "derived",        "into_partitions_cpu_bound_"),
    # 单层 generic_row → 未标定 → system_default(诚实,不套 vectorize 常数)
    "image_laion_clean_canonical":      (False, "generic_row",       Unit.ROWS,     "system_default", "system_default"),
    "pipeline_ad_nuscenes_min":         (False, "generic_row",       Unit.ROWS,     "system_default", "system_default"),
    "pipeline_pdf_full_min":            (False, "generic_row",       Unit.ROWS,     "system_default", "system_default"),
    # 两层 physical_segments → 已标定
    "audio_asr_prep_canonical":         (True,  "physical_segments", Unit.SEGMENTS, "derived",        "media_fanout_audio_v1"),
    "video_scene_split_etl":            (True,  "physical_segments", Unit.OBJECTS,  "derived",        "media_fanout_video_segments_v1"),
    # 两层 keyframe_frames → draft(无 keyframe scale 证据)→ system_default,不臆造
    "video_clip_etl_canonical":         (True,  "keyframe_frames",   Unit.OBJECTS,  "system_default", "system_default"),
    "video_vectorize_cpu":              (True,  "keyframe_frames",   Unit.OBJECTS,  "system_default", "system_default"),
    "pipeline_video_full_min":          (True,  "keyframe_frames",   Unit.OBJECTS,  "system_default", "system_default"),
}


def _t14():
    return json.loads((_REPO / "configs/pipelines/formal_pipelines.json").read_text())["groups"]["target_14"]["tasks"]


def test_target_14_all_have_expectation():
    # 计划口径 14 条与本测试期望表一一对应(防遗漏/漂移)
    assert set(_t14()) == set(_EXPECT), (set(_t14()) ^ set(_EXPECT))


def test_target_14_routing_matrix():
    for pid in _t14():
        two, kind_s, unit, src_s, rule_pref = _EXPECT[pid]
        steps = json.loads((_REPO / f"tasks/{pid}.json").read_text()).get("pipeline") or []
        wk = WorkloadKind(kind_s) if two else None   # 两层由 caller 声明;单层由 classify 定
        spec = pipeline_spec_from_steps(steps, is_two_layer=two)
        # 单层:断言结构分类 kind 与期望一致(适用域的根)
        if not two:
            assert classify_axis(spec, Engine.DAFT_RAY).workload_kind.value == kind_s, f"{pid} kind"
        dec = resolve_parallelism(spec, DataSize(unit, 32000, Source.MANIFEST), 64, POLICY,
                                  arch="x86_64", workload_kind=wk)
        exp_axis = Axis.FANOUT_PARTITIONS if two else Axis.INTO_PARTITIONS
        assert dec.axis is exp_axis, f"{pid} axis={dec.axis}"
        assert dec.source is DecisionSource(src_s), f"{pid} source={dec.source.value} 期望 {src_s}"
        if src_s == "derived":
            assert dec.rule_id.startswith(rule_pref), f"{pid} rule={dec.rule_id} 期望前缀 {rule_pref}"
        else:
            # 未标定结构必须带 warning,禁止无声伪装
            assert dec.warnings, f"{pid} system_default 却无 warning"


def test_target_14_calibrated_vs_fallback_counts():
    # 诚实统计:8 条已标定(derived:5 barrier + 1 vector_emit + 2 physical_segments)/
    # 6 条诚实回退(system_default:3 generic_row + 3 keyframe_frames)——防止把回退说成 optimal。
    derived = [p for p, e in _EXPECT.items() if e[3] == "derived"]
    fallback = [p for p, e in _EXPECT.items() if e[3] == "system_default"]
    assert len(derived) == 8 and len(fallback) == 6, (derived, fallback)
