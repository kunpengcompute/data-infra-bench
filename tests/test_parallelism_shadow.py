"""并行度 shadow 集成回归:记录推荐 vs 实际,永不抛(P2 第一步)。"""
from __future__ import annotations

from runner.parallelism_shadow import parallelism_shadow


def test_shadow_records_recommendation_and_actual():
    task = {"input": {"rows": 32000},
            "pipeline": [{"dj_ops": "clean_html_mapper", "category": "mapper"},
                         {"dj_ops": "document_deduplicator", "category": "deduplicator"}]}
    s = parallelism_shadow(task, {"ray_num_cpus": 16, "into_partitions": 16}, "daft_ray", "x86_64")
    assert s["mode"] == "shadow_observe_only"
    assert s["recommended"]["value"] == 1 and s["recommended"]["rule_id"] == "barrier_n1_v1"  # barrier→N=1
    assert s["actual"]["into_partitions"] == 16  # 实际用值原样记录,未被改动
    assert "未改变执行参数" in s["note"]


def test_shadow_unknown_rows_observe_only():
    task = {"input": {}, "pipeline": [{"dj_ops": "clean_html_mapper", "category": "mapper"}]}
    s = parallelism_shadow(task, {"ray_num_cpus": 8}, "daft_ray", None)
    assert s["mode"] == "shadow_observe_only"  # into_partitions draft → system_default,但仍观测


def test_shadow_two_layer_audio_segments():
    # 两层 audio:段级 fanout → media_fanout_audio_v1(segments,upp=200,peak=64);cpu=192 → peak 封顶
    task = {"input": {}, "pipeline": [{"dj_ops": "audio_ffmpeg_wrapped_mapper", "category": "mapper"}]}
    s = parallelism_shadow(task, {"ray_num_cpus": 192}, "daft_ray", "x86_64",
                           fanout={"unit": "segments", "units": 6412, "actual_partitions": 64})
    r = s["recommended"]
    assert r["axis"] == "fanout_partitions" and r["rule_id"] == "media_fanout_audio_v1"
    assert r["value"] == 33 and r["data_unit"] == "segments"   # ceil(6412/200)=33（< cpu192、< peak64）
    assert s["actual"]["fanout_partitions"] == 64


def test_shadow_two_layer_scene_objects_peak_capped():
    # 两层 scene(physical_segments,objects)→ media_fanout_video_segments_v1(upp=16,peak=64);大对象数→peak 封顶
    task = {"input": {}, "pipeline": [{"dj_ops": "video_extract_frames_mapper", "category": "mapper"}]}
    s = parallelism_shadow(task, {"ray_num_cpus": 320}, "daft_ray", "aarch64",
                           fanout={"unit": "objects", "units": 2000, "workload_kind": "physical_segments",
                                   "actual_partitions": 64})
    r = s["recommended"]
    assert r["rule_id"] == "media_fanout_video_segments_v1"
    assert r["value"] == 64 and r["cpu_budget"] == 320   # ceil(2000/16)=125 → peak_n_cap=64（scope=null 不排 320 核）
    assert s["actual"]["fanout_partitions"] == 64


def test_shadow_two_layer_keyframe_draft_no_active_rule():
    # keyframe_frames 无 active 规则(draft)→ 观测记 system_default,不臆造 derived
    task = {"input": {}, "pipeline": [{"dj_ops": "video_extract_frames_mapper", "category": "mapper"}]}
    s = parallelism_shadow(task, {"ray_num_cpus": 320}, "daft_ray", "aarch64",
                           fanout={"unit": "objects", "units": 1000, "workload_kind": "keyframe_frames",
                                   "actual_partitions": 1})
    assert s["recommended"]["source"] == "system_default"


def test_shadow_never_raises():
    # task=None / 非法 engine / 缺 profile 都不能抛(吞成 shadow_error)
    assert parallelism_shadow(None, None, "bogus", None)["mode"] == "shadow_error"
    assert parallelism_shadow({}, {}, "daft_ray", None)["mode"] in ("shadow_observe_only", "shadow_error")
