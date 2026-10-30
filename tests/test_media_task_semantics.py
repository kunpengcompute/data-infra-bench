"""核心媒体 task 的跨引擎语义与资源预算回归。"""
from __future__ import annotations

import json
from pathlib import Path

from runner.parallelism_shadow import parallelism_shadow


_ROOT = Path(__file__).resolve().parents[1]


def _task(name: str) -> dict:
    return json.loads((_ROOT / "tasks" / f"{name}.json").read_text())


def test_core_media_tasks_declare_equal_partition_budgets():
    expected = {
        "audio_asr_prep_canonical": 16,
        "video_scene_split_etl": 16,
        "video_clip_etl_canonical": 16,
        "pipeline_video_full_min": 4,
    }
    for name, n in expected.items():
        override = _task(name)["engine_overrides"]
        assert override["ray_num_cpus"] == override["dj_np"] == override["into_partitions"] == n


def test_core_media_filters_avoid_dj_ignored_output_options():
    audio = _task("audio_asr_prep_canonical")["pipeline"][0]["params"]
    assert audio == {
        "filter_name": "aformat",
        "filter_kwargs": {"sample_rates": 16000, "channel_layouts": "mono"},
    }
    for name in ("video_scene_split_etl", "video_clip_etl_canonical", "pipeline_video_full_min"):
        assert _task(name)["pipeline"][0]["params"] == {"filter_name": "null", "filter_kwargs": {}}


def test_single_layer_media_routes_to_active_object_partition_policy():
    task = _task("video_clip_etl_canonical")
    shadow = parallelism_shadow(task, task["engine_overrides"], "daft_ray", "x86_64")
    rec = shadow["recommended"]
    assert rec["axis"] == "into_partitions"
    assert rec["rule_id"] == "object_partitions_media_v1"
    assert rec["value"] == 16


def test_every_wrapped_ffmpeg_step_is_runnable_by_dj():
    """DJ 对 filter_kwargs=None 抛 TypeError（skip_op_error 下整条样本被丢）、global_args 被当成
    尾随参数忽略、未知参数原样进 DJ 构造函数：所有 task 都不得出现这三种写法。"""
    allowed = {"filter_name", "filter_kwargs", "capture_stderr", "overwrite_output", "save_dir"}
    for path in sorted((_ROOT / "tasks").glob("*.json")):
        for step in json.loads(path.read_text()).get("pipeline") or []:
            if step.get("dj_ops") not in ("video_ffmpeg_wrapped_mapper", "audio_ffmpeg_wrapped_mapper"):
                continue
            params = step.get("params") or {}
            where = f"{path.name}:{step['dj_ops']}"
            assert not params.get("global_args"), where
            assert set(params) <= allowed, (where, sorted(set(params) - allowed))
            if params.get("filter_name") is not None:
                assert isinstance(params.get("filter_kwargs"), dict), where


def test_stand_ins_reject_missing_filter_kwargs_like_dj():
    import pytest

    from ops.audio_ops import dj_audio_ffmpeg_wrapped
    from ops.video_ops import dj_video_ffmpeg_wrapped

    for fn, name in ((dj_video_ffmpeg_wrapped, "null"), (dj_audio_ffmpeg_wrapped, "anull")):
        with pytest.raises(ValueError, match="filter_kwargs"):
            fn("/nonexistent/in.media", filter_name=name)
