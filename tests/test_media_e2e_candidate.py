import json
import sys
from pathlib import Path

import pytest

from runner.media_e2e_candidate import validate_candidate_pipeline

ROOT = Path(__file__).resolve().parents[1]


def pipeline(modality):
    task = "video_scene_split_etl_v1" if modality == "video" else "audio_asr_prep_canonical_v1"
    return json.loads((ROOT / f"tasks/{task}.json").read_text())["pipeline"]


def test_video_candidate_requires_explicit_filter_scope_and_preserves_stage_order():
    with pytest.raises(ValueError, match="scope"):
        validate_candidate_pipeline("video", pipeline("video"))
    changed = pipeline("video")
    changed[2], changed[4] = changed[4], changed[2]  # 先按时长切再按场景切：打乱了切分顺序
    with pytest.raises(ValueError, match="chain"):
        validate_candidate_pipeline("video", changed, duration_filter_scope="segment")
    # v1 把时长过滤声明在对象层、场景切分之前（与默认执行器一致），候选按名取步骤，两种顺序都接受
    filter_first = pipeline("video")
    filter_first[2], filter_first[3] = filter_first[3], filter_first[2]
    for scope in ("segment", "source"):
        validate_candidate_pipeline("video", pipeline("video"), duration_filter_scope=scope)
        validate_candidate_pipeline("video", filter_first, duration_filter_scope=scope)


@pytest.mark.parametrize("extra", [["--candidate-executor", "local"],
                                   ["--candidate-mode", "source-v1"],
                                   ["--candidate-mode", "source-v1", "--candidate-duration-filter-scope", "segment",
                                    "--seg-spec", "{}"],
                                   ["--candidate-mode", "source-v1", "--candidate-duration-filter-scope", "segment",
                                    "--candidate-executor", "local", "--use-ray"],
                                   ["--candidate-mode", "source-v1", "--candidate-duration-filter-scope", "segment",
                                    "--fanout-partitions", "1"],
                                   ["--candidate-mode", "source-v1", "--candidate-duration-filter-scope", "segment",
                                    "--object-partitions", "0"]])
def test_video_cli_rejects_ambiguous_options_before_execution_or_input(tmp_path, monkeypatch, extra):
    from scripts.pipelines import run_two_layer_video_segments as cli
    monkeypatch.setattr(sys, "argv", ["video", "--task", "tasks/video_scene_split_etl_v1.json",
                                      "--segments-out", str(tmp_path / "out"), *extra])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("extra", [["--candidate-executor", "local"],
                                   ["--candidate-mode", "observed-v1"],
                                   ["--candidate-mode", "observed-v1", "--skip-dj", "--dry-run-plan"],
                                   ["--candidate-mode", "observed-v1", "--skip-dj", "--candidate-executor", "local", "--use-ray"],
                                   ["--candidate-mode", "observed-v1", "--skip-dj", "--fanout-partitions", "1"],
                                   ["--candidate-mode", "observed-v1", "--skip-dj", "--spec", '{"strategy":"fixed_count","count":1}']])
def test_audio_cli_rejects_ambiguous_options_before_execution_or_input(tmp_path, monkeypatch, extra):
    from scripts.pipelines import run_two_layer_audio as cli
    monkeypatch.setattr(sys, "argv", ["audio", "--task", "tasks/audio_asr_prep_canonical_v1.json",
                                      "--segments-out", str(tmp_path / "out"), "--seg-dir", str(tmp_path / "segments"), *extra])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_existing_baseline_object_filters_are_not_replaced(monkeypatch):
    from registry import resolve_filter_fn
    from ops import audio_ops
    from runner.two_layer_video_segments import partition_video_segment_pipeline

    monkeypatch.setattr(audio_ops.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad input")))
    monkeypatch.setattr(audio_ops, "_find_ffmpeg", lambda: "ffmpeg")
    assert resolve_filter_fn("audio_nmf_snr_filter", None)("bad") is False
    layers = partition_video_segment_pipeline(pipeline("video"))
    assert "video_duration_filter" in [s["dj_ops"] for s in layers.object_steps]


def test_candidate_snr_decode_error_is_failed_not_filtered(tmp_path, monkeypatch):
    from runner.media_e2e_candidate import _work

    monkeypatch.setattr("ops.audio_ops._ffprobe_duration", lambda path: 1.0)
    monkeypatch.setattr("registry.resolve_mapper_fn", lambda *a, **k: lambda path: path)

    def broken(*args, **kwargs):
        raise RuntimeError("astats decode failed")

    monkeypatch.setattr("runner.media_quality_candidate.observe_audio", broken)
    result = _work({"source_id": "bad", "original_source_path": "bad.wav"}, "audio", pipeline("audio"),
                   str(tmp_path), {"strategy": "whole"}, None)
    assert result["status"] == "failed"
    assert result["errors"][0]["stage"] == "audio_nmf_snr_filter"
    assert "astats decode failed" in result["errors"][0]["detail"]


def test_video_candidate_source_filter_is_not_silently_applied_to_scene_mode(tmp_path, monkeypatch):
    from runner.media_e2e_candidate import _work

    monkeypatch.setattr("runner.video_source_candidate.probe_source_video",
                        lambda path: {"duration_s": 601, "clock_sha256": "clock"})
    calls = []

    def prepare(path, steps):
        calls.append(steps[0]["dj_ops"])
        return {"status": "ok", "path": path}

    monkeypatch.setattr("runner.two_layer_video_segments.run_video_object_chain", prepare)
    monkeypatch.setattr("runner.video_source_candidate.split_source_video",
                        lambda *a, **k: {"timing_s": {}, "clock_sha256": "clock", "source_duration_s": 601,
                                         "segments": [], "scene_times_s": [], "physical_scene_files": []})
    item = {"source_id": "source", "original_source_path": "source.mp4"}
    source = _work(item, "video", pipeline("video"), str(tmp_path / "source"), None, "source")
    assert source["status"] == "filtered" and calls == []
    scene = _work(item, "video", pipeline("video"), str(tmp_path / "scene"), None, "segment")
    assert scene["status"] == "filtered"
    assert calls == ["video_ffmpeg_wrapped_mapper", "video_resize_resolution_mapper"]


def test_environment_setup_refuses_existing_path_and_insecure_source(tmp_path):
    import os
    import subprocess

    command = ["bash", str(ROOT / "scripts/env/prepare_text_candidate_env.sh")]
    env = {**os.environ, "BASE_PYTHON": "/not/a/python"}
    result = subprocess.run([*command, str(tmp_path)], capture_output=True, text=True, env=env)
    assert result.returncode == 2 and "existing candidate environment" in result.stderr
    fresh = tmp_path / "fresh"
    env["CANDIDATE_INDEX_URL"] = "http://untrusted.invalid/simple"
    result = subprocess.run([*command, str(fresh)], capture_output=True, text=True, env=env)
    assert result.returncode == 2 and "HTTPS" in result.stderr and not fresh.exists()


def test_missing_path_is_an_explicit_input_failure_and_zero_is_a_valid_id(tmp_path):
    from runner.media_e2e_candidate import _source_id, _work

    assert _source_id({"object_id": 0}) == "0"
    result = _work({"source_id": "missing", "original_source_path": None}, "audio", pipeline("audio"),
                   str(tmp_path), {"strategy": "whole"}, None)
    assert result["status"] == "failed" and result["errors"][0]["detail"] == "missing source media path"
