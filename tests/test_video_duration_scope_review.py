"""Mocked boundary regressions only: these are not real-video/performance evidence."""
import json
import math
import subprocess
from pathlib import Path

import pytest

from runner.media_e2e_candidate import _work
from runner.video_source_candidate import plan_source_segments

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("scope,original,processed,low,high,status", [
    ("source", 5, 7, 0, 6, "ok"),
    ("source", 5, 0.25, 1, 6, "ok"),
    ("source", 1, 0.25, 1, 6, "ok"),
    ("source", 6, 7, 1, 6, "ok"),
    ("source", 7, 5, 1, 6, "filtered"),
    ("source", 0.25, 5, 1, 6, "filtered"),
    ("source", 0.999, 1, 1, 6, "filtered"),
    ("source", 6.001, 6, 1, 6, "filtered"),
    ("segment", 5, 7, 1, 6, "filtered"),
    ("segment", 5, 0.25, 1, 6, "filtered"),
    ("segment", 7, 5, 1, 6, "ok"),
    ("segment", 0.25, 5, 1, 6, "ok"),
])
def test_original_and_processed_duration_boundaries(tmp_path, monkeypatch, scope, original, processed, low, high, status):
    task = json.loads((ROOT / "tasks/video_scene_split_etl_v1.json").read_text())
    next(step for step in task["pipeline"] if step["dj_ops"] == "video_duration_filter")["params"] = {"min_duration": low, "max_duration": high}
    prepared, encoded = [], []

    def probe(path):
        duration = original if path == "original.mp4" else processed
        return {"duration_s": duration, "clock_sha256": "original" if path == "original.mp4" else "processed",
                "frame_times_s": [i * 0.05 for i in range(math.ceil(duration / 0.05))]}

    def prepare(path, steps):
        prepared.append(steps[0]["dj_ops"])
        return {"status": "ok", "path": "processed.mp4"}

    def encode(command, **kwargs):
        encoded.append(command)
        Path(command[-1]).write_bytes(b"mocked encoded media")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("runner.video_source_candidate.probe_source_video", probe)
    monkeypatch.setattr("runner.two_layer_video_segments.run_video_object_chain", prepare)
    monkeypatch.setattr("ops.video_ops._find_ffmpeg", lambda: "mock-ffmpeg")
    monkeypatch.setattr("ops.video_ops._detect_scene_times", lambda *a, **k: [])
    monkeypatch.setattr("runner.video_source_candidate.subprocess.run", encode)
    monkeypatch.setattr("runner.two_layer_video_segments._default_probe_ms", lambda path: 1000)
    monkeypatch.setattr("runner.two_layer_video_segments.decode_representative_frame",
                        lambda *a: {"ok": True, "frame_time_ms": 500, "source_pts": 1,
                                    "width": 16, "height": 16, "jpeg_bytes": b"mocked jpeg"})
    result = _work({"source_id": "boundary", "original_source_path": "original.mp4"}, "video",
                   task["pipeline"], str(tmp_path), None, scope)
    assert result["status"] == status, result
    assert result["errors"] == []
    filters = [step for step in result["trace"] if step["op"] == "video_duration_filter"]
    assert len(filters) == 1
    if scope == "source":
        assert filters[0]["coordinate_basis"] == "original_source"
        assert filters[0]["duration_s"] == original
        if status == "filtered":
            assert prepared == encoded == []
            assert result["filtered_reason"] == "source_duration"
        else:
            assert result["segments"] and result["frames"]
            assert len(prepared) == 2
            metadata = next(tmp_path.rglob("source_segments.json"))
            split = json.loads(metadata.read_text())
            assert split["source_duration_s"] == processed
            assert split["original_source_duration_prevalidated"] is True
            assert split["duration_filter_applied_in_split"] is False
    else:
        assert len(prepared) == 2
        assert filters[0]["coordinate_basis"] == "processed_scene"
        if status == "filtered":
            assert result["filtered_reason"] == "scene_duration" and encoded == []
    print(json.dumps({"mocked_logic_only": True, "real_video_run": False, "scope": scope,
                      "original_duration_s": original, "processed_duration_s": processed,
                      "min_s": low, "max_s": high, "status": result["status"],
                      "filter_decisions": len(filters)}))


def test_standalone_source_filter_default_still_checks_its_own_input():
    assert plan_source_segments(7, [], duration_filter_scope="source", max_duration_s=6) == []
    assert plan_source_segments(0.25, [], duration_filter_scope="source", min_duration_s=1, max_duration_s=6) == []
    assert plan_source_segments(7, [], duration_filter_scope="source", max_duration_s=6,
                                original_source_duration_prevalidated=True)


def test_prevalidation_cannot_disable_processed_scene_filtering():
    with pytest.raises(ValueError, match="source scope"):
        plan_source_segments(7, [], duration_filter_scope="segment", max_duration_s=6,
                             original_source_duration_prevalidated=True)
