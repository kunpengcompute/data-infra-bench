import subprocess

import pytest

from runner.video_source_candidate import plan_source_segments, split_source_video


def test_600_second_filter_scope_is_explicit_and_scene_boundaries_are_preserved():
    assert plan_source_segments(1200, [400, 800], duration_filter_scope="source") == []
    rows = plan_source_segments(1200, [400, 800], duration_filter_scope="segment")
    assert len(rows) == 300
    assert rows[100]["source_start_ms"] == 400000
    with pytest.raises(ValueError):
        plan_source_segments(12, [float("nan")])
    assert plan_source_segments(601, [], duration_filter_scope="segment") == []


def test_real_source_timeline_survives_physical_split(tmp_path):
    from ops.video_ops import _find_ffmpeg

    source = tmp_path / "source.mp4"
    subprocess.run([_find_ffmpeg(), "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=32x32:rate=10:duration=1.2", "-c:v", "libx264", "-threads", "1", str(source)],
                   check=True, capture_output=True)
    result = split_source_video(str(source), tmp_path / "segments", threshold=1.0, segment_time_s=0.4)
    assert len(result["segments"]) == 3
    assert [r["source_first_frame"] for r in result["segments"]] == [0, 4, 8]
    assert [r["source_start_ms"] for r in result["segments"]] == [0, 400, 800]
    assert result["segments"][-1]["source_end_ms"] == pytest.approx(1200)


def test_strict_scene_detection_does_not_turn_decode_error_into_no_scene(monkeypatch):
    from ops import video_ops

    monkeypatch.setattr(video_ops, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(video_ops.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, stderr="bad video"))
    assert video_ops._detect_scene_times("bad", 0.3) == []  # existing baseline unchanged
    with pytest.raises(RuntimeError, match="bad video"):
        video_ops._detect_scene_times("bad", 0.3, strict=True)
