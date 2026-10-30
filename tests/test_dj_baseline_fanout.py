"""⑤ dj_baseline_fanout 单测：plannable 走确定性计划（纯，无 ffmpeg）；
keyframe 路径 monkeypatch ffmpeg 抽帧、只验目录数帧 + 记录字段对齐。CLI --help 冒烟。
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from runner.dj_baseline_fanout import dj_fanout_counts

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_plannable_matches_deterministic_plan():
    """fixed_count=3：DJ 侧计数就是计划段数，逐 parent = 3，不触发 ffmpeg。"""
    rows = [{"object_id": "a", "duration_s": 5.0}, {"object_id": "b", "duration_s": 9.0}]
    counts, dt, records = dj_fanout_counts(rows, {"strategy": "fixed_count", "count": 3})
    assert counts == {"a": 3, "b": 3}
    assert dt >= 0.0
    assert {r["engine"] for r in records} == {"dj"}
    assert all(set(r) >= {"parent_id", "derived_count", "spec_fingerprint", "engine"} for r in records)


def test_keyframe_counts_frames_in_dir(monkeypatch):
    """keyframe：monkeypatch dj_video_extract_frames 造帧目录，验证数帧 + parent_id 映射。"""
    made = {}

    def _fake_extract(path, *, frame_sampling_method="all_keyframes", **_kw):
        d = tempfile.mkdtemp(prefix="fake_kf_")
        n = 7 if "v0" in path else 4
        for i in range(n):
            open(os.path.join(d, f"keyframe_{i:03d}.jpg"), "w").close()
        made[path] = n
        return d

    monkeypatch.setattr("ops.video_ops.dj_video_extract_frames", _fake_extract, raising=True)
    rows = [
        {"object_id": "p0", "file_path": "/de/v0.mp4"},
        {"object_id": "p1", "file_path": "/de/v1.mp4"},
    ]
    counts, _dt, records = dj_fanout_counts(rows, {"strategy": "keyframe"})
    assert counts == {"p0": 7, "p1": 4}
    assert {r["parent_id"]: r["derived_count"] for r in records} == {"p0": 7, "p1": 4}


def test_keyframe_missing_path_is_zero(monkeypatch):
    monkeypatch.setattr("ops.video_ops.dj_video_extract_frames",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该被调用")),
                        raising=True)
    counts, _dt, _rec = dj_fanout_counts([{"object_id": "x", "file_path": None}],
                                         {"strategy": "keyframe"})
    assert counts == {"x": 0}


def test_ensure_durations_ffprobes_only_missing(monkeypatch):
    """plannable 时长补全：已有 duration 的跳过，缺的走 ffprobe；--no-ffprobe 缺则 loud fail。"""
    import importlib
    mod = importlib.import_module("scripts.pipelines.compare_fanout_engines")

    calls = []

    def _fake_probe(path):
        calls.append(path)
        return 4.0

    monkeypatch.setattr("ops.audio_ops._ffprobe_duration", _fake_probe, raising=True)
    rows = [
        {"object_id": "a", "file_path": "/de/a.mp4"},              # 缺 → ffprobe
        {"object_id": "b", "file_path": "/de/b.mp4", "duration_s": 3.0},  # 有 → 跳过
    ]
    filled = mod.ensure_durations_for_plannable(rows, use_ffprobe=True)
    assert filled == 1
    assert calls == ["/de/a.mp4"]
    assert rows[0]["duration_s"] == 4.0

    import pytest
    with pytest.raises(KeyError):
        mod.ensure_durations_for_plannable([{"object_id": "x", "file_path": "/de/x.mp4"}],
                                           use_ffprobe=False)


def test_dj_audio_fanout_physical_uses_same_plan(monkeypatch):
    """DJ audio 物理 fanout：同一 plan 逐段切片，counts=plan 段数（monkeypatch ffmpeg 切片）。"""
    from runner import dj_baseline_fanout as djb

    def _fake_slice(src, start, end, out):
        return {"segment_path": out, "segment_bytes": 100,
                "segment_duration_ms": end - start, "segment_sha256": "x"}

    monkeypatch.setattr("runner.two_layer_audio.ffmpeg_slice_segment", _fake_slice, raising=True)
    survivors = [{"object_id": "a", "file_path": "/de/a.flac"}]
    monkeypatch.setattr("runner.two_layer_audio._ffprobe_duration_ms", lambda p: 2500, raising=True)
    spec = {"strategy": "fixed_interval_ms", "interval_ms": 1000}
    counts, dt, rows = djb.dj_audio_fanout_physical(survivors, spec, "/tmp/seg_dj")
    assert counts == {"a": 3}  # ceil(2.5)
    assert len(rows) == 3 and all(r["segment_bytes"] == 100 for r in rows)


def test_compare_cli_help():
    r = subprocess.run([sys.executable, "scripts/pipelines/compare_fanout_engines.py", "--help"],
                       cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "parent_id" in (r.stdout + r.stderr).lower() or "usage" in r.stdout.lower()
