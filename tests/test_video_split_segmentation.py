"""video 切分算子真跑（ffmpeg）——回归 fanout 1:1 退化 bug（dev 端到端复现并修复）。

旧 bug（两处叠加，dev 已复现 12s clip → 仅 1 段）：
- `dj_video_split_by_scene` 用 `select=gt(scene,thr)+eq(n,0)` 当**帧过滤器** → 把整段视频塌成 ~2 帧退化视频；
- `dj_video_split_by_duration` 用 `-c copy` → segment muxer 只能在既有关键帧切，转码默认 GOP≈10s 只 1 段。
修后按场景时间戳 / 定长边界 `force_key_frames` 重编码切 → 真多段。需 ffmpeg/ffprobe，缺则 skip。
"""
from __future__ import annotations

import shutil
import subprocess

import pytest

from ops.video_ops import (
    dj_video_split_by_duration,
    dj_video_split_by_scene,
    expand_media_dir,
)
from runner.two_layer_video_segments import physical_segment_object

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="需要 ffmpeg/ffprobe 真跑切分",
)


def _lavfi(path, src: str, dur: int) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         f"{src}=size=160x120:rate=25", "-t", str(dur),
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "250", str(path)],
        check=True)


def _clip_12s_one_scenecut(tmp_path) -> str:
    """12s 视频，6s 处一个真实场景切换（testsrc→mandelbrot 拼接）。"""
    p1, p2, clip = tmp_path / "p1.mp4", tmp_path / "p2.mp4", tmp_path / "clip.mp4"
    _lavfi(p1, "testsrc", 6)
    _lavfi(p2, "mandelbrot", 6)
    lst = tmp_path / "list.txt"
    lst.write_text(f"file '{p1}'\nfile '{p2}'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-c", "copy", str(clip)], check=True)
    return str(clip)


def _probe_dur(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True)
    return float(out.stdout.strip() or 0.0)


def test_duration_split_produces_three_segments(tmp_path):
    # 12s clip, segment_time=4 → 恰 3 段（旧 -c copy 稀疏关键帧只 1 段）。force_key_frames 定长切分是确定性的。
    clip = tmp_path / "c.mp4"
    _lavfi(clip, "testsrc", 12)
    out = dj_video_split_by_duration(str(clip), segment_time=4.0)
    assert len(expand_media_dir(out)) == 3


def test_scene_split_not_degenerate(tmp_path):
    # 场景切分产物必须是**完整时长视频**（sum≈输入），非旧实现塌成的 ~2 帧退化短片。
    clip = _clip_12s_one_scenecut(tmp_path)
    out = dj_video_split_by_scene(clip, threshold=0.3)
    files = expand_media_dir(out)
    assert files, "scene split 应产出至少一段"
    total = sum(_probe_dur(f) for f in files)
    assert total >= 10.0, f"scene 产物总时长 {total:.2f}s 过短（疑似退化帧过滤，应 ~12s）"


def test_physical_segment_object_no_longer_1to1(tmp_path):
    # 端到端回归 fanout 1:1：12s clip 无论场景检测是否命中，按 4s 定长细切必 ≥3 段（旧实现仅 1）。
    clip = _clip_12s_one_scenecut(tmp_path)
    spec = {"strategy": "scene_duration_split", "scene_threshold": 0.3, "segment_time_s": 4.0}
    rows = physical_segment_object({"object_id": "c1", "file_path": clip}, spec)
    assert len(rows) >= 3, f"12s clip 只切出 {len(rows)} 段（1:1 退化 bug 复发）"
    assert all(r["segment_bytes"] > 0 for r in rows), "每段须有真实非空物理产物"
    assert [r["segment_index"] for r in rows] == list(range(len(rows)))
    assert rows[0]["start_ms"] == 0 and rows[-1]["end_ms"] > rows[0]["end_ms"]
