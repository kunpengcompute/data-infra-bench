"""ffprobe 稳健解析 + video_ops 与 audio_ops 达成 PATH-补丁对等 的单测。

背景：`video_ops._find_ffmpeg` 曾用裸 `which` 依赖 PATH（Ray worker PATH 被清 →
FileNotFoundError），且 ffmpeg/ffprobe 全用裸字符串；ffprobe 在 filter 的
`except Exception: return False` 下会被静默吞成"样本不通过"。本测试锁定收口后：
video 侧的 ffmpeg / ffprobe 与 audio 侧同样能在 PATH 清空时按 sys.executable 兄弟解析。
"""
from __future__ import annotations

import stat
import sys

import ops._ffmpeg_utils as ff
import ops.audio_ops as ao
import ops.video_ops as vo


def _mk_exe(path):
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def test_ffprobe_env_override_wins(tmp_path, monkeypatch):
    exe = _mk_exe(tmp_path / "myffprobe")
    monkeypatch.setenv("VOLC_FFPROBE", exe)
    assert ff.find_ffprobe() == exe


def test_ffprobe_resolves_sibling_without_path(tmp_path, monkeypatch):
    bindir = tmp_path / "envs" / "xarch" / "bin"
    bindir.mkdir(parents=True)
    _mk_exe(bindir / "python")
    ffprobe = _mk_exe(bindir / "ffprobe")
    monkeypatch.delenv("VOLC_FFPROBE", raising=False)
    monkeypatch.setattr(sys, "executable", str(bindir / "python"))
    monkeypatch.setenv("PATH", "")  # Ray worker 场景
    assert ff.find_ffprobe() == ffprobe
    # 经由 video_ops / audio_ops 的封装也应解析到同一路径
    assert vo._find_ffprobe() == ffprobe
    assert ao._find_ffprobe() == ffprobe


def test_video_find_ffmpeg_reaches_parity(tmp_path, monkeypatch):
    """核心回归：video_ops._find_ffmpeg 不再依赖 PATH，能按解释器兄弟解析。"""
    bindir = tmp_path / "envs" / "xarch" / "bin"
    bindir.mkdir(parents=True)
    _mk_exe(bindir / "python")
    ffmpeg = _mk_exe(bindir / "ffmpeg")
    monkeypatch.delenv("VOLC_FFMPEG", raising=False)
    monkeypatch.setattr(sys, "executable", str(bindir / "python"))
    monkeypatch.setenv("PATH", "")
    assert vo._find_ffmpeg() == ffmpeg
    # 与 audio 侧同源，两者应给出一致结果
    assert vo._find_ffmpeg() == ao._find_ffmpeg()
