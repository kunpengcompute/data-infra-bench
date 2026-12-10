"""ffprobe 稳健解析 + video_ops 与 audio_ops 达成 PATH-补丁对等 的单测。

背景：`video_ops._find_ffmpeg` 曾用裸 `which` 依赖 PATH（Ray worker PATH 被清 →
FileNotFoundError），且 ffmpeg/ffprobe 全用裸字符串；ffprobe 在 filter 的
`except Exception: return False` 下会被静默吞成"样本不通过"。本测试锁定收口后：
video 侧的 ffmpeg / ffprobe 与 audio 侧同样能在 PATH 清空时按 sys.executable 兄弟解析。
"""
from __future__ import annotations

import os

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


def test_scene_detection_survives_non_utf8_metadata(tmp_path):
    """视频元数据里有 GBK 标题，场景检测按 UTF-8 严格解码 ffmpeg 输出时报错，整批中断。
    输出解码改为替换非法字节后，结果与无元数据的同一视频相同。"""
    import subprocess

    import pytest
    try:
        ffmpeg = vo._find_ffmpeg()
    except Exception:
        pytest.skip("ffmpeg not available")

    def make(path, metadata: bytes | None):
        cmd = [ffmpeg.encode(), b"-v", b"error", b"-y", b"-f", b"lavfi", b"-i",
               b"testsrc=duration=2:size=160x120:rate=10"]
        cmd += [b"-metadata", b"title=" + metadata] if metadata else []
        r = subprocess.run(cmd + [b"-c:v", b"libx264", str(path).encode()], capture_output=True)
        if r.returncode:
            pytest.skip("ffmpeg cannot encode the test clip")
        return str(path)
    plain = make(tmp_path / "plain.mp4", None)
    gbk = make(tmp_path / "gbk.mp4", "中文标题".encode("gbk"))
    assert vo._detect_scene_times(gbk, 0.3) == vo._detect_scene_times(plain, 0.3)


def _mk_exe(path):
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def test_env_override_wins(tmp_path, monkeypatch):
    exe = _mk_exe(tmp_path / "myffmpeg")
    monkeypatch.setenv("VOLC_FFMPEG", exe)
    assert ao._find_ffmpeg() == exe


def test_resolves_sibling_of_interpreter_without_path(tmp_path, monkeypatch):
    # 模拟 conda env：sys.executable 同级放 ffmpeg；PATH 清空（Ray worker 场景）
    bindir = tmp_path / "envs" / "xarch" / "bin"
    bindir.mkdir(parents=True)
    _mk_exe(bindir / "python")
    ffmpeg = _mk_exe(bindir / "ffmpeg")
    monkeypatch.delenv("VOLC_FFMPEG", raising=False)
    monkeypatch.setattr(ao.sys, "executable", str(bindir / "python"))
    monkeypatch.setenv("PATH", "")  # PATH 被清，仍要能解析
    assert ao._find_ffmpeg() == ffmpeg


def test_falls_back_to_path(tmp_path, monkeypatch):
    # 解释器同级无 ffmpeg → 退回 PATH 查找
    envbin = tmp_path / "envbin"
    envbin.mkdir()
    _mk_exe(envbin / "python")
    pathdir = tmp_path / "pathdir"
    pathdir.mkdir()
    ffmpeg = _mk_exe(pathdir / "ffmpeg")
    monkeypatch.delenv("VOLC_FFMPEG", raising=False)
    monkeypatch.setattr(ao.sys, "executable", str(envbin / "python"))
    monkeypatch.setenv("PATH", str(pathdir))
    assert ao._find_ffmpeg() == ffmpeg


def test_last_resort_bare_name(tmp_path, monkeypatch):
    envbin = tmp_path / "b"
    envbin.mkdir()
    _mk_exe(envbin / "python")
    monkeypatch.delenv("VOLC_FFMPEG", raising=False)
    monkeypatch.setattr(ao.sys, "executable", str(envbin / "python"))
    monkeypatch.setenv("PATH", "")
    # 屏蔽本机真实系统 ffmpeg（/usr/bin 等），模拟彻底找不到
    real_isfile = ao.os.path.isfile
    monkeypatch.setattr(ao.os.path, "isfile",
                        lambda p: False if str(p).startswith("/usr") else real_isfile(p))
    # 什么都找不到 → 裸名兜底（交给 subprocess loud fail）
    assert ao._find_ffmpeg() == "ffmpeg"
