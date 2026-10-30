"""_find_ffmpeg 稳健解析单测（Ray worker PATH 被清时仍能定位 conda 环境 ffmpeg）。"""
from __future__ import annotations

import os
import stat

import pytest

import ops.audio_ops as ao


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
