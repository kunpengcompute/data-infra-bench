"""build_two_layer 端到端脚本的轻量单测（不依赖 daft/lance/ffprobe）。

- 脚本方式运行必须能 import runner/（回归 sys.path parents[2]）。
- ensure_durations：对象已有 duration 时不触发 ffprobe（纯逻辑边界）。
Lance 读写 / ffprobe / 真抽帧是 I/O 边界，不在此验证。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_runs_as_script_can_import_runner():
    """python scripts/data/build_two_layer.py --help 必须成功（触发 runner 顶层 import，无需 daft）。"""
    r = subprocess.run(
        [sys.executable, "scripts/data/build_two_layer.py", "--help"],
        cwd=_REPO_ROOT, capture_output=True, text=True,
    )
    assert r.returncode == 0, f"script import failed:\n{r.stderr}"
    assert "two-layer" in (r.stdout + r.stderr).lower() or "usage" in r.stdout.lower()


def test_ensure_durations_passthrough_when_present(monkeypatch):
    """对象已带 duration_s/duration_ms 时，ensure_durations 不调用 ffprobe。"""
    import importlib
    bt = importlib.import_module("scripts.data.build_two_layer")

    called = {"n": 0}

    def _boom(_path):  # 若被调用即失败
        called["n"] += 1
        raise AssertionError("不该调用 ffprobe")

    monkeypatch.setattr("ops.audio_ops._ffprobe_duration", _boom, raising=True)
    rows = [{"object_id": "a", "duration_s": 3.0}, {"object_id": "b", "duration_ms": 1000}]
    bt.ensure_durations(rows)  # 不应抛、不应调 ffprobe
    assert called["n"] == 0


def test_ensure_durations_no_ffprobe_flag_loud_fails():
    """缺时长 + --no-ffprobe → loud fail（不静默）。"""
    import importlib
    bt = importlib.import_module("scripts.data.build_two_layer")
    try:
        bt.ensure_durations([{"object_id": "x", "file_path": "/de/x.mp4"}], use_ffprobe=False)
        assert False, "应当 loud fail"
    except KeyError:
        pass
