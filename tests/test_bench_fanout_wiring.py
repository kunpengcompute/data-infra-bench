"""两层 video fanout 真并行旋钮贯通回归(P-4 修假扫描,2026-07-22)。

设计 诊断:此前 bench_two_layer.py 的 video 分支**不传** fanout/ray 参数 → 改 F 对视频
执行计划无效(假扫描)。这里锁两点:
1. argv 贯通(纯逻辑,.venv 可跑):video 分支现在把 --use-ray/--fanout-partitions/--ray-num-cpus
   传给 compare_fanout_engines.py;
2. daft_fanout 记 requested/actual 分区(daft 门控)。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.bench.bench_two_layer import _round_cmd


def _args(**kw):
    base = dict(modality="video", task="tasks/video_vectorize_cpu.json",
                objects_lance="fixtures/x.lance", spec='{"strategy":"keyframe"}',
                use_ray=False, fanout_partitions=None, ray_num_cpus=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_video_branch_threads_parallel_flags():
    cmd = _round_cmd(_args(use_ray=True, fanout_partitions=8, ray_num_cpus=16),
                     "j.json", "seg.lance", "seg_dir", "dj.jsonl")
    assert "compare_fanout_engines.py" in " ".join(cmd)
    assert "--use-ray" in cmd
    assert "--fanout-partitions" in cmd and "8" in cmd
    assert "--ray-num-cpus" in cmd and "16" in cmd


def test_video_branch_native_has_no_ray_flag():
    cmd = _round_cmd(_args(use_ray=False), "j.json", "seg.lance", "seg_dir", "dj.jsonl")
    assert "--use-ray" not in cmd  # 未请求并行 → 不假分区


def test_daft_fanout_records_partitions_plannable(tmp_path):
    """Daft 的 runner 每个进程只能设置一次；全量 pytest 中更早的用例已用 native runner 跑过 Daft，
    在同进程里再 set_runner_ray 必然报 "Cannot set runner more than once"。故在独立子进程里执行。"""
    pytest.importorskip("daft")
    pytest.importorskip("lance")
    repo = Path(__file__).resolve().parents[1]
    script = textwrap.dedent(f"""
        import json
        import daft
        daft.set_runner_ray(address="local")
        from runner.two_layer_pipeline import daft_fanout
        obj = [{{"file_path": "a.mp4", "object_id": "p1", "duration_ms": 3000}}]
        _, _, p = daft_fanout(obj, {{"strategy": "fixed_interval_ms", "interval_ms": 1000}},
                              {str(tmp_path / "seg.lance")!r}, fanout_partitions=4, use_ray=True)
        print("RESULT=" + json.dumps(p))
    """)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(repo), os.environ.get("PYTHONPATH")]))}
    proc = subprocess.run([sys.executable, "-c", script], cwd=repo, env=env, capture_output=True, text=True,
                          timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    line = next(x for x in proc.stdout.splitlines() if x.startswith("RESULT="))
    p = json.loads(line[len("RESULT="):])
    # plannable 路径不抽帧→不分区，requested/actual 诚实为 1、parallel=False
    assert p["fanout_partitions_requested"] == 1
    assert p["fanout_partitions_actual"] == 1
    assert p["parallel"] is False
    assert p["n_objects"] == 1 and p["runner"] == "ray"
