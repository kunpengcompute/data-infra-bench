"""scripts/bench/_kill_tree.sh 的回归：递归杀进程树，孙进程也要死。

用于 sweep phase-2 超时清理——只杀直接子进程会漏掉 run_perf_suite→ray raylet/gcs/worker。
纯 bash + subprocess，.venv 可跑。
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True


def test_kill_tree_kills_grandchild(tmp_path):
    gc_pidfile = tmp_path / "gc.pid"
    # root(bash) → child(bash) → grandchild(sleep 300)；grandchild 把自己 pid 写盘
    script = f"""
    source scripts/bench/_kill_tree.sh
    bash -c 'bash -c "echo \\$\\$ > {gc_pidfile}; exec sleep 300" & wait' &
    root=$!
    for i in $(seq 30); do [ -s {gc_pidfile} ] && break; sleep 0.2; done
    echo "ROOT=$root"
    kill_tree "$root" TERM; sleep 1; kill_tree "$root" KILL; sleep 1
    kill -0 "$root" 2>/dev/null && echo ROOT_ALIVE || echo ROOT_DEAD
    """
    r = subprocess.run(["bash", "-c", script], cwd=_REPO, capture_output=True, text=True)
    assert "ROOT_DEAD" in r.stdout, r.stdout + r.stderr
    assert gc_pidfile.exists(), "grandchild 未起来，测试无效"
    gc_pid = int(gc_pidfile.read_text().strip())
    # 给内核一点回收时间，确认孙进程(sleep 300)确实被清掉
    for _ in range(20):
        if not _alive(gc_pid):
            break
        time.sleep(0.2)
    assert not _alive(gc_pid), f"孙进程 {gc_pid} 仍存活 → kill_tree 漏杀"
