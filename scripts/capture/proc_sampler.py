#!/usr/bin/env python3
"""
进程树采样器(benchmark L1 真实峰值 + L2 系统负载的便携来源)。

为什么要它:getrusage 只看 SELF+已 wait 的 CHILDREN,看不到 Ray worker / DJ fork /
ffmpeg 这些独立进程 → 峰值 RSS 和 CPU 时间被严重低估。本采样器围绕被测命令的**整棵
进程树**(root + 所有后代)定时采样,记真实峰值 RSS、全树 CPU,顺带系统级 USE 概览。
配合 result JSON 的 op_boundaries(每算子执行窗口),可把曲线按算子切片做 RSS/CPU 辅助归因。

两种用法:
    # launch 模式(推荐:采样器拉起命令,能拿 returncode):
    python scripts/capture/proc_sampler.py --out-dir DIR --interval 0.2 -- python runner/run_perf_suite.py ...
    # attach 模式(sidecar:附到已有 PID,采到它退出):
    python scripts/capture/proc_sampler.py --out-dir DIR --pid 12345

产出 DIR/samples.jsonl(每行一采样点)+ DIR/summary.json(峰值/累计汇总)。
需 psutil(缺则报错并给安装提示,不静默跳过)。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _require_psutil():
    try:
        import psutil
        return psutil
    except Exception:
        sys.stderr.write("[proc_sampler] 需要 psutil:pip install psutil\n")
        sys.exit(2)


def _tree_procs(psutil, root_pid: int) -> list:
    """root + 所有后代的 psutil.Process 列表(进程消失则跳过)。"""
    try:
        root = psutil.Process(root_pid)
    except psutil.Error:
        return []
    procs = [root]
    try:
        procs += root.children(recursive=True)
    except psutil.Error:
        pass
    return procs


def _sample(psutil, root_pid: int, prev_cpu: dict[int, float], seen_cpu: dict[int, tuple[float, float]],
            interval: float) -> dict[str, Any]:
    """采一帧:全树 RSS 求和、CPU%(由 cpu_times 增量算)、系统级概览。"""
    rss = 0
    nproc = 0
    cur_cpu_total = 0.0
    cpu_delta = 0.0
    for p in _tree_procs(psutil, root_pid):
        try:
            with p.oneshot():
                rss += p.memory_info().rss
                ct = p.cpu_times()
                u, s = ct.user, ct.system
            nproc += 1
            seen_cpu[p.pid] = (u, s)          # 记最新值,死掉的进程也保留其最后 CPU
            tot = u + s
            cur_cpu_total += tot
            prev = prev_cpu.get(p.pid)
            if prev is not None:
                cpu_delta += max(tot - prev, 0.0)
            prev_cpu[p.pid] = tot
        except psutil.Error:
            continue
    vm = psutil.virtual_memory()
    try:
        load1 = os.getloadavg()[0]
    except OSError:
        load1 = None
    return {
        "t": round(time.time(), 3),
        "tree_nproc": nproc,
        "tree_rss_mb": round(rss / 1024**2, 1),
        "tree_cpu_pct": round(cpu_delta / interval * 100, 1) if interval > 0 else None,
        "sys_cpu_pct": psutil.cpu_percent(interval=None),
        "sys_mem_used_mb": round((vm.total - vm.available) / 1024**2, 1),
        "load1": round(load1, 2) if load1 is not None else None,
    }


def run(out_dir: str, interval: float, root_pid: int, proc: subprocess.Popen | None) -> int:
    psutil = _require_psutil()
    os.makedirs(out_dir, exist_ok=True)
    samples_path = Path(out_dir) / "samples.jsonl"
    summary_path = Path(out_dir) / "summary.json"

    prev_cpu: dict[int, float] = {}
    seen_cpu: dict[int, tuple[float, float]] = {}
    peak_rss = 0.0
    peak_nproc = 0
    cpu_pcts: list[float] = []
    peak_sys_mem = 0.0
    t_start = time.time()
    psutil.cpu_percent(interval=None)  # 预热(首次返回 0)

    def alive() -> bool:
        if proc is not None:
            return proc.poll() is None
        return psutil.pid_exists(root_pid)

    with open(samples_path, "w", encoding="utf-8") as sf:
        while alive():
            time.sleep(interval)
            row = _sample(psutil, root_pid, prev_cpu, seen_cpu, interval)
            row["dt"] = round(row["t"] - t_start, 3)
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")
            sf.flush()
            peak_rss = max(peak_rss, row["tree_rss_mb"])
            peak_nproc = max(peak_nproc, row["tree_nproc"])
            peak_sys_mem = max(peak_sys_mem, row["sys_mem_used_mb"])
            if row["tree_cpu_pct"] is not None:
                cpu_pcts.append(row["tree_cpu_pct"])

    returncode = proc.wait() if proc is not None else None
    user_s = round(sum(u for u, _ in seen_cpu.values()), 3)
    sys_s = round(sum(s for _, s in seen_cpu.values()), 3)
    summary = {
        "command": None,  # bench_capture 会在外层 metadata 记完整命令
        "root_pid": root_pid,
        "returncode": returncode,
        "duration_s": round(time.time() - t_start, 3),
        "interval_s": interval,
        "n_samples": len(cpu_pcts),
        "peak_tree_rss_mb": round(peak_rss, 1),
        "peak_tree_nproc": peak_nproc,
        "tree_cpu_time_s": {"user": user_s, "sys": sys_s, "total": round(user_s + sys_s, 3)},
        "mean_tree_cpu_pct": round(sum(cpu_pcts) / len(cpu_pcts), 1) if cpu_pcts else None,
        "peak_sys_mem_used_mb": round(peak_sys_mem, 1),
        "samples_path": str(samples_path),
        "note": "tree_cpu_time 含 root 全后代(Ray worker/DJ fork/ffmpeg);峰值 RSS 为全树同帧求和。"
                "采样间隔限制下可能漏极短尖峰。按 op_boundaries 时间窗切 samples 可做每算子辅助归因。",
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return returncode or 0


def main() -> None:
    ap = argparse.ArgumentParser(description="进程树采样器(峰值 RSS/全树 CPU + 系统 USE 概览)")
    ap.add_argument("--out-dir", required=True, help="输出 samples.jsonl + summary.json 的目录")
    ap.add_argument("--interval", type=float, default=0.2, help="采样间隔秒(默认0.2)")
    ap.add_argument("--pid", type=int, default=None, help="attach 模式:附到已有 PID 采到它退出")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="launch 模式:-- 后接被测命令")
    args = ap.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if cmd:
        proc = subprocess.Popen(cmd)
        sys.exit(run(args.out_dir, args.interval, proc.pid, proc))
    elif args.pid:
        sys.exit(run(args.out_dir, args.interval, args.pid, None))
    else:
        ap.error("需 --pid <PID>(attach)或 -- <命令>(launch)二选一")


if __name__ == "__main__":
    main()
