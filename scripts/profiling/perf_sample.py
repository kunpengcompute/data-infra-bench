#!/usr/bin/env python3
"""相6 负载采集器：在跑 benchmark 命令时采进程树 CPU% / RSS，判它到底 CPU-bound 与否、
实际用了几个核。ARM 无 perf 时用 psutil 替代。

CPU-bound 的算子才对 CPU 架构敏感(NEON↔AVX/BLAS);若某算子墙钟长却只跑满 1 核(GIL/单线程)
或 CPU% 很低(IO/解码 stall),那它的 ARM/x86 差距未必反映算力差。配合 run_perf_rounds 的
逐算子墙钟,能区分"算子慢是因为算力差 还是 因为没并行/在等 IO"。

用法(包住任意命令):
    python3 scripts/profiling/perf_sample.py --out prof.json --threads 4 -- \
        python3 runner/run_perf_rounds.py --task tasks/pipeline_text_fineweb_minhash_lsh_v1.json --engine daft_ray \
            --out_dir $OUT --cluster_profile '{"ray_num_cpus":4,"dj_np":4}' --rounds 3

输出 prof.json:duration / cpu_pct(mean,peak) / cores_busy(=cpu_pct/100) / rss_peak_mb /
cpu_bound(mean cores_busy ≥ 0.8×threads)。透传子进程退出码。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time


def summarize(samples: list[dict], threads: int) -> dict:
    """纯统计:采样点 [{cpu_pct,rss_mb}] → CPU/内存摘要 + 是否 CPU-bound。"""
    if not samples:
        return {"n_samples": 0, "cpu_bound": False}
    cpu = [s["cpu_pct"] for s in samples]
    rss = [s["rss_mb"] for s in samples]
    n = len(cpu)
    mean_cpu = sum(cpu) / n
    peak_cpu = max(cpu)
    mean_cores = mean_cpu / 100.0
    return {
        "n_samples": n,
        "cpu_pct_mean": round(mean_cpu, 1),
        "cpu_pct_peak": round(peak_cpu, 1),
        "cores_busy_mean": round(mean_cores, 2),
        "cores_busy_peak": round(peak_cpu / 100.0, 2),
        "rss_mb_mean": round(sum(rss) / n, 1),
        "rss_mb_peak": round(max(rss), 1),
        "threads_lock": threads,
        # 平均跑满 ≥80% 锁定核数 → CPU-bound(架构敏感);否则受 GIL/单线程/IO 限制
        "cpu_bound": mean_cores >= 0.8 * threads,
    }


def _tree_cpu_rss(proc_psutil) -> tuple[float, float]:
    """进程树(自身+所有后代)瞬时 CPU% 之和 与 RSS 之和(MB)。"""
    import psutil
    procs = [proc_psutil]
    try:
        procs += proc_psutil.children(recursive=True)
    except Exception:
        pass
    cpu = 0.0
    rss = 0.0
    for p in procs:
        try:
            cpu += p.cpu_percent(interval=None)  # 自上次调用以来的占用(需先 prime)
            rss += p.memory_info().rss / 1e6
        except Exception:
            continue
    return cpu, rss


def main() -> None:
    ap = argparse.ArgumentParser(description="相6 CPU%/RSS 采集器")
    ap.add_argument("--out", required=True, help="摘要 JSON 输出路径")
    ap.add_argument("--interval", type=float, default=0.25, help="采样间隔秒(默认0.25)")
    ap.add_argument("--threads", type=int, default=4, help="锁定线程数(判 cpu_bound 用)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- 后接被采集命令")
    args = ap.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("需在 -- 后给出被采集命令")

    try:
        import psutil
    except ImportError:
        sys.exit("perf_sample 需 psutil:pip install psutil")

    t0 = time.time()
    child = subprocess.Popen(cmd)
    root = psutil.Process(child.pid)
    root.cpu_percent(interval=None)  # prime:首次返回 0,后续才是真占用
    samples: list[dict] = []
    while child.poll() is None:
        time.sleep(args.interval)
        cpu, rss = _tree_cpu_rss(root)
        samples.append({"cpu_pct": cpu, "rss_mb": rss})
    rc = child.wait()

    summary = summarize(samples, args.threads)
    summary["duration_s"] = round(time.time() - t0, 3)
    summary["cmd"] = cmd
    summary["returncode"] = rc
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[perf-sample] cpu_bound={summary.get('cpu_bound')} "
          f"cores_busy_mean={summary.get('cores_busy_mean')}/{args.threads} "
          f"cpu_peak={summary.get('cpu_pct_peak')}% rss_peak={summary.get('rss_mb_peak')}MB "
          f"dur={summary['duration_s']}s -> {args.out}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
