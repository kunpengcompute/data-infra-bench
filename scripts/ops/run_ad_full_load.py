#!/usr/bin/env python3
"""AD 四条 pipeline 按核存比打满负载各跑一次，只看能否跑通和负载是否上去，不报正式性能。

顺序：AD-02 入湖 → AD-01 难例挖掘（J 全帧）→ AD-03 GOP dataloader（B1、B2）
      → AD-04 联合（S1 难例挖掘 J 关闭 → S2 冻结请求 → S3 B1、B2、SEQ）。
全部走 Ray；不含媒体引擎 E 路线。每步后判 golden，并记录整机 CPU、内存峰值、Ray worker 数和 OOM 信号。
dataloader 把全部 batch 放进一个查询：默认每 batch 一个查询，每次都要冷启动全部 UDF 进程，核数一大就压不上负载。
因此这里的每批 p50 / p90 没有意义，只看总墙钟。

用法（仓库根目录）：
  VOLC_DE_BENCH_ROOT=... python scripts/ops/run_ad_full_load.py --tier s10 --nusc-root <nuScenes 根> --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from runner.ray_profile import (PROFILE_ENV, TEMP_DIR_ENV, active_budget, load_status, pinned_cpus,  # noqa: E402
                                profile_parallelism, read_host)

OOM_LOG = re.compile(r"OutOfMemory|ObjectStoreFull|out of memory|running low on memory|Cannot allocate memory"
                     r"|Worker unexpectedly exits|SIGKILL", re.I)
OOM_DMESG = "Out of memory: Killed process"


def _cpu_times(cpus: list[int] | None = None) -> tuple[int, int]:
    names = {f"cpu{c}" for c in cpus} if cpus else {"cpu"}
    busy = total = 0
    with open("/proc/stat", encoding="ascii") as f:
        for line in f:
            fields = line.split()
            if fields[0] in names:
                v = [int(x) for x in fields[1:]]
                busy += sum(v) - v[3] - v[4]    # 除 idle、iowait 外都算忙
                total += sum(v)
    return busy, total


def _mem_used_gb() -> float:
    m: dict[str, int] = {}
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            k, _, v = line.partition(":")
            m[k] = int(v.split()[0])
    return (m["MemTotal"] - m["MemAvailable"]) / 1024 ** 2


def _ray_workers() -> int:
    n = 0
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                n += f.read(5) == b"ray::"
        except OSError:
            pass
    return n


class Monitor(threading.Thread):
    """CPU 同时按整机和分配核统计，内存为相对启动前的增量。

    绑核时直接读这些核的占比；未绑核时按整机占比折算到分配的核数。
    """

    def __init__(self, cpus: list[int] | None = None, scale: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.halt = threading.Event()
        self.base_mem = _mem_used_gb()
        self.cpus, self.scale = cpus, scale
        self.start_cpu = _cpu_times()
        self.start_alloc = _cpu_times(cpus)
        self.t0 = time.time()
        self.peak_cpu = self.peak_mem = 0.0
        self.peak_workers = 0

    def run(self) -> None:
        prev = _cpu_times()
        while not self.halt.wait(2.0):
            now = _cpu_times()
            if now[1] > prev[1]:
                self.peak_cpu = max(self.peak_cpu, 100.0 * (now[0] - prev[0]) / (now[1] - prev[1]))
            prev = now
            self.peak_mem = max(self.peak_mem, _mem_used_gb() - self.base_mem)
            self.peak_workers = max(self.peak_workers, _ray_workers())

    def finish(self) -> dict[str, float]:
        self.halt.set()
        self.join()
        end = _cpu_times()
        total = end[1] - self.start_cpu[1]
        end_alloc = _cpu_times(self.cpus)
        alloc_total = end_alloc[1] - self.start_alloc[1]
        alloc_mean = 100.0 * (end_alloc[0] - self.start_alloc[0]) / alloc_total if alloc_total else 0.0
        return {"wall_s": round(time.time() - self.t0, 1),
                "cpu_mean_pct": round(100.0 * (end[0] - self.start_cpu[0]) / total, 1) if total else 0.0,
                "cpu_peak_pct": round(self.peak_cpu, 1),
                "alloc_cpu_mean_pct": round(alloc_mean if self.cpus else min(100.0, alloc_mean * self.scale), 1),
                "mem_peak_gb": round(self.peak_mem, 1),
                "ray_workers_peak": self.peak_workers}


def _dmesg_oom() -> int | None:
    r = subprocess.run(["dmesg"], capture_output=True, text=True, errors="replace")
    return r.stdout.count(OOM_DMESG) if r.returncode == 0 else None


class Runner:
    def __init__(self, out: Path, env: dict[str, str], dry_run: bool, cpus: list[int] | None, scale: float) -> None:
        self.out, self.env, self.dry_run = out, env, dry_run
        self.cpus, self.scale = cpus, scale
        self.rows: list[dict] = []
        self.summary: dict = {}

    def step(self, name: str, cmd: list[str], env: dict[str, str] | None = None) -> int:
        log = self.out / f"{name}.log"
        if self.dry_run:
            print(f"[{name}] " + " ".join(cmd))
            return 0
        oom_before = _dmesg_oom()
        mon = Monitor(self.cpus, self.scale)
        mon.start()
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run(cmd, cwd=REPO, env={**self.env, **(env or {})}, stdout=f, stderr=subprocess.STDOUT).returncode
        row = {"step": name, "rc": rc, **mon.finish()}
        oom_after = _dmesg_oom()
        row["oom_killed"] = None if oom_before is None or oom_after is None else oom_after - oom_before
        hits = OOM_LOG.findall(log.read_text(encoding="utf-8", errors="replace"))
        row["oom_log_hits"] = len(hits)
        self.rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        self.save()
        return rc

    def save(self) -> None:
        # 每步落盘：中途被杀也留得下已完成步骤的负载数据
        (self.out / "full_load_summary.json").write_text(
            json.dumps({**self.summary, "rows": self.rows}, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default="s10")
    ap.add_argument("--tables-dir", default=None, help="默认 $VOLC_DE_BENCH_ROOT/fixtures/nusc_tables/v1.0-mini")
    ap.add_argument("--nusc-root", default=os.environ.get("VOLC_NUSC_ROOT"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--profile", default="cross_arch", help="configs/ray_profile.json 中的档位：cross_arch 或 machine_max")
    ap.add_argument("--ray-temp-dir", default=None, help="Ray 临时与溢写目录，放数据盘；默认 $VOLC_DE_BENCH_ROOT/ray_tmp")
    ap.add_argument("--stride", type=int, default=1, help="dataloader 候选 batch 抽样间隔；1 = 全部")
    ap.add_argument("--steps", default="ingest,hardcase,dataloader,joint")
    ap.add_argument("--dry-run", action="store_true", help="只打印预算和命令，不执行")
    args = ap.parse_args()

    root = os.environ.get("VOLC_DE_BENCH_ROOT")
    if not root:
        ap.error("先 export VOLC_DE_BENCH_ROOT")
    if not args.nusc_root:
        ap.error("给 --nusc-root 或 export VOLC_NUSC_ROOT")
    tables = args.tables_dir or f"{root}/fixtures/nusc_tables/v1.0-mini"
    out = Path(args.out or f"{root}/bench-results/ad_full_load_{os.uname().nodename}_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)

    host = read_host()
    os.environ[PROFILE_ENV] = args.profile
    budget = active_budget()
    n = budget["ray_cpus"]
    if n is None:
        ap.error(f"档位 {args.profile} 不固定资源，不能用于满载运行")
    cpus = pinned_cpus(budget)
    print(json.dumps({"host": host, "budget": budget, "out": str(out)}, ensure_ascii=False, indent=1), flush=True)

    # Ray 会在临时目录下建 session_<时间>_<pid>/sockets/plasma_store，整条路径不能超过 107 字节
    ray_tmp = args.ray_temp_dir or os.environ.get("VOLC_RAY_TEMP_DIR") or f"{root}/ray_tmp"
    if len(ray_tmp) > 42:
        ap.error(f"--ray-temp-dir 不能超过 42 字节：{ray_tmp}")
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("VOLC_UDF_")}, TEMP_DIR_ENV: ray_tmp}
    env.update({"VOLC_NUSC_ROOT": args.nusc_root, "VOLC_HC_IMAGE_SCOPE": "all"})
    if not args.dry_run:
        os.makedirs(ray_tmp, exist_ok=True)
        with open(out / "effective_config.log", "w", encoding="utf-8") as f:
            subprocess.run([args.py, "scripts/ops/show_bench_config.py", "--profile", args.profile,
                            "--json-out", str(out / "effective_config.json")],
                           cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
    parallelism = profile_parallelism()
    partitions, udf_actors = parallelism.get("ad_partitions", n), parallelism.get("udf_actors_total", n)
    ray = ["--use-ray", "--ray-num-cpus", str(n), "--partitions", str(partitions)]
    dl = ray + ["--udf-concurrency", str(udf_actors), "--batches-per-query", "1000000"]
    py = args.py
    run = Runner(out, env, args.dry_run, cpus, host["logical"] / n)
    run.summary = {"host": host, "budget": budget, "pinned_cpus": cpus, "tier": args.tier}
    steps = set(args.steps.split(","))
    failed = False

    def golden(name: str, pipeline: str, result: Path) -> None:
        nonlocal failed
        rc = run.step(f"{name}_golden", [py, "scripts/validation/check_golden_acceptance.py", "--core-set", "deep_extension",
                                         "--pipeline-id", pipeline, "--result-json", str(result)])
        failed = failed or rc != 0

    def must(name: str, cmd: list[str], env_extra: dict[str, str] | None = None) -> bool:
        nonlocal failed
        rc = run.step(name, cmd, env_extra)
        failed = failed or rc != 0
        return rc == 0

    ingest = out / "ingest"
    ingest_result = out / "ingest_result.json"
    if "ingest" in steps:
        if must("ad02_ingest", [py, "scripts/pipelines/run_ad_video_ingest.py", "--tier", args.tier, "--tables-dir", tables,
                                *ray, "--cache-state", "warm", "--out-dir", str(ingest),
                                "--result-json", str(ingest_result), "--metrics-json", str(out / "ingest_metrics.json")]):
            golden("ad02_ingest", "pipeline_ad_video_rosbag_ingest", ingest_result)

    if "hardcase" in steps:
        r = out / "hardcase_result.json"
        if must("ad01_hardcase", [py, "scripts/pipelines/run_ad_hardcase.py", "--tier", args.tier, "--tables-dir", tables,
                                  "--nusc-root", args.nusc_root, *ray, "--verify-workers", str(n), "--cache-state", "warm",
                                  "--out-dir", str(out / "hardcase"), "--result-json", str(r),
                                  "--metrics-json", str(out / "hardcase_metrics.json")]):
            golden("ad01_hardcase", "pipeline_ad_hardcase_nuscenes", r)

    frames_args = ["--frames-uri", str(ingest / "ad_video_frames.lance"), "--streams-uri", str(ingest / "ad_video_streams.lance"),
                   "--ingest-result", str(ingest_result)]
    if "dataloader" in steps:
        r = out / "dataloader_result.json"
        if must("ad03_dataloader", [py, "scripts/pipelines/run_ad_video_gop_dataloader.py", *frames_args, "--shape", "r1",
                                    "--paths", "b1,b2", "--batch-limit", "0", "--batch-stride", str(args.stride), *dl,
                                    "--out-dir", str(out / "dataloader"), "--result-json", str(r),
                                    "--metrics-json", str(out / "dataloader_metrics.json")]):
            golden("ad03_dataloader", "pipeline_ad_video_gop_dataloader", r)

    if "joint" in steps:
        s1 = out / "joint_s1_result.json"
        s2 = out / "joint_s2"
        r = out / "joint_s3_result.json"
        if must("ad04_s1_hardcase", [py, "scripts/pipelines/run_ad_hardcase.py", "--tier", args.tier, "--tables-dir", tables,
                                     "--nusc-root", args.nusc_root, *ray, "--verify-workers", str(n), "--cache-state", "warm",
                                     "--out-dir", str(out / "joint_s1"), "--result-json", str(s1),
                                     "--metrics-json", str(out / "joint_s1_metrics.json")], {"VOLC_HC_IMAGE_SCOPE": "none"}) \
           and must("ad04_s2_freeze", [py, "scripts/pipelines/build_ad_hardcase_video_requests.py", "--hardcase-result", str(s1),
                                       "--ingest-result", str(ingest_result), "--tables-dir", tables, "--out-dir", str(s2)]) \
           and must("ad04_s3_dataloader", [py, "scripts/pipelines/run_ad_video_gop_dataloader.py", *frames_args,
                                           "--request-file", str(s2 / "ad_hcv_requests.jsonl"), "--paths", "b1,b2,seq", *dl,
                                           "--out-dir", str(out / "joint_s3"), "--result-json", str(r),
                                           "--metrics-json", str(out / "joint_s3_metrics.json")]):
            golden("ad04_s3_dataloader", "pipeline_ad_video_gop_dataloader", r)

    if args.dry_run:
        return 0
    print("================ 汇总（负载按整机 CPU 考核，内存为相对启动前的增量）")
    print(f"档位 {args.profile}：Ray {n} 核{'（绑定独立物理核）' if cpus else ''}，总内存 {budget['total_gb']} GB（worker {budget['memory_gb']} GB，object store {budget['object_store_gb']} GB）；"
          f"整机负载目标：{str(budget['load_target_pct']) + '%' if budget['load_target_pct'] is not None else '不考核'}")
    for row in run.rows:
        if row["step"].endswith("_golden"):
            print(f"{row['step']:<28} rc={row['rc']}")
            continue
        flag = "  负载" + load_status(budget, host["logical"], row["cpu_mean_pct"])
        print(f"{row['step']:<28} rc={row['rc']} {row['wall_s']:>8.1f}s  整机 CPU {row['cpu_mean_pct']:>5.1f}% 峰值 {row['cpu_peak_pct']:>5.1f}%  分配核 CPU {row['alloc_cpu_mean_pct']:>5.1f}%"
              f"  内存 {row['mem_peak_gb']:>7.1f} GB  worker {row['ray_workers_peak']:>4}  OOM 杀进程 {row['oom_killed']} 日志命中 {row['oom_log_hits']}{flag}")
    run.save()
    print(f"结果：{out}/full_load_summary.json；日志在同目录")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
