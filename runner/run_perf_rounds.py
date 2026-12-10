#!/usr/bin/env python3
"""相4：多轮墙钟统计。包一层 run_perf_suite，跑 预热轮(丢弃) + N 测量轮，
聚合 中位数/p95/stddev/吞吐(rows/s)，输出**兼容 compare_engines** 的结果 JSON
(metrics.elapsed_s = 测量轮中位数) + rounds 明细。

为什么多轮：单轮墙钟受冷启动/缓存/调度抖动影响，不可作正式结论。预热轮排除冷启动，
≥3 测量轮给出中位数 + 方差门(cv>5% 标 high_variance 提示重测)。

用法（正式采数；两机同参；建议外层套 numactl 绑单 NUMA 节点）：
    numactl --cpunodebind=0 --membind=0 \
    python3 runner/run_perf_rounds.py --task tasks/pipeline_text_fineweb_minhash_lsh_v1.json \
        --engine daft_ray --out_dir $ROOT/outputs/perf/$(uname -m) \
        --cluster_profile '{"ray_num_cpus":4,"dj_np":4}' --rounds 3 --warmup 1

跑前务必 `source scripts/ops/perf_lock_preflight.sh --threads 4` 锁好环境。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def aggregate(elapsed: list[float], input_rows: int, *, cv_gate: float = 0.05) -> dict:
    """纯统计：测量轮墙钟列表 → 中位数/均值/p95/stddev/吞吐 + 方差门。"""
    n = len(elapsed)
    s = sorted(elapsed)
    median = statistics.median(s)
    mean = statistics.fmean(s)
    stddev = statistics.pstdev(s) if n > 1 else 0.0
    # p95：n 小时退化为接近 max；用线性插值分位。
    if n == 1:
        p95 = s[0]
    else:
        rank = 0.95 * (n - 1)
        lo = int(rank)
        frac = rank - lo
        p95 = s[lo] + frac * (s[min(lo + 1, n - 1)] - s[lo])
    cv = (stddev / mean) if mean > 0 else 0.0
    return {
        "measured": n,
        "elapsed_raw_s": [round(x, 4) for x in elapsed],
        "median_s": round(median, 4),
        "mean_s": round(mean, 4),
        "p95_s": round(p95, 4),
        "stddev_s": round(stddev, 4),
        "min_s": round(s[0], 4),
        "max_s": round(s[-1], 4),
        "cv": round(cv, 4),
        "high_variance": cv > cv_gate,
        "throughput_rows_per_s": round(input_rows / median, 2) if (median > 0 and input_rows) else None,
    }


def _run_once(task: str, engine: str, profile: str | None, round_dir: str, python: str) -> dict:
    os.makedirs(round_dir, exist_ok=True)
    cmd = [python, os.path.join(REPO_ROOT, "runner", "run_perf_suite.py"),
           "--task", task, "--engine", engine, "--out_dir", round_dir]
    if profile:
        cmd += ["--cluster_profile", profile]
    # 把目标 env 的 bin/lib 前置到 PATH/LD_LIBRARY_PATH(必须在子进程启动前设,dlopen 才认):
    # 系统 libstdc++ 比 conda 旧时,LD 顺序一抖,ffmpeg/torchcodec 的 libav* 加载失败 →
    # 媒体解码间歇性崩。前置 $env/lib 后稳定。
    # PATH 同步前置 $env/bin,确保 Ray worker / DJ 子进程能找到同 env 的 ffmpeg。
    # daft→xarch、dj→xdj 各取各的;ARM 无此偏差,前置无害。
    env = os.environ.copy()
    env_root = os.path.dirname(os.path.dirname(python))
    env_bin = os.path.join(env_root, "bin")
    env_lib = os.path.join(env_root, "lib")
    if os.path.isdir(env_bin):
        env["PATH"] = env_bin + os.pathsep + env.get("PATH", "")
    if os.path.isdir(env_lib):
        env["LD_LIBRARY_PATH"] = env_lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    # 每轮独立目录 → 取该目录里最新的结果 JSON(避开 DJ verbose config 刷屏的 stdout 解析)
    jsons = sorted(glob.glob(os.path.join(round_dir, "*.json")), key=os.path.getmtime)
    if not jsons:
        return {"status": "failed", "error": f"no result json (rc={proc.returncode}): {proc.stderr[-300:]}"}
    doc = json.load(open(jsons[-1], encoding="utf-8"))
    m = doc.get("metrics") or {}
    # 实际生效值（USL 的 N 必须用这个，不是请求值）：into_partitions(N) 请求 N 分区，但上游
    # limit()/Lance fragment 数可能让实际分区 < N；ray_num_cpus 请求 N 核，实际交给 Daft 的
    # 由 cluster_resources() 证明。均由 pipeline_builder 埋在 metrics.api_timings.daft。
    api = ((m.get("api_timings") or {}).get("daft")) or {}
    rr = api.get("ray_resources") or {}
    return {
        "status": doc.get("status"),
        "error": doc.get("error"),
        "elapsed_s": m.get("elapsed_s"),
        "input_rows": m.get("input_rows"),
        "output_rows": m.get("output_rows"),
        "operator_timings": m.get("operator_timings") or [],  # 逐算子墙钟(相6 瓶颈归因)
        "num_partitions_actual": api.get("num_partitions_actual"),  # 实际分区=真并行度上限
        "num_partitions_before": api.get("num_partitions_before"),
        "into_partitions_req": api.get("into_partitions"),           # 请求分区
        "ray_cluster_cpus": rr.get("cluster_cpus"),                  # 实际交给 Daft 的核数
        "available_cpus_at_plan": rr.get("available_cpus_at_plan"),
        "input_fingerprint": m.get("input_fingerprint"),            # 输入指纹（parity 锚点）
        "fixture_bundle": m.get("fixture_bundle"),                   # 冻结 fixture bundle（如有）
        "comparison": doc.get("comparison") or ((doc.get("task_spec") or {}).get("comparison") or {}),
        "git_sha": ((doc.get("code_version") or {}).get("git_sha")),
        "arch": ((doc.get("resources") or {}).get("arch")),
        "timestamp_utc": doc.get("timestamp_utc"),                  # 运行顺序
        "file": jsons[-1],
    }


def agg_op_timings(rounds_ops: list[list[dict]]) -> list[dict]:
    """聚合各测量轮的 operator_timings → 逐算子中位数 + 占比(相6 瓶颈归因)。

    rounds_ops: 每轮一个 [{dj_ops, elapsed_s, order}, ...]。按 (order, dj_ops) 对齐取中位数。
    """
    if not rounds_ops:
        return []
    by_key: dict[tuple, dict] = {}
    for ops in rounds_ops:
        for o in ops:
            key = (o.get("order"), o.get("dj_ops"))
            by_key.setdefault(key, {"dj_ops": o.get("dj_ops"), "order": o.get("order"), "_s": []})
            e = o.get("elapsed_s")
            if isinstance(e, (int, float)):
                by_key[key]["_s"].append(e)
    rows = []
    for v in by_key.values():
        if not v["_s"]:
            continue
        rows.append({"dj_ops": v["dj_ops"], "order": v["order"], "median_s": round(statistics.median(v["_s"]), 4)})
    total = sum(r["median_s"] for r in rows) or 1.0
    for r in rows:
        r["share"] = round(r["median_s"] / total, 3)
    return sorted(rows, key=lambda r: (r["order"] if r["order"] is not None else 0))


def _collapse(values: list) -> dict:
    """把多个测量轮的同一字段折叠成 {value, consistent, values}。

    用于「跨轮应恒定」的量（实际分区、集群核数、输入指纹）：全等 → value 为该值、
    consistent=True；不等 → consistent=False 且 values 列出所有取值（供排障，勿静默取一个）。
    忽略 None（该轮没采到）。
    """
    present = [v for v in values if v is not None]
    uniq: list = []
    for v in present:
        if v not in uniq:
            uniq.append(v)
    return {
        "value": uniq[0] if len(uniq) == 1 else (present[-1] if present else None),
        "consistent": len(uniq) <= 1,
        "values": uniq if len(uniq) > 1 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="多轮墙钟统计(相4)")
    ap.add_argument("--task", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cluster_profile", default=None)
    ap.add_argument("--rounds", type=int, default=3, help="测量轮数(默认3)")
    ap.add_argument("--warmup", type=int, default=1, help="预热轮数(丢弃,默认1)")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    task_id = json.load(open(args.task, encoding="utf-8")).get("task_id", os.path.basename(args.task))
    rounds_root = os.path.join(args.out_dir, ".rounds", f"{task_id}__{args.engine}")

    measured: list[dict] = []
    all_runs: list[dict] = []
    for i in range(args.warmup + args.rounds):
        phase = "warmup" if i < args.warmup else "measure"
        rd = os.path.join(rounds_root, f"{phase}_{i}")
        print(f"[rounds] {phase} {i+1}/{args.warmup + args.rounds} -> {args.task} [{args.engine}]", flush=True)
        r = _run_once(args.task, args.engine, args.cluster_profile, rd, args.python)
        r["phase"] = phase
        r["order"] = i
        na, rq = r.get("num_partitions_actual"), r.get("into_partitions_req")
        if na is not None and rq is not None and na != rq:
            print(f"[rounds]   ⚠ 实际分区 {na} ≠ 请求 {rq}（USL 的 N 用实际值 {na}）", flush=True)
        print(f"[rounds]   status={r['status']} elapsed_s={r.get('elapsed_s')} "
              f"parts_actual={na} cluster_cpus={r.get('ray_cluster_cpus')}", flush=True)
        all_runs.append(r)
        if phase == "measure":
            measured.append(r)

    ok = [r for r in measured if r["status"] == "ok" and isinstance(r.get("elapsed_s"), (int, float))]
    status = "ok" if len(ok) == len(measured) and ok else "failed"
    input_rows = ok[-1]["input_rows"] if ok else None
    output_rows = ok[-1]["output_rows"] if ok else None

    req_profile = json.loads(args.cluster_profile) if args.cluster_profile else {}
    # 实际生效值（USL 的 N 用这个）：跨测量轮折叠，不等即 consistent=False（勿静默取一个）。
    eff_parts = _collapse([r.get("num_partitions_actual") for r in ok])
    eff_cpus = _collapse([r.get("ray_cluster_cpus") for r in ok])
    eff_avail = _collapse([r.get("available_cpus_at_plan") for r in ok])
    fp = _collapse([r.get("input_fingerprint") for r in ok])
    comparison_meta = _collapse([r.get("comparison") for r in ok])
    bundle_meta = _collapse([r.get("fixture_bundle") for r in ok])
    code_meta = _collapse([r.get("git_sha") for r in ok])
    arch_meta = _collapse([r.get("arch") for r in ok])
    effective = {
        "usl_n": eff_parts["value"],  # ← USL 拟合的 N：实际分区（真并行度上限），非请求值
        "partitions_actual": eff_parts,
        "partitions_requested": req_profile.get("into_partitions"),
        "partitions_match_request": (
            eff_parts["value"] == req_profile.get("into_partitions")
            if eff_parts["value"] is not None and req_profile.get("into_partitions") is not None
            else None
        ),
        "ray_cluster_cpus": eff_cpus,
        "available_cpus_at_plan": eff_avail,
        "ray_num_cpus_requested": req_profile.get("ray_num_cpus"),
    }
    input_parity = {
        "input_fingerprint": fp["value"],
        "consistent_across_rounds": fp["consistent"],
        "fingerprints": fp["values"],  # None 表示各轮一致
    }
    # 运行顺序（含 warmup）：审计顺序效应（缓存回暖/漂移），CV 异常时对照定位。
    run_order = [
        {"order": r.get("order"), "phase": r.get("phase"), "timestamp_utc": r.get("timestamp_utc"),
         "elapsed_s": r.get("elapsed_s"), "status": r.get("status"),
         "num_partitions_actual": r.get("num_partitions_actual")}
        for r in all_runs
    ]

    result = {
        "task_id": task_id,
        "engine_id": args.engine,
        "status": status,
        "error": None if status == "ok" else "; ".join(str(r.get("error")) for r in measured if r["status"] != "ok")[:400],
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cluster_profile": req_profile,
        # 多轮聚合保留单轮的比较元数据，不能让 round JSON 丢掉 variant/bundle/code SHA。
        "comparison": dict(comparison_meta["value"] or {}),
        "code_version": {"git_sha": code_meta["value"]},
        "resources": {"arch": arch_meta["value"]},
        "comparison_integrity": {
            "comparison_consistent": comparison_meta["consistent"],
            "fixture_bundle_consistent": bundle_meta["consistent"],
            "code_version_consistent": code_meta["consistent"],
            "arch_consistent": arch_meta["consistent"],
        },
        # compat：compare_engines 读 metrics.elapsed_s(=中位数)/input_rows/output_rows
        "metrics": {
            "input_rows": input_rows,
            "output_rows": output_rows,
            "elapsed_s": (aggregate([r["elapsed_s"] for r in ok], input_rows or 0)["median_s"]) if ok else None,
            "fixture_bundle": bundle_meta["value"],
        },
        "rounds": {
            "warmup": args.warmup,
            **(aggregate([r["elapsed_s"] for r in ok], input_rows or 0) if ok else {"measured": 0}),
            "per_round_status": [r["status"] for r in measured],
        },
        # 实际生效并行度 / 输入指纹 / 运行顺序 —— USL 用 effective.usl_n，非请求值
        "effective": effective,
        "input_parity": input_parity,
        "run_order": run_order,
        # 相6:逐算子墙钟中位数 + 占比(哪个算子吃时间 → 跨架构看哪个最敏感)
        "operator_timings_median": agg_op_timings([r["operator_timings"] for r in ok]),
    }
    out_path = os.path.join(args.out_dir, f"{task_id}__{args.engine}__rounds.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    rs = result["rounds"]
    print(f"[rounds] DONE {status} usl_n={effective['usl_n']}(req {effective['partitions_requested']}) "
          f"cpus={eff_cpus['value']} median={rs.get('median_s')}s p95={rs.get('p95_s')}s "
          f"cv={rs.get('cv')} hi_var={rs.get('high_variance')} "
          f"thr={rs.get('throughput_rows_per_s')}rows/s "
          f"fp_consistent={input_parity['consistent_across_rounds']} -> {out_path}", flush=True)
    top = sorted(result["operator_timings_median"], key=lambda r: r["median_s"], reverse=True)[:3]
    if top:
        print("[rounds] 耗时 top 算子: " + ", ".join(f"{r['dj_ops']}={r['median_s']}s({int(r['share']*100)}%)" for r in top), flush=True)
    sys.exit(0 if status == "ok" else 1)


if __name__ == "__main__":
    main()
