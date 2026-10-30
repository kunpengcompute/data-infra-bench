"""BGE/vectorize 模型加载归因探针（Attribution 级；**只采集,不改模型复用**）。

与 AD 反扩展诊断（ad_ops._ad_diag_emit）同款：instrument `vectorize_ops._load_model`，记每个
Ray worker **每次真实模型加载**的 pid / 进程内序号 / 加载时延 / 加载前后 RSS / 进程峰值 RSS。
`_load_model` 是进程级 @lru_cache，故正常每 worker 每模型只加载一次；若某 pid 序号 >1 = lru_cache
失效/每任务重载（就是 AD 那种反扩展）。

门控 `VOLC_MODEL_LOAD_DIAG=1`；逐行 append 到 `VOLC_MODEL_LOAD_DIAG_FILE`（默认 /tmp/model_load_diag.jsonl，
O_APPEND 多进程安全）。`analyze()` 纯逻辑，判「模型加载是否真是瓶颈」：冗余加载? 加载占 wall-clock 比?
—— 供决定做长生命周期 worker/模型驻留，还是证伪后停止。
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from typing import Any, Iterable, Mapping

_LOADS_THIS_PROC: dict[str, int] = {}


def _rss_mb() -> float:
    """当前进程 RSS(MB)；读 /proc/self/status VmRSS。取不到返回 -1。"""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except Exception:
        pass
    return -1.0


def _maxrss_mb() -> float:
    """进程峰值 RSS(MB)；ru_maxrss(linux 单位 KB)。取不到返回 -1。"""
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return -1.0


def emit_model_load(model_name: str, t_load_s: float, rss_before: float, rss_after: float) -> None:
    """记一次**真实模型加载**（gated VOLC_MODEL_LOAD_DIAG；未设则零开销 no-op）。"""
    if not os.environ.get("VOLC_MODEL_LOAD_DIAG"):
        return
    global _LOADS_THIS_PROC
    _LOADS_THIS_PROC[model_name] = _LOADS_THIS_PROC.get(model_name, 0) + 1
    rec = {
        "pid": os.getpid(),
        "model_name": model_name,
        "load_seq_in_proc": _LOADS_THIS_PROC[model_name],   # >1 = 同进程重复加载(lru_cache 失效)
        "t_load_s": round(float(t_load_s), 4),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "maxrss_mb": _maxrss_mb(),
        "ts": round(time.time(), 3),
    }
    path = os.environ.get("VOLC_MODEL_LOAD_DIAG_FILE", "/tmp/model_load_diag.jsonl")
    try:
        with open(path, "a", encoding="utf-8") as f:   # O_APPEND 小行原子写,多 worker 安全
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    return s[len(s) // 2]


def _wall_union(intervals: list[tuple[float, float]]) -> float:
    """区间并集总长 = 至少有一次加载在进行的**墙钟**时间。

    串行(不重叠)→ 各时长之和;并发(重叠)→ 跨度(远小于和)。是唯一同时正确处理
    '每进程串行重载' 与 'Daft 线程池并发踩踏' 的口径。
    """
    if not intervals:
        return 0.0
    xs = sorted(intervals)
    total = 0.0
    cs, ce = xs[0]
    for s, e in xs[1:]:
        if s > ce:                       # 与当前簇断开 → 结算,开新簇
            total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)              # 重叠 → 合并
    total += ce - cs
    return total


def _max_concurrency(intervals: list[tuple[float, float]]) -> int:
    """峰值重叠数 = 同时进行的加载数上限(>1 即并发,揭示 lru_cache 缓存踩踏)。"""
    evts: list[tuple[float, int]] = []
    for s, e in intervals:
        evts.append((s, 1))
        evts.append((e, -1))
    evts.sort()
    cur = mx = 0
    for _, d in evts:
        cur += d
        mx = max(mx, cur)
    return mx


def analyze(
    records: Iterable[Mapping[str, Any]],
    *,
    run_elapsed_s: float | None = None,
    rows: int | None = None,
    load_fraction_bottleneck: float = 0.2,
) -> dict:
    """纯逻辑归因：判模型加载是否真瓶颈。

    关键口径：wall-clock 加载成本 = **加载区间 [ts-t_load, ts] 的并集长度**（`_wall_union`），
    不是各次之和、也不是单次最慢。这样对两种加载模式都正确：
    - **串行重载**(各次不重叠,如每任务顺序重载)→ 并集≈和 → wall 占比高 → 瓶颈;
    - **并发踩踏**(Daft 线程池 N 线程同时进 `_load_model`,lru_cache 不锁并发 miss → N 次并发加载)
      → 并集≈跨度 ≪ 和 → wall 占比低,**非 wall 瓶颈**,但抬高 peak RSS/浪费 CPU(收益在内存不在速度)。
    `redundant`(某 pid 加载 >1 次)只表示"没复用",是否 wall 瓶颈由 `load_wall_fraction` + 并发模式决定。
    """
    recs = [dict(r) for r in records if r]
    if not recs:
        return {"status": "empty",
                "note": "无加载记录：未设 VOLC_MODEL_LOAD_DIAG，或 vectorize 未跑，或 diag 文件路径不对。"}

    per_pid = Counter(str(r.get("pid")) for r in recs)
    max_loads_per_pid = max(per_pid.values())
    redundant = max_loads_per_pid > 1
    tloads = [float(r.get("t_load_s") or 0.0) for r in recs]
    first_loads = [float(r.get("t_load_s") or 0.0)
                   for r in recs if int(r.get("load_seq_in_proc", 1)) == 1] or tloads
    total_load_cpu_s = round(sum(tloads), 3)

    # 加载区间(用 ts 完成时刻 + t_load 时长反推起点);缺 ts 的旧/合成记录退化为串行相接(保守=求和)
    intervals: list[tuple[float, float]] = []
    _synthetic_cursor = 0.0
    for r in recs:
        t = float(r.get("t_load_s") or 0.0)
        ts = r.get("ts")
        if ts is not None:
            end = float(ts)
            intervals.append((end - t, end))
        else:                             # 无 ts → 无法判重叠,按串行相接(并集=和,不低估串行)
            intervals.append((_synthetic_cursor, _synthetic_cursor + t))
            _synthetic_cursor += t
    wall_clock_load_s = round(_wall_union(intervals), 3)
    peak_concurrency = _max_concurrency(intervals)
    concurrent_stampede = redundant and peak_concurrency > 1  # 多线程并发重载同模型
    critical_path_load_s = wall_clock_load_s  # 兼容旧字段名(现语义=加载区间并集墙钟)

    maxrss = [float(r["maxrss_mb"]) for r in recs if float(r.get("maxrss_mb") or -1) > 0]
    footprints = [float(r["rss_after_mb"]) - float(r["rss_before_mb"]) for r in recs
                  if float(r.get("rss_after_mb") or -1) > 0 and float(r.get("rss_before_mb") or -1) > 0]

    out: dict[str, Any] = {
        "status": "ok",
        "n_loads": len(recs),
        "distinct_pids": len(per_pid),
        "max_loads_per_pid": max_loads_per_pid,
        "redundant_loading": redundant,
        "peak_concurrency": peak_concurrency,
        "concurrent_stampede": concurrent_stampede,
        "first_load_s": {"min": round(min(first_loads), 3), "median": round(_median(first_loads), 3),
                         "max": round(max(first_loads), 3)},
        "total_load_cpu_s": total_load_cpu_s,        # 各次加载 CPU 秒之和(浪费的 CPU)
        "wall_clock_load_s": wall_clock_load_s,      # 加载占的真实墙钟(区间并集)
        "critical_path_load_s": critical_path_load_s,
        "peak_rss_mb": round(max(maxrss), 1) if maxrss else None,
        "model_footprint_mb": round(_median(footprints), 1) if footprints else None,
    }
    if run_elapsed_s:
        rl = float(run_elapsed_s)
        out["run_elapsed_s"] = round(rl, 3)
        out["load_cpu_fraction"] = round(total_load_cpu_s / rl, 3) if rl > 0 else None   # CPU秒/墙秒,可>1
        out["load_wall_fraction"] = round(wall_clock_load_s / rl, 4) if rl > 0 else None
        if rows:
            infer_s = max(rl - wall_clock_load_s, 1e-9)
            out["overall_throughput_rows_s"] = round(float(rows) / rl, 2)
            out["infer_throughput_rows_s"] = round(float(rows) / infer_s, 2)  # 扣加载墙钟后

    wf = out.get("load_wall_fraction")
    # 判决：wall 瓶颈由**加载墙钟占比**定;并发踩踏单独提示(内存/CPU 浪费,非 wall 瓶颈)
    if run_elapsed_s is None:
        out["bottleneck"] = None
        out["verdict"] = ("需给 run_elapsed_s 才能判 wall 瓶颈。"
                          + (f"注意:检测到并发踩踏(峰值 {peak_concurrency} 线程同时加载同模型)。" if concurrent_stampede else ""))
    elif concurrent_stampede and (wf or 0) < load_fraction_bottleneck:
        out["bottleneck"] = False
        out["verdict"] = (
            f"⚠️ **并发加载踩踏**：峰值 {peak_concurrency} 线程在同进程同时加载同模型"
            f"(lru_cache 不锁并发 miss)→ 但加载**并发进行**,只占墙钟 {wf:.1%} < {load_fraction_bottleneck:.0%}，"
            f"**不是 wall 瓶颈**。代价在 peak RSS≈{out.get('peak_rss_mb')}MB(N 份并发构建)+ 浪费 CPU "
            f"{total_load_cpu_s}s。去重/加锁单例的收益**主要在内存和 CPU,不在 wall 速度**。")
    elif (wf or 0) >= load_fraction_bottleneck:
        pat = "串行重载" if redundant else "每 worker 一次但耗时"
        out["bottleneck"] = True
        out["verdict"] = (f"模型加载占墙钟 {wf:.1%} ≥ {load_fraction_bottleneck:.0%}({pat})"
                          f"→ 加载是显著墙钟成本，驻留/复用有提速收益。")
    else:
        out["bottleneck"] = False
        out["verdict"] = (f"模型加载占墙钟 {wf:.1%} < {load_fraction_bottleneck:.0%} "
                          f"→ **加载非 wall 瓶颈**（{'并发' if peak_concurrency>1 else '每 worker 一次'}）。")
    return out
