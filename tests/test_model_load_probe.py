"""P-4 模型加载归因探针单测：emit 门控 + analyze 判决。

wall-clock 加载口径 = 加载区间 [ts-t_load, ts] 的**并集**（`_wall_union`），对两种模式都正确：
- 串行重载(不重叠)→ 并集≈和 → wall 瓶颈;
- 并发踩踏(N 线程同时加载同模型,ts 高度重叠)→ 并集≈跨度 ≪ 和 → **非 wall 瓶颈**,代价在 RSS/CPU。
真实记录恒带 ts；本测试用显式 ts 表达时序。
"""
from __future__ import annotations

import json

from ops import _model_load_probe as P


def _rec(pid, seq=1, t=1.0, ts=0.0, rss_before=100.0, rss_after=500.0, maxrss=520.0):
    return {"pid": pid, "model_name": "all-MiniLM-L6-v2", "load_seq_in_proc": seq,
            "t_load_s": t, "ts": ts, "rss_before_mb": rss_before,
            "rss_after_mb": rss_after, "maxrss_mb": maxrss}


# ---------------- emit 门控 ----------------
def test_emit_gated_by_env(tmp_path, monkeypatch):
    f = tmp_path / "diag.jsonl"
    monkeypatch.setenv("VOLC_MODEL_LOAD_DIAG_FILE", str(f))
    monkeypatch.delenv("VOLC_MODEL_LOAD_DIAG", raising=False)
    P.emit_model_load("m", 1.0, 100.0, 500.0)
    assert not f.exists()                              # 未设 env → 零开销 no-op
    monkeypatch.setenv("VOLC_MODEL_LOAD_DIAG", "1")
    P._LOADS_THIS_PROC.clear()
    P.emit_model_load("m", 1.23, 100.0, 500.0)
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    assert len(rows) == 1 and rows[0]["load_seq_in_proc"] == 1 and rows[0]["t_load_s"] == 1.23
    P.emit_model_load("m", 0.5, 100.0, 500.0)         # 同进程再加载 → seq 递增(冗余信号)
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    assert rows[1]["load_seq_in_proc"] == 2


# ---------------- wall-union / concurrency 原语 ----------------
def test_wall_union_serial_is_sum():
    assert P._wall_union([(0, 10), (10, 20), (20, 30)]) == 30.0

def test_wall_union_concurrent_is_span():
    # 4 段全落在 [0,6] 内重叠 → 并集=6(不是 24)
    assert P._wall_union([(0, 6), (0.1, 6), (0.2, 6), (0.3, 6)]) == 6.0

def test_max_concurrency():
    assert P._max_concurrency([(0, 6), (0.1, 6), (0.2, 6)]) == 3
    assert P._max_concurrency([(0, 10), (10, 20)]) == 1   # 相接不算重叠


# ---------------- analyze 判决 ----------------
def test_analyze_empty():
    assert P.analyze([])["status"] == "empty"


def test_parallel_workers_once_is_disproven():
    # 8 个 worker 各加载一次、并发(ts 同窗)、每次 2s、run 200s → wall≈2s → 非瓶颈,证伪
    recs = [_rec(pid=1000 + i, t=2.0, ts=10.0) for i in range(8)]   # 全在 [8,10] 重叠
    r = P.analyze(recs, run_elapsed_s=200.0, rows=32000)
    assert r["redundant_loading"] is False and r["distinct_pids"] == 8
    assert r["peak_concurrency"] == 8 and r["concurrent_stampede"] is False
    assert r["wall_clock_load_s"] == 2.0 and r["load_wall_fraction"] == 0.01
    assert r["bottleneck"] is False and "非 wall 瓶颈" in r["verdict"]
    assert r["overall_throughput_rows_s"] == 160.0 and r["infer_throughput_rows_s"] > 160.0


def test_serial_reload_is_wall_bottleneck():
    # 同 pid 串行重载 3 次×10s(ts 不重叠)=30s wall;run 100s → 占 30% → wall 瓶颈,驻留提速
    recs = [_rec(pid=7, seq=1, t=10.0, ts=10.0), _rec(pid=7, seq=2, t=10.0, ts=20.0),
            _rec(pid=7, seq=3, t=10.0, ts=30.0)]
    r = P.analyze(recs, run_elapsed_s=100.0, rows=1000)
    assert r["redundant_loading"] is True and r["peak_concurrency"] == 1
    assert r["concurrent_stampede"] is False
    assert r["wall_clock_load_s"] == 30.0 and r["load_wall_fraction"] == 0.3
    assert r["bottleneck"] is True and "串行重载" in r["verdict"]


def test_concurrent_stampede_not_wall_bottleneck():
    # 真实数据形态:同 pid 32→此处 4 次并发加载(ts 全落 [0,6] 重叠)=wall 6s;run 250s → 2.4%
    # → 非 wall 瓶颈,但 redundant+并发 = 踩踏,代价在 peak RSS/CPU
    recs = [_rec(pid=42, seq=i + 1, t=6.0, ts=6.0, rss_before=2280.0, rss_after=4500.0, maxrss=4683.7)
            for i in range(4)]
    r = P.analyze(recs, run_elapsed_s=250.0, rows=32000)
    assert r["redundant_loading"] is True and r["peak_concurrency"] == 4
    assert r["concurrent_stampede"] is True
    assert r["wall_clock_load_s"] == 6.0 and r["load_wall_fraction"] == 0.024
    assert r["total_load_cpu_s"] == 24.0            # 浪费的 CPU 秒(4×6)
    assert r["bottleneck"] is False and "并发加载踩踏" in r["verdict"]
    assert r["peak_rss_mb"] == 4683.7


def test_load_bound_when_fraction_high():
    # 每 worker 一次但加载 30s、并发、run 100s → 占墙钟 30% ≥ 20% → 驻留有提速收益
    recs = [_rec(pid=1, t=30.0, ts=30.0), _rec(pid=2, t=30.0, ts=30.0)]
    r = P.analyze(recs, run_elapsed_s=100.0, rows=1000)
    assert r["redundant_loading"] is False and r["concurrent_stampede"] is False
    assert r["wall_clock_load_s"] == 30.0 and r["load_wall_fraction"] == 0.3
    assert r["bottleneck"] is True and "每 worker 一次但耗时" in r["verdict"]


def test_no_run_elapsed_only_flags():
    r = P.analyze([_rec(pid=1)], run_elapsed_s=None)
    assert r["bottleneck"] is None and "需给 run_elapsed_s" in r["verdict"]


def test_peak_rss_and_footprint():
    recs = [_rec(pid=1, rss_before=100.0, rss_after=480.0, maxrss=600.0),
            _rec(pid=2, rss_before=100.0, rss_after=500.0, maxrss=650.0)]
    r = P.analyze(recs)
    assert r["peak_rss_mb"] == 650.0
    assert r["model_footprint_mb"] in (380.0, 400.0)   # median of {380,400}
