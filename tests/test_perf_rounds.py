"""相4 多轮统计:聚合函数(中位数/p95/stddev/吞吐/方差门)。纯函数 dev 真跑。"""
from __future__ import annotations

import pytest

mod = pytest.importorskip("runner.run_perf_rounds", reason="needs repo on path")


def test_aggregate_basic():
    a = mod.aggregate([10.0, 12.0, 11.0], input_rows=20000)
    assert a["measured"] == 3
    assert a["median_s"] == 11.0
    assert a["min_s"] == 10.0 and a["max_s"] == 12.0
    # 吞吐 = 行数 / 中位数
    assert a["throughput_rows_per_s"] == round(20000 / 11.0, 2)
    assert a["p95_s"] >= a["median_s"]


def test_aggregate_variance_gate():
    # 抖动大 → cv 超 5% → high_variance
    hi = mod.aggregate([10.0, 30.0, 20.0], input_rows=1000)
    assert hi["high_variance"] is True
    # 稳定 → 不触发
    lo = mod.aggregate([10.0, 10.1, 9.9], input_rows=1000)
    assert lo["high_variance"] is False


def test_aggregate_single_round():
    a = mod.aggregate([42.0], input_rows=100)
    assert a["measured"] == 1
    assert a["median_s"] == 42.0 and a["p95_s"] == 42.0 and a["stddev_s"] == 0.0


def test_aggregate_zero_rows_no_throughput():
    a = mod.aggregate([5.0, 6.0], input_rows=0)
    assert a["throughput_rows_per_s"] is None
