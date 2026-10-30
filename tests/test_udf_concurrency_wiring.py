"""UDF 并发接线的回归保护（2026-07-21）。

根因（干净机复现）：filter 走 `df.where()`；`where(actor_udf)` 作为计划**首个 actor-pool
stage** 时无首行挂起。隔离矩阵：纯 mapper ✅ / 单 filter ❌ / mapper+filter ✅ /
mapper 并发+filter 行式 ✅。故 **filter 恒行式不进 actor pool**；当前 mapper 响应并发旋钮。
vector mapper 仍使用旧批 UDF，待随 Daft 新 UDF API 迁移单独接线。

这些用例锁死上述接线，防回归。需 daft（pipeline_builder 顶层 import daft）→ 无 daft 环境自动 skip。
"""
from __future__ import annotations

import pytest

pytest.importorskip("daft", reason="pipeline_builder 顶层 import daft")


def test_filter_udf_type_unchanged_by_concurrency(monkeypatch):
    """filter 不因并发开关改变实现（恒行式）。"""
    from runner.pipeline_builder import _make_filter_udf

    monkeypatch.delenv("VOLC_UDF_CONCURRENCY", raising=False)
    monkeypatch.delenv("VOLC_UDF_USE_PROCESS", raising=False)
    monkeypatch.delenv("VOLC_BATCH_MAPPER_UDF", raising=False)
    off = type(_make_filter_udf(lambda s: True)).__name__

    monkeypatch.setenv("VOLC_UDF_CONCURRENCY", "4")
    monkeypatch.setenv("VOLC_UDF_USE_PROCESS", "1")
    on = type(_make_filter_udf(lambda s: True)).__name__

    assert off == on, f"filter 不应因并发开关改变实现：off={off} on={on}"


def test_mapper_and_filter_differ_under_concurrency(monkeypatch):
    """并发下 filter 仍行式、mapper 走 actor-pool 批 UDF → 两者不同型。"""
    from runner.pipeline_builder import _make_filter_udf, _make_mapper_udf

    monkeypatch.setenv("VOLC_UDF_CONCURRENCY", "4")
    monkeypatch.setenv("VOLC_UDF_USE_PROCESS", "1")
    f = type(_make_filter_udf(lambda s: True)).__name__
    m = type(_make_mapper_udf(lambda s: s)).__name__

    assert f != m, f"并发下 filter 应仍行式、mapper 应走 actor-pool 批 UDF：f={f} m={m}"
