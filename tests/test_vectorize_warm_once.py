"""P-4 warm-once 锁验收（资源优化，非提速）：并发首加载只构建 1 份、失败释放可重试、多模型互不阻塞。

不加载真实模型：monkeypatch `_build_model` 为可控 stub（计数 + 记录构建并发），只验锁语义。
"""
from __future__ import annotations

import threading
import time

import pytest

from ops import vectorize_ops as V


@pytest.fixture(autouse=True)
def _clean_cache():
    V._reset_model_cache()
    yield
    V._reset_model_cache()


class _Builder:
    """记录构建次数与**构建期并发峰值**（验收①：并发应降为 1）。"""
    def __init__(self, build_s=0.05, fail_times=0):
        self.calls = 0
        self.cur = 0
        self.peak = 0
        self._lk = threading.Lock()
        self._build_s = build_s
        self._fail_times = fail_times

    def __call__(self, model_name):
        with self._lk:
            self.calls += 1
            self.cur += 1
            self.peak = max(self.peak, self.cur)
            n = self.calls
        try:
            time.sleep(self._build_s)          # 拉长构建窗口，暴露并发踩踏
            if n <= self._fail_times:
                raise RuntimeError(f"boom#{n}")
            return {"model": model_name, "built_no": n}
        finally:
            with self._lk:
                self.cur -= 1


def _hammer(fn, n_threads):
    results, errors = [], []

    def worker():
        try:
            results.append(fn())
        except Exception as ex:  # noqa: BLE001
            errors.append(ex)

    ts = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return results, errors


def test_32_concurrent_builds_exactly_one(monkeypatch):
    # 验收①:32 并发请求只实际构建 1 份、峰值构建并发=1
    b = _Builder(build_s=0.05)
    monkeypatch.setattr(V, "_build_model", b)
    results, errors = _hammer(lambda: V._load_model("all-MiniLM-L6-v2"), 32)
    assert not errors
    assert b.calls == 1, f"应只构建 1 次,实际 {b.calls}"
    assert b.peak == 1, f"构建并发峰值应=1,实际 {b.peak}"
    # 验收②(单元级):所有线程拿到**同一个**对象(复用,输出一致的前提)
    assert all(r is results[0] for r in results) and len(results) == 32


def test_cached_fastpath_no_rebuild(monkeypatch):
    b = _Builder(build_s=0.0)
    monkeypatch.setattr(V, "_build_model", b)
    first = V._load_model("m")
    again = V._load_model("m")
    assert first is again and b.calls == 1     # 已缓存 → 不再构建


def test_failure_releases_lock_and_retries(monkeypatch):
    # 验收:加载失败必须释放锁、缓存不写、下一次允许重试
    b = _Builder(build_s=0.0, fail_times=1)    # 第 1 次抛，第 2 次成功
    monkeypatch.setattr(V, "_build_model", b)
    with pytest.raises(RuntimeError):
        V._load_model("m")
    assert "m" not in V._MODEL_CACHE           # 失败不缓存
    ok = V._load_model("m")                    # 重试成功
    assert ok["built_no"] == 2 and b.calls == 2


def test_different_models_not_blocked(monkeypatch):
    # 不同模型键各自的锁互不阻塞：四个不同模型可**并发**构建(不是一把全局锁串死)
    b = _Builder(build_s=0.1)
    monkeypatch.setattr(V, "_build_model", b)
    results = []
    threads = [threading.Thread(target=lambda nm=nm: results.append(V._load_model(nm)))
               for nm in ("A", "B", "C", "D")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert b.calls == 4 and b.peak >= 2        # 四个不同键 → 允许并发(峰值>1),证明不是全局串行
