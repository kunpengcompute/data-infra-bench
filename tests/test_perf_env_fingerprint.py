"""性能锁指纹:采集不崩 + diff 只盯非 CPU 变量(架构差异忽略)。dev 真跑。"""
from __future__ import annotations

from scripts.ops import perf_env_fingerprint as fp


def test_collect_has_core_keys():
    d = fp.collect()
    for k in ("arch", "logical_cores", "python_version", "pkg_numpy", "blas",
              "OMP_NUM_THREADS", "governor", "mem_total_gb_tier",
              "pkg_data_juicer", "pkg_av_has_open", "pkg_av_codec_close"):
        assert k in d


def test_diff_ignores_arch_flags_only():
    a = fp.collect()
    b = dict(a)
    # 仅架构相关键不同 → 硬/软都为空(对比成立)
    b["arch"] = "x86_64" if a["arch"] != "x86_64" else "aarch64"
    b["cpu_model"] = "some other cpu"
    b["hostname"] = "other-host"
    d = fp.diff(a, b)
    assert d["hard"] == [] and d["soft"] == []


def test_diff_flags_hard_vs_soft():
    a = fp.collect()
    b = dict(a)
    b["pkg_daft"] = "9.9.9"        # 硬性
    b["pkg_data_juicer"] = "9.9.9" # 硬性
    b["OMP_NUM_THREADS"] = "999"   # 硬性
    b["pkg_av_has_open"] = "NO"     # 硬性
    b["logical_cores"] = (a["logical_cores"] or 0) + 64  # 软性
    b["numa_nodes"] = (a["numa_nodes"] or 1) + 4         # 软性
    d = fp.diff(a, b)
    hard = {k for k, _, _ in d["hard"]}
    soft = {k for k, _, _ in d["soft"]}
    assert {"pkg_daft", "pkg_data_juicer", "OMP_NUM_THREADS", "pkg_av_has_open"} <= hard
    assert {"logical_cores", "numa_nodes"} <= soft
    assert "logical_cores" not in hard


def test_mem_tier_bucketing():
    assert fp._mem_tier(15.6) == "~16GB"
    assert fp._mem_tier(0.0) == "~8GB"
    assert fp._mem_tier(250.0) == "~256GB"
