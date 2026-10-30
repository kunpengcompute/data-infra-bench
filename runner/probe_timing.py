"""
P1 算子级 Ray / Lance / Daft 分层计时归因模块。

在本基准架构中的角色：
- timing_tier=p1 时，在 per-op wall time 基础上做启发式分层（ray_s / lance_s / daft_s）；
- microbench_operator：在小样本上用 Python 循环测量单算子 UDF 耗时，外推全量 daft 估计；
- attribute_p1_layers：将 wall time 拆分为 daft（microbench 外推）、lance（扫描基线 cap）、ray（剩余）；
- time_materialize_count：统一的 count_rows 物化计时包装，供 pipeline_builder 各阶段使用。
"""
from __future__ import annotations

import time
from typing import Any

from registry import OPERATOR_CATALOG, resolve_filter_fn, resolve_mapper_fn, step_dj_ops

# microbench 默认采样行数，平衡精度与探针开销
MICRO_SAMPLE_SIZE = 1000


def time_materialize_count(count_fn) -> tuple[int, float]:
    """
    执行 count_fn()（通常 df.count_rows()）并计时。

    返回 (行数, elapsed_s)，是 pipeline 各阶段物化计时的统一入口。
    """
    t0 = time.perf_counter()
    rows = int(count_fn())
    return rows, time.perf_counter() - t0


def build_micro_sample_texts(
    *,
    rows: int,
    samples: list[str] | None,
    sample_size: int = MICRO_SAMPLE_SIZE,
) -> list[str]:
    """
    从 input samples 循环构造 microbench 用文本列表。

    长度受 sample_size、rows、samples 数量三者 min 限制。
    """
    if not samples:
        return []
    n = min(sample_size, max(rows, 1), max(len(samples), 1))
    if n <= 0:
        return list(samples)
    return [samples[i % len(samples)] for i in range(n)]


def microbench_operator(
    step: dict[str, Any],
    texts: list[str],
) -> tuple[float, int]:
    """
    在 Python 循环中对单算子 UDF 做 microbench，返回 (elapsed_s, n)。

    绕过 Daft/Ray 调度，纯测算子函数 CPU 耗时，供 P1 外推 daft_s 使用。
    """
    if not texts:
        return 0.0, 0
    dj_ops = step_dj_ops(step)
    meta = OPERATOR_CATALOG[dj_ops]
    n = len(texts)
    t0 = time.perf_counter()
    if meta.category == "mapper":
        fn = resolve_mapper_fn(dj_ops)
        for s in texts:
            fn(s)
    elif meta.category == "filter":
        fn = resolve_filter_fn(dj_ops, step.get("params"))
        for s in texts:
            fn(s)
    else:
        return 0.0, n
    return time.perf_counter() - t0, n


def extrapolate_daft_s(micro_elapsed_s: float, micro_n: int, total_rows: int) -> float:
    """
    将 microbench 耗时按行数线性外推至全量，得到 daft 算子估计耗时。

    daft_est = micro_elapsed_s * (total_rows / micro_n)
    """
    if micro_n <= 0 or total_rows <= 0:
        return 0.0
    return micro_elapsed_s * (total_rows / micro_n)


def attribute_p1_layers(
    *,
    elapsed_s: float,
    daft_micro_est_s: float,
    lance_cap_ratio: float,
) -> dict[str, float]:
    """
    P1 启发式分层：将 wall time 拆分为 daft / lance / ray 三层。

    - daft_s：来自 microbench 外推，不超过 elapsed_s；
    - lance_s：剩余时间中最多占 elapsed_s * lance_cap_ratio（I/O 上限）；
    - ray_s：elapsed_s 减去 daft_s 与 lance_s 后的调度/框架开销。
    """
    elapsed_s = max(float(elapsed_s), 0.0)
    daft_s = min(max(float(daft_micro_est_s), 0.0), elapsed_s)
    lance_cap = min(max(float(lance_cap_ratio), 0.0), 1.0)
    lance_s = min(elapsed_s - daft_s, elapsed_s * lance_cap)
    ray_s = max(0.0, elapsed_s - daft_s - lance_s)
    return {
        "ray_s": round(ray_s, 6),
        "lance_s": round(lance_s, 6),
        "daft_s": round(daft_s, 6),
        "unattributed_s": 0.0,
    }


def lance_cap_ratio(lance_scan_baseline_s: float, last_materialize_wall_s: float) -> float:
    """
    计算 Lance 扫描基线在最后一次物化 wall time 中的占比上限。

    用于 P1 分层时将未归因 I/O 时间 cap 在合理范围内；物化时间为 0 时返回 0。
    """
    if last_materialize_wall_s <= 0:
        return 0.0
    return min(lance_scan_baseline_s / last_materialize_wall_s, 1.0)


def build_timing_profile(cluster_profile: dict[str, Any] | None) -> dict[str, Any]:
    """
    从 cluster_profile 提取计时相关配置，写入 metrics.timing_profile。

    包含 tier、materialize_policy、ray_runner、micro_sample_size 等字段。
    """
    profile = cluster_profile or {}
    tier = str(profile.get("timing_tier", "p0")).lower()
    return {
        "tier": tier,
        "materialize_policy": profile.get("materialize_policy", "per_op"),
        "ray_runner": bool(profile.get("use_ray", True)),
        "micro_sample_size": MICRO_SAMPLE_SIZE,
    }
