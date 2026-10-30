"""
性能基准结果中的共享计时结构与解析工具。

在本基准架构中的角色：
- merge_timing_metrics：将 operator_timings、api_timings、timing_breakdown 附加到 runner metrics；
- parse_dj_op_timings_*：从 Data-Juicer 日志文本/文件解析 "OP [name] Done in X.XX" 行；
- build_*_timing_breakdown：构建 Daft/Ray 与 DJ native 的分桶耗时分解，便于跨引擎对比；
- measure_jsonl_read_s：JSONL 冷读探针，类比 Daft 路径的 Lance read baseline；
- align_dj_ops_to_pipeline：将解析出的 OP 耗时按 task pipeline 顺序对齐。
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

# Data-Juicer 日志中 OP 完成行的正则：OP [算子名] Done in 秒数
_DJ_OP_PATTERN = re.compile(r"OP \[([^\]]+)\] Done in ([0-9.]+)", re.MULTILINE)


def merge_timing_metrics(
    metrics: dict[str, Any],
    *,
    operator_timings: list[dict[str, Any]],
    api_timings: dict[str, Any],
    timing_breakdown: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """将算子级与 API 级计时数据合并到 runner metrics 字典并返回。"""
    stage_elapsed_s = [float(x["elapsed_s"]) for x in operator_timings]
    metrics = dict(metrics)
    metrics["stage_elapsed_s"] = stage_elapsed_s
    metrics["operator_timings"] = operator_timings
    metrics["api_timings"] = api_timings
    if timing_breakdown is not None:
        metrics["timing_breakdown"] = timing_breakdown
    return metrics


def _extract_dj_op_timings(text: str) -> list[tuple[int, str, float]]:
    """
    从任意文本中提取 DJ OP 耗时三元组 (字符偏移, 算子名, 秒数)。

    字符偏移用于按日志出现顺序排序，保证 pipeline 顺序一致。
    """
    return [(m.start(), m.group(1), float(m.group(2))) for m in _DJ_OP_PATTERN.finditer(text)]


def parse_dj_op_timings_from_text(text: str) -> list[dict[str, Any]]:
    """
    从 stdout/stderr 等任意日志文本解析 OP 耗时。

    同一 dj_ops 仅保留首次出现（按文本顺序），避免重复行干扰。
    """
    found = _extract_dj_op_timings(text)
    seen: set[str] = set()
    operator_timings: list[dict[str, Any]] = []
    for _, dj_ops, elapsed_s in sorted(found, key=lambda x: x[0]):
        if dj_ops in seen:
            continue
        seen.add(dj_ops)
        operator_timings.append(
            {"dj_ops": dj_ops, "elapsed_s": elapsed_s, "order": len(operator_timings)}
        )
    return operator_timings


def parse_dj_op_timings_from_logs(work_dir: str) -> list[dict[str, Any]]:
    """
    递归扫描 work_dir 下所有文件，解析 Data-Juicer 日志中的 OP 耗时。

    当 stdout 捕获不完整时作为 fallback；忽略无法读取的文件。
    """
    found: list[tuple[int, str, float]] = []
    log_root = Path(work_dir)
    if not log_root.is_dir():
        return []
    for log_file in log_root.rglob("*"):
        if not log_file.is_file():
            continue
        try:
            text = log_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        found.extend(_extract_dj_op_timings(text))

    seen: set[str] = set()
    operator_timings: list[dict[str, Any]] = []
    for _, dj_ops, elapsed_s in sorted(found, key=lambda x: x[0]):
        if dj_ops in seen:
            continue
        seen.add(dj_ops)
        operator_timings.append(
            {"dj_ops": dj_ops, "elapsed_s": elapsed_s, "order": len(operator_timings)}
        )
    return operator_timings


def align_dj_ops_to_pipeline(
    parsed_ops: list[dict[str, Any]],
    pipeline: list[dict[str, Any]],
    *,
    step_dj_ops_fn,
) -> list[dict[str, Any]]:
    """
    将解析出的 OP 耗时按 task pipeline 定义顺序重新排列。

    仅保留 pipeline 中存在且日志中也有记录的算子；缺失算子跳过。
    """
    by_name = {item["dj_ops"]: item for item in parsed_ops}
    aligned: list[dict[str, Any]] = []
    for idx, step in enumerate(pipeline):
        dj_ops = step_dj_ops_fn(step)
        item = by_name.get(dj_ops)
        if item is None:
            continue
        aligned.append(
            {
                "dj_ops": dj_ops,
                "elapsed_s": float(item["elapsed_s"]),
                "order": idx,
            }
        )
    return aligned


def _round_s(value: float) -> float:
    """将秒数四舍五入到 6 位小数，统一输出精度。"""
    return round(float(value), 6)


def build_daft_ray_timing_breakdown(
    *,
    total_s: float,
    ray_init_s: float,
    lance_read_s: float,
    finalize_s: float,
    operator_timings: list[dict[str, Any]],
    end_materialize: bool = False,
) -> dict[str, Any]:
    """
    构建 Daft/Ray 路径的分桶耗时分解：ray_init + lance_read + operator_chain + finalize。

    各 bucket 之和应约等于 total_s；end_materialize 时 operator_chain 为 0，finalize 含全部计算。
    """
    operator_chain = [
        {
            "dj_ops": op["dj_ops"],
            "order": int(op["order"]),
            "elapsed_s": _round_s(op["elapsed_s"]),
        }
        for op in operator_timings
    ]
    operator_chain_s = sum(op["elapsed_s"] for op in operator_chain)
    buckets: dict[str, float] = {
        "ray_init_s": _round_s(ray_init_s),
        "lance_read_s": _round_s(lance_read_s),
        "operator_chain_s": _round_s(operator_chain_s),
        "finalize_s": _round_s(finalize_s),
    }
    if end_materialize:
        # end_materialize：普通算子 wall time 为 0，finalize 含 Lance I/O + 全部算子；
        # 构建计划时就提前物化的 barrier（如原生 MinHash-LSH）记在 operator_chain_s，也属于执行时间。
        buckets["pipeline_execute_s"] = _round_s(operator_chain_s + finalize_s)
    sum_buckets = sum(
        buckets[k] for k in ("ray_init_s", "lance_read_s", "operator_chain_s", "finalize_s")
    )
    result: dict[str, Any] = {
        "engine": "daft_ray",
        "total_s": _round_s(total_s),
        "buckets": buckets,
        "operator_chain": operator_chain,
        "check": {
            "sum_buckets_s": _round_s(sum_buckets),
            "operator_chain_sum_s": _round_s(operator_chain_s),
            "delta_s": _round_s(total_s - sum_buckets),
        },
    }
    if end_materialize:
        result["materialize_policy"] = "end"
        result["notes"] = (
            "end_materialize: finalize_s is the single end materialize (Lance I/O + all lazy ops); "
            "operator_chain_s is 0 except for barriers that materialize while the plan is built "
            "(e.g. native MinHash-LSH), whose real wall time is counted there; "
            "pipeline_execute_s = operator_chain_s + finalize_s."
        )
    return result


def measure_jsonl_read_s(jsonl_path: str | Path) -> tuple[int, float]:
    """
    冷读 + JSON 逐行解析探针，类比 Daft 路径的 Lance read baseline。

    在 executor.run() 之前独立测量，用于 jsonl_read_measured_s；
    注意：可能预热 OS page cache，与 executor 内实际读路径存在差异。
    """
    import json

    path = Path(jsonl_path)
    t0 = time.perf_counter()
    rows = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            json.loads(line)
            rows += 1
    return rows, time.perf_counter() - t0


def build_dj_timing_breakdown(
    *,
    total_s: float,
    init_s: float,
    executor_run_s: float,
    dataset_len_s: float,
    operator_timings: list[dict[str, Any]],
    jsonl_read_s: float = 0.0,
    jsonl_read_measured_s: float | None = None,
) -> dict[str, Any]:
    """
    构建 Data-Juicer native 路径的分桶耗时分解。

    init + jsonl_read + operator_chain + other + dataset_len；
    executor_run ≈ jsonl_read + operator_chain + other（other 为调度/序列化等未归因部分）。
    """
    operator_chain = [
        {
            "dj_ops": op["dj_ops"],
            "order": int(op["order"]),
            "elapsed_s": _round_s(op["elapsed_s"]),
        }
        for op in operator_timings
    ]
    operator_chain_s = sum(op["elapsed_s"] for op in operator_chain)
    # executor_run 中除去已知算子链后的剩余时间，待拆分为 JSONL 读与其他
    executor_body_s = max(float(executor_run_s) - operator_chain_s, 0.0)
    # JSONL read 拆分：从 executor_body 中最多归因 jsonl_read_s（类比 daft lance_read_s bucket）
    jsonl_bucket_s = min(max(float(jsonl_read_s), 0.0), executor_body_s)
    other_s = max(executor_body_s - jsonl_bucket_s, 0.0)
    buckets = {
        "init_s": _round_s(init_s),
        "jsonl_read_s": _round_s(jsonl_bucket_s),
        "operator_chain_s": _round_s(operator_chain_s),
        "other_s": _round_s(other_s),
        "dataset_len_s": _round_s(dataset_len_s),
    }
    if jsonl_read_measured_s is not None:
        # 独立冷读探针的实测值，供对比参考（不参与 bucket 求和）
        buckets["jsonl_read_measured_s"] = _round_s(jsonl_read_measured_s)
    sum_buckets = sum(v for k, v in buckets.items() if k != "jsonl_read_measured_s")
    notes = (
        "jsonl_read_s is split from executor_run (analogous to daft lance_read_s); "
        "jsonl_read_measured_s is a standalone cold read probe before executor.run() "
        "(may warm OS page cache)."
    )
    return {
        "engine": "datajuicer_native",
        "total_s": _round_s(total_s),
        "buckets": buckets,
        "operator_chain": operator_chain,
        "check": {
            "sum_buckets_s": _round_s(sum_buckets),
            "operator_chain_sum_s": _round_s(operator_chain_s),
            "executor_run_s": _round_s(executor_run_s),
            "executor_partition_s": _round_s(jsonl_bucket_s + operator_chain_s + other_s),
            "delta_s": _round_s(total_s - sum_buckets),
        },
        "notes": notes,
    }
