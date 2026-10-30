#!/usr/bin/env python3
"""phase-2（udf_concurrency 轴）适用性判定。

`udf_concurrency` 只加速**走 actor pool 的 string mapper**（逃 GIL）。据此，phase-2 对以下 pipeline
**没有意义**，跑了只会得到无效的"并发无收益/挂起"：
- **纯 filter 链 / 无 string mapper**（如 image_laion_clean）：filter 恒行式不进 actor pool（1215346）；
- **含 vector-emit 算子**（bge 等，`ops.vectorize_ops.VECTOR_EMIT_OPS`）：向量 mapper 尚未接并发，
  待 Daft `@daft.udf`→`@daft.func.batch` 迁移；现在扫会污染结果（whitespace 并行、bge 不并行）。

纯逻辑（只读算子元数据），可 `.venv` 单测；无需 daft。

CLI：`python scripts/bench/phase2_axis.py <task.json>` → 打印 ELIGIBLE/SKIP + reason，eligible 时 exit 0。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _concurrable_mappers(dj_ops: list[str]) -> list[str]:
    """走 actor pool 的 string mapper 列表（phase-2 并发下每个 = 一个独立 actor 池）。"""
    from ops.vectorize_ops import VECTOR_EMIT_OPS
    from registry import OPERATOR_CATALOG

    out = []
    for op in dj_ops:
        meta = OPERATOR_CATALOG.get(op)
        if meta is None:
            continue
        if (meta.category == "mapper"
                and op not in VECTOR_EMIT_OPS
                and "model" not in meta.resource_shape):
            out.append(op)
    return out


def phase2_eligible(dj_ops: list[str]) -> tuple[bool, str]:
    """返回 (是否适用 phase-2, 原因)。判据见模块 docstring。"""
    from ops.vectorize_ops import VECTOR_EMIT_OPS

    if any(op in VECTOR_EMIT_OPS for op in dj_ops):
        return False, "含 vector-emit 算子(未接并发, 待 Daft UDF 迁移); 现扫结果无效"

    concurrable = _concurrable_mappers(dj_ops)
    if not concurrable:
        return False, "无可并发 string mapper(纯 filter/无 mapper 链); 并发不适用"
    return True, f"有可并发 mapper: {concurrable}"


def phase2_pool_count(dj_ops: list[str]) -> int:
    """phase-2 并发下会起几个独立 actor 池（= 可并发 mapper 数；不适用则 0）。

    sweep 用它给 ray_num_cpus 定天花板：总 actor = 池数 × concurrency，必须 ≤ ray_cpus，
    否则 actor 挤不进集群 → "UDF actors failed to start within 120s"。
    含 vector-emit(phase-2 不适用)时返回 0，不参与天花板计算。
    """
    from ops.vectorize_ops import VECTOR_EMIT_OPS

    if any(op in VECTOR_EMIT_OPS for op in dj_ops):
        return 0
    return len(_concurrable_mappers(dj_ops))


def _task_dj_ops(task_json: Path) -> list[str]:
    doc = json.loads(task_json.read_text())
    return [s.get("dj_ops") for s in (doc.get("pipeline") or [])
            if isinstance(s, dict) and s.get("dj_ops") and s.get("dj_ops") != "write_lance"]


def main() -> int:
    args = sys.argv[1:]
    pool_count_mode = False
    if args and args[0] == "--pool-count":
        pool_count_mode = True
        args = args[1:]
    if len(args) != 1:
        print("用法: phase2_axis.py [--pool-count] <task.json>", file=sys.stderr)
        return 2
    tp = Path(args[0])
    if not tp.is_absolute():
        tp = _REPO_ROOT / tp
    if not tp.exists():
        if pool_count_mode:
            print("0")  # 文件不存在 → 池数 0，天花板不因它抬高
            return 0
        print(f"SKIP task 文件不存在: {tp}")
        return 1
    dj_ops = _task_dj_ops(tp)
    if pool_count_mode:
        print(phase2_pool_count(dj_ops))
        return 0
    eligible, reason = phase2_eligible(dj_ops)
    print(f"{'ELIGIBLE' if eligible else 'SKIP'} {reason}")
    return 0 if eligible else 1


if __name__ == "__main__":
    raise SystemExit(main())
