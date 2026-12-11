"""从公开用例清单、任务文件和算子注册表生成 Benchmark Spec。

结构分类复用 `parallelism_policy`。微操作作为标签输出，实测耗时按执行算子记录。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from runner.primary_launch import load_inventory

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CLASSIFICATION = _REPO_ROOT / "configs" / "pipeline_classification.json"
_LAYERS = ("core_business", "framework_parity", "engine_best", "specialized")


def _load_classification() -> dict[str, list[str]]:
    return json.loads(_CLASSIFICATION.read_text(encoding="utf-8"))


def all_pipeline_ids() -> list[str]:
    return [Path(row["task"]).stem for row in load_inventory()]


def _layer_of(pipeline_id: str, cls: dict[str, list[str]]) -> str:
    for layer in _LAYERS:
        if pipeline_id in (cls.get(layer) or []):
            return layer
    raise ValueError(f"pipeline {pipeline_id!r} 未在用例分类中登记")


def _modality_of(pipeline_id: str) -> str:
    """从 pipeline_id 确定性解析模态;无法解析 → loud fail。"""
    pid = pipeline_id
    if "lance_vector_search" in pid:
        return "vector"
    if "ad_" in pid or "nuscenes" in pid:
        return "ad"
    for key in ("text", "audio", "video", "image", "pdf"):
        if key in pid:
            return key
    raise ValueError(f"无法解析 pipeline 模态: {pipeline_id!r}(名字不含 text/audio/video/image/pdf/ad)")


def _op_source(dj_ops: str) -> dict[str, Any]:
    from runner.op_source_policy import is_stub_op, source_for
    s = source_for(dj_ops)
    return {"daft_impl": s.daft, "dj_baseline": s.dj_baseline, "is_stub": bool(is_stub_op(dj_ops)),
            "needs_v2": bool(s.needs_v2)}


def _structural(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """复用 parallelism_policy 的结构分类(单层视角);不重写。仅 pipeline 级摘要。"""
    from registry import OPERATOR_CATALOG
    from runner.parallelism_policy import Engine, classify_axis, pipeline_spec_from_steps
    spec = pipeline_spec_from_steps(steps, is_two_layer=False, catalog=OPERATOR_CATALOG)
    c = classify_axis(spec, Engine.DAFT_RAY)
    return {"primary_axis": c.axis.value,
            "workload_kind": c.workload_kind.value if c.workload_kind else None,
            "flags": sorted(c.flags), "concurrable_mapper_pools": int(c.concurrable_mapper_pools)}


def compile_pipeline_spec(pipeline_id: str) -> dict[str, Any]:
    """按任务文件名编译公开用例的 Spec。"""
    for row in load_inventory():
        if Path(row["task"]).stem == pipeline_id:
            return _compile_spec(row)
    raise ValueError(f"任务 {pipeline_id!r} 未在公开用例清单中登记")


def compile_case_spec(case_id: str) -> dict[str, Any]:
    """按业务用例编号编译 Spec，沿用统一入口登记的任务版本。"""
    for row in load_inventory():
        if row["case_id"] == case_id:
            return _compile_spec(row)
    raise ValueError(f"未知公开用例 {case_id!r}")


def _compile_spec(row: dict[str, Any]) -> dict[str, Any]:
    from registry import OPERATOR_CATALOG
    task_path = _REPO_ROOT / row["task"]
    pipeline_id = task_path.stem
    layer = _layer_of(pipeline_id, _load_classification())
    modality = _modality_of(pipeline_id)
    if not task_path.exists():
        raise FileNotFoundError(f"pipeline {pipeline_id!r} 缺 task 文件: {task_path}")
    steps = json.loads(task_path.read_text(encoding="utf-8")).get("pipeline") or []
    if not steps:
        raise ValueError(f"pipeline {pipeline_id!r} 无算子步骤")

    operators: list[dict[str, Any]] = []
    for order, step in enumerate(steps):
        dj = step.get("dj_ops")
        if not dj:
            raise ValueError(f"{pipeline_id} 第 {order} 步缺 dj_ops: {step}")
        meta = OPERATOR_CATALOG.get(dj)
        if meta is None:
            raise KeyError(f"{pipeline_id} 未知执行算子 dj_ops={dj!r}(不在 OPERATOR_CATALOG)")
        if not meta.business_stage or not meta.micro_ops:
            raise ValueError(f"算子 {dj!r} 缺业务元数据(business_stage/micro_ops);补 registry._BUSINESS_META")
        operators.append({
            "order": order,
            "execution_op": dj,                       # 实际执行算子
            "business_operator": meta.las_name,        # 业务算子名(las_name)
            "business_stage": meta.business_stage,      # 业务阶段
            "category": meta.category,                  # mapper/filter/join/deduplicator/structural/sink
            "micro_ops": list(meta.micro_ops),          # 微操作**标签**(非独立耗时)
            "resource_shape": list(meta.resource_shape),  # 资源形状(cpu/io/model/gpu)
            "barrier": meta.barrier,
            "source": _op_source(dj),                   # 来源(daft 实现态 / 是否 stub)
        })
    return {
        "spec_version": "c2.v1",
        "case_id": row["case_id"],
        "pipeline_id": pipeline_id,
        "task": row["task"],
        "layer": layer,
        "modality": modality,
        "n_operators": len(operators),
        "structural": _structural(steps),
        "operators": operators,
    }


def compile_all() -> dict[str, Any]:
    """编译统一入口登记的全部业务用例。"""
    specs = {Path(row["task"]).stem: _compile_spec(row) for row in load_inventory()}
    # 汇总:各业务阶段/微操作/资源形状的算子计数(可 diff 的稳定摘要)
    stage_counts: dict[str, int] = {}
    micro_counts: dict[str, int] = {}
    for spec in specs.values():
        for op in spec["operators"]:
            stage_counts[op["business_stage"]] = stage_counts.get(op["business_stage"], 0) + 1
            for mo in op["micro_ops"]:
                micro_counts[mo] = micro_counts.get(mo, 0) + 1
    return {
        "spec_version": "c2.v1",
        "n_pipelines": len(specs),
        "pipelines": specs,
        "summary": {
            "business_stage_op_counts": dict(sorted(stage_counts.items())),
            "micro_op_label_counts": dict(sorted(micro_counts.items())),
        },
    }


def attach_operator_timings(spec: dict[str, Any], operator_timings: list[dict[str, Any]]) -> dict[str, Any]:
    """C2 第二小步:把**已有** operator_timings 按 order+dj_ops 回挂到 Spec 的执行算子。

    每条 timing 形如 {dj_ops, elapsed_s, order}(runner/timing_utils 产)。只展示**已有执行算子耗时**,
    **不拆分虚构的微操作耗时**;order+dj_ops 双对齐防错挂;缺/不匹配 → 该算子 elapsed_s=None(不编造)。
    """
    by_order = {int(t["order"]): t for t in (operator_timings or []) if "order" in t}
    ops_out = []
    for op in spec["operators"]:
        t = by_order.get(int(op["order"]))
        elapsed = float(t["elapsed_s"]) if (t is not None and t.get("dj_ops") == op["execution_op"]
                                            and "elapsed_s" in t) else None
        ops_out.append({**op, "elapsed_s": elapsed})   # 只挂执行算子级耗时,micro_ops 仍是标签
    out = {**spec, "operators": ops_out,
           "timings_attached": any(o["elapsed_s"] is not None for o in ops_out)}
    return out


def to_stable_json(obj: Any) -> str:
    """稳定序列化:键排序、缩进、ensure_ascii=False → 可 diff。"""
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)
