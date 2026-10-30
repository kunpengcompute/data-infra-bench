"""可执行 Benchmark Spec 编译器(C2,设计裁定 2026-07-30)。

把现有事实源(task = pipeline 组成、registry.OperatorMeta = 算子元数据、op_source_policy = 来源、
parallelism_policy = 结构分类)编译成统一 Spec,展开层级:

    业务 Pipeline → 业务阶段/业务算子 → 实际执行算子 → 微操作标签 → 资源形状

约束(设计):
- **不新建第二套算子注册表**:算子元数据全取自 registry.OPERATOR_CATALOG(OperatorMeta);
  业务阶段/微操作标签已扩为 OperatorMeta 的可选字段(registry._BUSINESS_META 合并进去)。
- 结构分类复用 parallelism_policy.pipeline_spec_from_steps + classify_axis,不重写。
- 微操作是**可审计标签**,不是独立耗时(本轮只编标签,不拆虚构耗时)。
- 未知 dj_ops / 缺业务元数据 / 层级无法解析 → **loud fail**。
- 本轮不改 task 语义、不改运行结果 schema、不解封 perf、不把 spec 指纹写进运行产物。

输出稳定、可排序、可 diff(dict 键排序 + 算子按 task 顺序 + micro_ops 保序)。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CLASSIFICATION = _REPO_ROOT / "configs" / "pipeline_classification.json"
_LAYERS = ("core_business", "framework_parity", "engine_best")   # 14 条(排除 legacy_debug_prefixes)


def _load_classification() -> dict[str, list[str]]:
    return json.loads(_CLASSIFICATION.read_text())


def all_pipeline_ids() -> list[str]:
    cls = _load_classification()
    ids: list[str] = []
    for layer in _LAYERS:
        ids.extend(cls.get(layer) or [])
    return ids


def _layer_of(pipeline_id: str, cls: dict[str, list[str]]) -> str:
    for layer in _LAYERS:
        if pipeline_id in (cls.get(layer) or []):
            return layer
    raise ValueError(f"pipeline {pipeline_id!r} 不在 14 条分层(core/parity/engine_best)内")


def _modality_of(pipeline_id: str) -> str:
    """从 pipeline_id 确定性解析模态;无法解析 → loud fail。"""
    pid = pipeline_id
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
    """编译单条 pipeline 的可执行 Spec。未知算子/缺元数据/层级无法解析 → loud fail。"""
    from registry import OPERATOR_CATALOG
    cls = _load_classification()
    layer = _layer_of(pipeline_id, cls)
    modality = _modality_of(pipeline_id)
    task_path = _REPO_ROOT / "tasks" / f"{pipeline_id}.json"
    if not task_path.exists():
        raise FileNotFoundError(f"pipeline {pipeline_id!r} 缺 task 文件: {task_path}")
    steps = json.loads(task_path.read_text()).get("pipeline") or []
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
            "business_operator": meta.las_name,        # 业务算子(火山对应名)
            "business_stage": meta.business_stage,      # 业务阶段
            "category": meta.category,                  # mapper/filter/join/deduplicator/structural/sink
            "micro_ops": list(meta.micro_ops),          # 微操作**标签**(非独立耗时)
            "resource_shape": list(meta.resource_shape),  # 资源形状(cpu/io/model/gpu)
            "barrier": meta.barrier,
            "source": _op_source(dj),                   # 来源(daft 实现态 / 是否 stub)
        })
    return {
        "spec_version": "c2.v1",
        "pipeline_id": pipeline_id,
        "layer": layer,
        "modality": modality,
        "n_operators": len(operators),
        "structural": _structural(steps),
        "operators": operators,
    }


def compile_all() -> dict[str, Any]:
    """编译全部 14 条;任一条失败即抛(全覆盖 + loud fail)。"""
    specs = {pid: compile_pipeline_spec(pid) for pid in all_pipeline_ids()}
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
    """C2 第二小步(设计裁定 2026-07-30):把**已有** operator_timings 按 order+dj_ops 回挂到 Spec 的执行算子。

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
