"""并行度策略 shadow 集成(P2 第一步):**只计算并记录**策略推荐,不改变执行参数。

口径(设计裁定 2026-07-22):shadow → 观测策略推荐 vs 实际用值,攒信心;apply(逐条 ratify)才接管默认。
本层有 IO(load policy)+ 归一化,与纯 resolver 分开;**永不抛异常**——shadow 坏了不能坏跑数。
"""
from __future__ import annotations

import os
from typing import Any, Mapping


def _is_single_layer_media_object_task(task: Mapping[str, Any]) -> bool:
    """单层 audio/video 链仍有对象级 ffmpeg/decode 重活，不能按普通 rows 回退。

    两层 runner 会显式传 ``object_stage``/``fanout``，本判定只覆盖经
    ``run_perf_suite`` 进入的单层路径，使其复用已激活的
    ``object_partitions_media_v1``，而不是错误套用通用文本行级规则。
    """
    modality = str((task.get("input") or {}).get("modality") or "").lower()
    if modality not in {"audio", "video"}:
        return False
    for step in task.get("pipeline") or []:
        name = str(step.get("dj_ops") or step.get("op_id") or "")
        if name.startswith(("audio_", "video_")) or "ffmpeg" in name:
            return True
    return False


def parallelism_shadow(
    task: Mapping[str, Any],
    cluster_profile: Mapping[str, Any] | None,
    engine_id: str,
    arch: str | None,
    *,
    is_two_layer: bool = False,
    policy=None,
    fanout: Mapping[str, Any] | None = None,
    object_stage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """算策略推荐的 ParallelismDecision + 与实际用值对照,写进结果元数据(观测,不改执行)。

    - 单层(默认):数据单位=rows,取 task.input.rows;actual 记 into_partitions 等。
    - 两层媒体 fanout 层:传 ``fanout={'unit':'segments'|'objects','units':int,'actual_partitions':int}``,
      按该单位算 media_fanout_* 规则推荐,并与实际 fanout 分区对照(cpu_budget 取整机核数)。
    - 两层媒体**对象层**:传 ``object_stage={'units':对象数,'actual_partitions':int}``,
      路由到 into_partitions + media_object(object_partitions_media_v1),对照实际 object 分区。

    失败一律吞成 {"mode":"shadow_error",...},绝不影响跑数。
    """
    try:
        from runner.parallelism_policy import (
            DataSize, Engine, PipelineSpec, Source, Unit, WorkloadKind,
            load_parallelism_policy, pipeline_spec_from_steps, resolve_parallelism,
        )
        cp = dict(cluster_profile or {})
        eng = Engine(engine_id) if engine_id in (e.value for e in Engine) else Engine.DAFT_RAY
        two_layer = is_two_layer or bool(fanout) or bool(object_stage)
        kind = None
        if not object_stage and not fanout and _is_single_layer_media_object_task(task):
            # 单层媒体：对象数=任务输入对象数，主轴仍是 into_partitions；这不是 fanout。
            cpu = int(cp.get("ray_num_cpus") or os.cpu_count() or 1)
            rows = (task.get("input") or {}).get("rows")
            ds = (DataSize(Unit.OBJECTS, int(rows), Source.MANIFEST)
                  if isinstance(rows, int) and rows >= 0
                  else DataSize(Unit.OBJECTS, None, Source.UNKNOWN))
            kind = WorkloadKind.MEDIA_OBJECT
            spec = PipelineSpec((), is_two_layer=True, two_layer_stage="object")
            dec = resolve_parallelism(spec, ds, cpu, policy or load_parallelism_policy(),
                                      engine=eng, arch=arch, workload_kind=kind)
            return {
                "mode": "shadow_observe_only",
                "recommended": {
                    "axis": dec.axis.value, "value": dec.value, "source": dec.source.value,
                    "rule_id": dec.rule_id, "stage_kind": dec.stage_kind.value,
                    "data_unit": ds.unit.value, "data_value": ds.value, "cpu_budget": cpu,
                    "reason": dec.reason, "warnings": list(dec.warnings),
                    "exceeds_structural_recommendation": dec.exceeds_structural_recommendation,
                },
                "actual": {"into_partitions": cp.get("into_partitions"),
                           "ray_num_cpus": cp.get("ray_num_cpus"), "dj_np": cp.get("dj_np")},
                "note": "shadow:单层媒体对象阶段按 object_partitions_media_v1 推导；显式 task/sweep 参数优先",
            }
        if object_stage:
            # 两层对象层:into_partitions 轴,workload_kind=media_object,单位=对象数
            cpu = int(cp.get("ray_num_cpus") or os.cpu_count() or 1)
            val = object_stage.get("units")
            ds = (DataSize(Unit.OBJECTS, int(val), Source.MANIFEST) if isinstance(val, int) and val >= 0
                  else DataSize(Unit.OBJECTS, None, Source.UNKNOWN))
            kind = WorkloadKind.MEDIA_OBJECT
            spec = PipelineSpec((), is_two_layer=True, two_layer_stage="object")
            dec = resolve_parallelism(spec, ds, cpu, policy or load_parallelism_policy(),
                                      engine=eng, arch=arch, workload_kind=kind)
            return {
                "mode": "shadow_observe_only",
                "recommended": {
                    "axis": dec.axis.value, "value": dec.value, "source": dec.source.value,
                    "rule_id": dec.rule_id, "stage_kind": dec.stage_kind.value,
                    "data_unit": ds.unit.value, "data_value": ds.value, "cpu_budget": cpu,
                    "reason": dec.reason, "warnings": list(dec.warnings),
                    "exceeds_structural_recommendation": dec.exceeds_structural_recommendation,
                },
                "actual": {"object_partitions": object_stage.get("actual_partitions")},
                "note": "shadow:仅记录对象层策略推荐,未改变执行(apply 阶段接管默认;显式参恒优先)",
            }
        if fanout:
            # 两层 media:cpu_budget 取实际 ray 预算或整机核数(未显式限时=整机);按 workload_kind 路由
            cpu = int(cp.get("ray_num_cpus") or os.cpu_count() or 1)
            u = Unit(str(fanout.get("unit")))
            val = fanout.get("units")
            ds = (DataSize(u, int(val), Source.MANIFEST) if isinstance(val, int) and val >= 0
                  else DataSize(u, None, Source.UNKNOWN))
            if fanout.get("workload_kind"):
                kind = WorkloadKind(str(fanout["workload_kind"]))
        else:
            cpu = int(cp.get("ray_num_cpus") or cp.get("dj_np") or 1)
            rows = (task.get("input") or {}).get("rows")
            ds = (DataSize(Unit.ROWS, int(rows), Source.MANIFEST) if isinstance(rows, int) and rows >= 0
                  else DataSize(Unit.ROWS, None, Source.UNKNOWN))
        spec = pipeline_spec_from_steps(task.get("pipeline") or [], is_two_layer=two_layer)
        dec = resolve_parallelism(spec, ds, cpu, policy or load_parallelism_policy(),
                                  engine=eng, arch=arch, workload_kind=kind)
        actual = ({"fanout_partitions": fanout.get("actual_partitions")} if fanout else {
            "into_partitions": cp.get("into_partitions"), "ray_num_cpus": cp.get("ray_num_cpus"),
            "dj_np": cp.get("dj_np"), "udf_concurrency_env": os.environ.get("VOLC_UDF_CONCURRENCY")})
        return {
            "mode": "shadow_observe_only",
            "recommended": {
                "axis": dec.axis.value, "value": dec.value, "source": dec.source.value,
                "rule_id": dec.rule_id, "stage_kind": dec.stage_kind.value,
                "data_unit": ds.unit.value, "data_value": ds.value, "cpu_budget": cpu,
                "reason": dec.reason, "warnings": list(dec.warnings),
                "exceeds_structural_recommendation": dec.exceeds_structural_recommendation,
            },
            "actual": actual,
            "note": "shadow:仅记录策略推荐,未改变执行参数(apply 阶段才逐条接管默认;显式 task/sweep 参恒优先)",
        }
    except Exception as e:  # noqa: BLE001 — shadow 绝不能坏跑数
        return {"mode": "shadow_error", "error": f"{type(e).__name__}: {e}"}
