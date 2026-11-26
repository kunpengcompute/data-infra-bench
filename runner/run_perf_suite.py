"""
多模态数据工程性能基准套件 CLI 入口。

在基准架构中的角色：
- 解析 task JSON 与 engine 选择（daft_ray / datajuicer_native）；
- 合并 task.engine_overrides 与 CLI cluster_profile，构建 cluster_profile；
- 调用 resolve_task_input 解析输入，再分派到对应 engine runner；
- 将 metrics 与元数据序列化为 JSON 结果文件，供后续分析与对比。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from paths import outputs_dir, resolve_sim_path  # noqa: E402
from runner.dj_native import run_datajuicer_native  # noqa: E402
from runner.env_metadata import collect_env_metadata, rusage_delta, rusage_snapshot  # noqa: E402
from runner.input_loader import resolve_task_input  # noqa: E402
from runner.perf_lock import evaluate_perf_lock  # noqa: E402
from runner.ray_profile import apply_profile_parallelism, udf_concurrency_for  # noqa: E402
from runner.media_derived import configure_media_derived_run  # noqa: E402

# ⚠️ 不要在顶层 import pipeline_builder：它顶层 `import daft`，而 DJ baseline 跑在 xdj 环境里，
# 那里可以没有 daft（否则 ModuleNotFoundError，DJ 一条都跑不起来）。
# daft_ray 引擎入口内部延迟导入，两个环境各自只需要自己那套依赖。


def utc_now_iso() -> str:
    """返回当前 UTC 时间的 ISO 8601 字符串，用于结果 JSON 的 timestamp_utc 字段。"""
    return datetime.now(timezone.utc).isoformat()


def read_json(path: str) -> Dict[str, Any]:
    """读取 UTF-8 JSON 文件并返回字典。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(p: str) -> None:
    """确保目录存在（含父目录），不存在则递归创建。"""
    Path(p).mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class RunContext:
    """单次 benchmark run 的上下文标识，用于结果文件命名与追溯。"""

    run_id: str
    task_id: str
    engine_id: str
    out_dir: str


def _apply_profile_udf_concurrency(task: dict[str, Any], cluster_profile: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """档位固定 UDF 并发时，按本次实际打开的 actor 池数分配实例数。显式设置的环境变量优先。

    池数取自实际执行组（pipeline_builder.udf_actor_pools：融合块算一个池，原生表达式 mapper、向量 mapper、
    原生 MinHash 不开池），而不是原始步骤数；actor 总数仍不超过档位值，避免抢不到核而启动超时。
    """
    from runner.pipeline_builder import udf_actor_pools

    profile = dict(task.get("engine_overrides") or {})
    profile.update(cluster_profile or {})
    groups = udf_actor_pools(task.get("pipeline") or [], profile)
    pools = len(groups)
    rows = (task.get("input") or {}).get("rows")
    concurrency = udf_concurrency_for(pools, rows if isinstance(rows, int) else None)
    if concurrency is None:
        return None
    os.environ.setdefault("VOLC_UDF_CONCURRENCY", str(concurrency))
    os.environ.setdefault("VOLC_UDF_USE_PROCESS", "1")
    return {"mapper_pools": pools, "pool_groups": groups, "concurrency": int(os.environ["VOLC_UDF_CONCURRENCY"]),
            "use_process": os.environ["VOLC_UDF_USE_PROCESS"] == "1",
            "allocation": "actual execution groups; equal share of the profile's actor budget per pool"}


def _cluster_profile(task: Dict[str, Any], cli_profile: Dict[str, Any] | None) -> Dict[str, Any]:
    """
    合并默认 cluster 配置、task.engine_overrides 与 CLI 传入的 profile。

    默认 use_ray=True、ray_num_cpus=64、materialize_policy=end（生产-like lazy 模式）。
    """
    profile: Dict[str, Any] = {
        "use_ray": True,
        "ray_num_cpus": 64,
        "materialize_policy": "end",
    }
    profile.update(dict(task.get("engine_overrides") or {}))
    profile = apply_profile_parallelism(profile)
    if cli_profile:
        profile.update(cli_profile)
    return profile


def run_engine_daft_ray(
    task: Dict[str, Any],
    resolved_input: dict[str, Any],
    cluster_profile: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """daft_ray 引擎入口：调用 run_daft_text_pipeline 执行 Daft/Ray stand-in pipeline。"""
    if str(task.get("workload_kind") or "") == "relational_minhash_lsh_dedup":
        from runner.pipeline_b import run_pipeline_b

        return run_pipeline_b(task, resolved_input, cluster_profile=cluster_profile)

    from runner.pipeline_builder import run_daft_text_pipeline  # 延迟导入：见顶部注释

    pipeline = task.get("pipeline") or []
    if not pipeline:
        raise ValueError("task.pipeline must contain at least one operator step")
    return run_daft_text_pipeline(resolved_input, pipeline, cluster_profile=cluster_profile)


def run_engine_datajuicer_native(
    task: Dict[str, Any],
    resolved_input: dict[str, Any],
    cluster_profile: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """datajuicer_native 引擎入口：调用 run_datajuicer_native 执行 DJ DefaultExecutor。"""
    return run_datajuicer_native(task, resolved_input, cluster_profile=cluster_profile)


def run_task(
    task: Dict[str, Any],
    engine_id: str,
    cluster_profile: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    根据 engine_id 分派任务到对应 runner。

    先 resolve_task_input 统一解析输入，再调用具体 engine 实现。
    """
    resolved_input = resolve_task_input(task, cluster_profile)
    # 声明了冻结 bundle 的输入：仓库冻结记录缺失或任一组成项不符即拒绝运行（计时之外）
    from runner.fixture_bundle import enforce_for_task
    bundle = enforce_for_task(task, allow_unfrozen=bool((cluster_profile or {}).get("allow_unfrozen_fixture")))
    if engine_id == "daft_ray":
        metrics = run_engine_daft_ray(task, resolved_input, cluster_profile)
    elif engine_id == "datajuicer_native":
        metrics = run_engine_datajuicer_native(task, resolved_input, cluster_profile)
    else:
        raise ValueError(f"Unknown engine_id: {engine_id}")
    # file_manifest 的规模溯源必须始终写入：否则未放大时很难看出 task.rows
    # 是否真的驱动了输入，容易把固定启动时间误读为“大数据也一样快”。
    if isinstance(metrics, dict) and resolved_input.get("kind") == "file_manifest":
        metrics.setdefault("unique_input_rows", resolved_input.get("unique_rows"))
        metrics.setdefault("repeat_factor", resolved_input.get("repeat_factor"))
        metrics.setdefault("target_rows", resolved_input.get("target_rows"))
    if isinstance(metrics, dict) and bundle is not None:
        metrics["fixture_bundle"] = bundle
    if isinstance(metrics, dict):
        for key in ("input_fingerprint", "checksum_rollup", "modality"):
            if resolved_input.get(key) is not None:
                metrics.setdefault(key, resolved_input.get(key))
    return metrics


def _assert_no_silent_media_drop() -> None:
    """禁止 benchmark 以 VOLC_OFFICIAL_MEDIA_DROP_ERRORS=1 运行（设计裁定 2026-08-05）。

    该 env 会在官方媒体算子分支把"算子失败"静默转成"过滤掉"→ 重开静默丢行通道 →
    "0 行成功"被误当正常结果。benchmark 口径必须 loud fail,故设了就拒跑。
    """
    if os.environ.get("VOLC_OFFICIAL_MEDIA_DROP_ERRORS") == "1":
        raise SystemExit(
            "❌ 拒绝运行:VOLC_OFFICIAL_MEDIA_DROP_ERRORS=1 会在官方媒体算子重开静默丢行通道"
            "(坏输入被当合法过滤,'0 行成功'误当正常)。benchmark 须 loud fail —— 请 unset 后重跑。")


def main() -> None:
    """CLI 主函数：解析参数、执行 benchmark、写入结果 JSON。"""
    _assert_no_silent_media_drop()
    # 兜底(主控制在 bench_capture.sh)：CPU benchmark 默认关 CUDA，避免 torch 在 Ray worker 带
    # CUDA context 时 GIL 段错误。须在 daft/ray 起 worker 前设置，worker fork 时继承。VOLC_ALLOW_CUDA=1 放行。
    if os.environ.get("VOLC_ALLOW_CUDA", "0") != "1":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description="Multimodal data-engineering perf benchmark runner")
    ap.add_argument("--task", required=True, help="Path to task JSON")
    ap.add_argument(
        "--engine",
        required=True,
        choices=["daft_ray", "datajuicer_native"],
    )
    ap.add_argument("--out_dir", default=None, help="Output directory for result JSON")
    ap.add_argument("--cluster_profile", default=None, help="Optional cluster profile JSON string")
    ap.add_argument(
        "--perf_lock_profile",
        default=None,
        help="Optional performance lock profile: smoke / fair_e2e / scale / attribution / engine_best / JSON path",
    )
    args = ap.parse_args()

    task = read_json(str(resolve_sim_path(args.task)))
    task_id = task.get("task_id") or Path(args.task).stem
    run_id = str(uuid.uuid4())
    # 媒体 stand-in 的派生产物必须隔离到本次 benchmark run，避免预热或旧进程
    # 留下的 .dj_derived 文件被计时轮错误复用。Ray worker 在启动时继承此环境变量。
    out_dir = args.out_dir or str(outputs_dir() / "perf")
    ctx = RunContext(run_id=run_id, task_id=task_id, engine_id=args.engine, out_dir=out_dir)
    # 传入 Ray worker 的精确 run 目录：本轮结束时只清除此目录，不触碰源数据或别轮产物。
    configure_media_derived_run(out_dir, run_id=run_id)

    ensure_dir(ctx.out_dir)

    cli_profile: Dict[str, Any] | None = None
    if args.cluster_profile:
        try:
            cli_profile = json.loads(args.cluster_profile)
        except json.JSONDecodeError as e:
            ap.error(f"Invalid JSON in --cluster_profile: {e}")

    cluster_profile = _cluster_profile(task, cli_profile)
    perf_lock_profile = (
        args.perf_lock_profile
        or cluster_profile.get("perf_lock_profile")
        or os.environ.get("PERF_LOCK_PROFILE")
    )
    if perf_lock_profile:
        cluster_profile.setdefault("perf_lock_profile", perf_lock_profile)

    result: Dict[str, Any] = {
        "run_id": ctx.run_id,
        "timestamp_utc": utc_now_iso(),
        "task_id": ctx.task_id,
        "engine_id": ctx.engine_id,
        "status": "ok",
        "error": None,
        "code_version": {"repo": "joyagent-jdgenie-data_agent", "git_sha": None, "notes": None},
        "cluster_profile": cluster_profile,
        "task_spec": task,
        # Declarative comparison identity. Keep this beside the full task spec so
        # result packages can be paired without re-reading a mutable task file.
        # It is optional: legacy tasks remain valid benchmark inputs.
        "comparison": dict(task.get("comparison") or {}),
        "metrics": {
            "elapsed_s": None,
            "input_rows": 0,
            "output_rows": 0,
            "input_bytes": None,
            "output_bytes": None,
            "pipeline_ops": [],
            "stage_elapsed_s": [],
            "operator_timings": [],
            # op_boundaries:每算子相对 timeline_t0_epoch 的真实执行窗口 [start_offset_s,end_offset_s],
            # 供进程树采样器(epoch)按算子时间窗切片做 RSS/CPU 辅助归因。Daft per_op 已 emit;DJ 待补。
            "op_boundaries": [],
            "timeline_t0_epoch": None,
            "api_timings": {},
            "timing_breakdown": {},
            "impl": None,
            "runner_backend": None,
            "dataset_uri": None,
        },
        "resources": {},
        "perf_lock": None,
        # artifacts.profiling 由 bench_capture 写入:{perf_stat, flamegraph_svg, samples_jsonl, sampler_summary, ...}
        "artifacts": {},
    }

    env_meta = collect_env_metadata()
    result["code_version"]["git_sha"] = env_meta.get("git_sha")
    # P2-apply(默认开):active 标定规则的 derived 推荐接管缺省并行度。VOLC_PARALLELISM_APPLY=off 显式关。
    # 显式 task/sweep 参数恒优先;未标定结构(generic_row/keyframe draft)→ system_default,不接管;arch 传真值(into 是 arch-scoped)。永不抛。
    from runner.parallelism_apply import apply_enabled_rules, apply_parallelism
    from runner.parallelism_shadow import parallelism_shadow as _pshadow
    _apply_rec = (_pshadow(task, cluster_profile, ctx.engine_id, env_meta.get("arch")) or {}).get("recommended")
    cluster_profile, result["parallelism_apply"] = apply_parallelism(
        cluster_profile, _apply_rec, enabled=apply_enabled_rules())
    if ctx.engine_id == "daft_ray":
        result["udf_parallelism"] = _apply_profile_udf_concurrency(task, cluster_profile)
    _ru_before = rusage_snapshot()
    try:
        metrics = run_task(task, ctx.engine_id, cluster_profile)
        result["metrics"].update(metrics)
    except Exception as e:
        result["status"] = "failed"
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        # resources.arch 顶层保留(compare_engines 靠它判架构);env/rusage 为 L1 元数据+下界。
        result["resources"] = {
            "arch": env_meta.get("arch"),
            "env": env_meta,
            "rusage": rusage_delta(_ru_before, rusage_snapshot()),
        }
        if perf_lock_profile:
            result["perf_lock"] = evaluate_perf_lock(
                perf_lock_profile,
                cluster_profile=cluster_profile,
                task=task,
                task_path=args.task,
                engine_id=ctx.engine_id,
                mode=os.environ.get("PERF_LOCK_MODE", "timing"),
                result=result,
                env_meta=env_meta,
            )
        # P2 shadow:记录并行度策略推荐 vs 实际用值(观测,不改执行;单层路径)。永不抛。
        from runner.parallelism_shadow import parallelism_shadow
        result["parallelism_shadow"] = parallelism_shadow(
            task, cluster_profile, ctx.engine_id, env_meta.get("arch"))

    # GPU/NPU mock provenance(Mock 规范 §三.2):run 级声明本条 pipeline 里哪些算子是 mock 替身
    # (目标模型/版本/时延模式),报告据此标注、不得简称"模型已跑通"。纯真实链(core/PDF)→
    # has_mock=False,不误标。从 pipeline 步骤(含 params)派生,与运行成败无关,故置于写盘前恒执行。
    from ops.mock_provenance import mock_manifest
    from registry import step_dj_ops
    result["mock_provenance"] = mock_manifest(
        [{**s, "dj_ops": step_dj_ops(s)} for s in (task.get("pipeline") or [])]
    )

    out_path = os.path.join(ctx.out_dir, f"{ctx.task_id}__{ctx.engine_id}__{ctx.run_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(out_path)
    # task 级失败要让调用方（harness / CI）能感知：结果 JSON 已写好用于排障，
    # 但进程以非零退出，避免失败跑数被当成完成。
    if result["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
