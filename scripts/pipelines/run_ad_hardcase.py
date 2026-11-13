#!/usr/bin/env python3
"""跑 AD 多传感器危险场景挖掘 pipeline（pipeline_ad_hardcase_nuscenes，A–I 九阶段）→ Lance 表 + 分阶段指标 + golden run_result。

前置（一次性）：
    export VOLC_NUSC_ROOT=<nuScenes 根，含 v1.0-trainval/ samples/>
    python scripts/data/build_nusc_tables_lance.py            # → $VOLC_DE_BENCH_ROOT/fixtures/nusc_tables/v1.0-trainval

    python scripts/data/freeze_ad_hardcase_sensors.py --tier s10   # 每档一次：冻结传感器文件 manifest

跑（--tier 取已提交分档 configs/ad_hardcase_scene_tiers.json：s10 / s100 / all）::

    python scripts/pipelines/run_ad_hardcase.py --tier s10 --use-ray --ray-num-cpus 32 \\
        --out-dir $OUT/ad_hardcase --result-json $OUT/ad_hardcase_result.json --metrics-json $OUT/ad_hardcase_metrics.json

--no-model 跑"无模型的几何+索引基线"（跳过 H 描述/Embedding 与 I 向量检索），默认跑"完整模型增强链"。
全进程树峰值 RSS/CPU/硬件计数器用 scripts/capture/bench_capture.sh 包裹本命令采集。
Rust 占比 perf 归因用单机 native runner（去掉 --use-ray）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# 同 bench_capture.sh 的线程钉死口径：必须在 numpy 首次 import 前设。OpenBLAS 线程池调用后自旋
# (blas_thread_server)，不钉时会吃掉大量进程 CPU 采样，Rust 占比归因失真。显式设置优先。
_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")   # 与 bench_capture.sh / perf_lock 要求一致
for _k in _THREAD_ENV:
    os.environ.setdefault(_k, "1")


def _resolve_tables_dir(arg: str | None) -> Path:
    from paths import resolve_data_path
    if arg:
        return Path(resolve_data_path(arg))
    base = Path(resolve_data_path("fixtures/nusc_tables"))
    found = sorted(p.parent for p in base.glob("*/_manifest.json"))
    if len(found) != 1:
        raise SystemExit(f"--tables-dir 未给且 {base} 下 nuScenes 表集数={len(found)}（需恰 1 个）：{found}")
    return found[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="AD hardcase mining (nuScenes, Daft native + 3 UDF)")
    ap.add_argument("--tables-dir", default=None, help="build_nusc_tables_lance 产物目录（默认唯一的 fixtures/nusc_tables/*）")
    ap.add_argument("--nusc-root", default=None, help="nuScenes 根（传感器文件；默认 VOLC_NUSC_ROOT / $DE/raw/extracted/nuscenes）")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tier", required=True, help="已提交 scene 分档：s10 / s100 / all")
    ap.add_argument("--scope-config", default=None, help="分档清单（默认 configs/ad_hardcase_scene_tiers.json）")
    ap.add_argument("--verify-sensors", choices=("sha", "size"), default="sha",
                    help="计时前按 sensor manifest 复核：sha=逐文件 sha256（默认，证据档）/ size=只比字节数")
    ap.add_argument("--verify-workers", type=int, default=16)
    ap.add_argument("--no-model", action="store_true", help="无模型的几何+索引基线（跳过 H 与 I 的向量检索）")
    ap.add_argument("--camera-backend", choices=("numpy", "native"), default=None,
                    help="相机投影后端（默认 VOLC_HC_CAMERA_BACKEND 或 native）")
    ap.add_argument("--checkpoint-uri", default=None,
                    help="I 阶段回归集增量 checkpoint（LAS anti_join 已导出键表）；缺省用本次 out-dir 内的新表")
    ap.add_argument("--cache-state", choices=("cold", "warm", "unknown"), default="unknown",
                    help="本次页缓存冷热状态（文档要求记录；程序无法自测，由跑数人声明）")
    ap.add_argument("--perf-lock-profile", default="attribution", help="configs/perf_lock/<profile>.json")
    ap.add_argument("--partitions", type=int, default=None, help="大表 into_partitions 数（数据并行旋钮）")
    ap.add_argument("--use-ray", action="store_true", help="daft_ray（正式跑数）；不加 = 单机 native runner（perf 归因）")
    ap.add_argument("--ray-num-cpus", type=int, default=None)
    ap.add_argument("--result-json", default=None, help="golden run_result（check_golden_acceptance --core-set deep_extension）")
    ap.add_argument("--skip-stage-i", action="store_true",
                    help="显式候选 pipeline_ad_hardcase_core@v1：只跑 A–H（+J），不跑 I；I 用 run_ad_hardcase_query.py 另行完成。"
                         "默认不加 = v1 原样 inline 跑 A–I")
    ap.add_argument("--metrics-json", default=None)
    args = ap.parse_args()
    if args.skip_stage_i and args.checkpoint_uri:
        ap.error("--skip-stage-i 不跑 I，不接受 --checkpoint-uri（checkpoint 属于 run_ad_hardcase_query.py）")

    # H 阶段 embedding UDF 跑在独立进程（避 torch×Daft Rust 线程段错误），模型在窗口内重新加载；
    # 加载探针须在 Ray 启动前设好才能被 worker 及其子进程继承（runner 用它把加载与推理分开计时）
    os.environ.setdefault("VOLC_MODEL_LOAD_DIAG", "1")
    os.environ.setdefault("VOLC_MODEL_LOAD_DIAG_FILE",
                          str(Path(args.out_dir).resolve() / "_work" / "model_load_diag.jsonl"))
    import daft
    if args.use_ray:  # 必须在任何 daft 执行前设 RayRunner（同 run_two_layer_video）
        from runner.ray_profile import effective_ray_cpus, ray_init_args
        ray_cpus = effective_ray_cpus(args.ray_num_cpus)
        if ray_cpus:
            import ray
            if ray.is_initialized() and int(ray.cluster_resources().get("CPU", 0) or 0) > ray_cpus:
                ray.shutdown()
            if not ray.is_initialized():
                ray.init(address="local", ignore_reinit_error=True, include_dashboard=False, **ray_init_args(ray_cpus))
            daft.set_runner_ray()
        else:
            daft.set_runner_ray(address="local")
    else:
        daft.set_runner_native()
        if args.partitions:   # native runner 下 into_partitions 是 no-op（Daft 自己按 morsel 并行），不假装生效
            print(f"[ad-hardcase] native runner 忽略 --partitions={args.partitions}")
            args.partitions = None

    from ops.ad_ops import _resolve_nusc_root
    from runner.ad_hardcase import DEFAULT_SCOPE_CONFIG, run_ad_hardcase

    metrics = run_ad_hardcase(str(_resolve_tables_dir(args.tables_dir)), args.out_dir,
                              nusc_root=_resolve_nusc_root(args.nusc_root), tier=args.tier,
                              scope_config=args.scope_config or DEFAULT_SCOPE_CONFIG,
                              verify_sensors=args.verify_sensors, verify_workers=args.verify_workers,
                              partitions=args.partitions, model_chain=not args.no_model,
                              checkpoint_uri=args.checkpoint_uri, camera_backend=args.camera_backend,
                              run_stage_i=not args.skip_stage_i)
    metrics["runner"] = "daft_ray" if args.use_ray else "daft_native"
    metrics["ray_num_cpus"] = args.ray_num_cpus
    metrics["thread_env"] = {k: os.environ.get(k) for k in _THREAD_ENV}
    metrics["cache_state"] = args.cache_state
    from runner.perf_lock import evaluate_perf_lock
    pid = "pipeline_ad_hardcase_core" if args.skip_stage_i else "pipeline_ad_hardcase_nuscenes"
    task_path = f"tasks/{pid}.json"
    metrics["perf_lock"] = evaluate_perf_lock(
        args.perf_lock_profile, cluster_profile={"ray_num_cpus": args.ray_num_cpus, "partitions": args.partitions},
        task=json.loads((_REPO_ROOT / task_path).read_text(encoding="utf-8")), task_path=task_path,
        engine_id=metrics["runner"], mode="timing",
        result={"status": "ok", "metrics": {"output_rows": metrics["summary"]["n_events"]}})
    metrics["run_result"]["perf_lock"] = {k: metrics["perf_lock"].get(k) for k in ("profile", "status")}
    if args.result_json:
        Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.result_json).write_text(json.dumps(
            {pid: metrics["run_result"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.metrics_json:
        Path(args.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_json).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = {k: metrics[k] for k in ("dataset_version", "tier", "n_scenes", "runner", "partitions", "model_chain",
                                     "stage_s", "total_e2e_s", "peak_rss_mb", "sensor_manifest")}
    brief["perf_lock_status"] = metrics["perf_lock"]["status"]
    brief["summary"] = metrics["summary"]
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
