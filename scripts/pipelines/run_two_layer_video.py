#!/usr/bin/env python3
"""跑一条两层 video pipeline（object → fan-out → derived），产出 video_frames Lance。

设计 0703 口径 ④：把 video_clip_etl_canonical / video_vectorize_cpu 的 CPU 链拆成
对象层 + fan-out + 派生层三段执行，写一张派生 video_frames Lance，打印 per-parent frame count
和三段计时。不重写 media_objects（冻结输入），不跑 GPU aesthetics/caption。

用法::

    python scripts/pipelines/run_two_layer_video.py \\
        --task tasks/video_vectorize_cpu.json \\
        --objects-lance $DE/fixtures/canonical/msrvtt_video.lance \\
        --segments-out  $DE/fixtures/canonical/msrvtt_video_frames.lance \\
        --spec '{"strategy":"keyframe"}' --frame-height 224 --frame-width 224

  --objects-lance 不给时用 task.input.path（canonical objects Lance）。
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


def main() -> int:
    ap = argparse.ArgumentParser(description="run two-layer video pipeline -> video_frames Lance")
    ap.add_argument("--task", required=True, help="video task JSON（取其 pipeline / 默认 objects Lance）")
    ap.add_argument("--objects-lance", default=None, help="canonical video objects Lance（默认取 task.input.path）")
    ap.add_argument("--segments-out", required=True, help="派生 video_frames Lance 输出路径")
    ap.add_argument("--spec", default='{"strategy":"keyframe"}', help="segmentation spec JSON")
    ap.add_argument("--frame-height", type=int, default=224)
    ap.add_argument("--frame-width", type=int, default=224)
    ap.add_argument("--video-field", default="file_path")
    ap.add_argument("--fanout-partitions", type=int, default=None,
                    help="keyframe 抽帧前对象层分区数；不给时 apply 开且有 active keyframe 规则才接管,否则不额外分区")
    ap.add_argument("--object-partitions", type=int, default=None,
                    help="对象层分区数（消 object_stage 串行地板）；仅 --use-ray 生效，默认不分区（A/B 基线）")
    ap.add_argument("--use-ray", action="store_true", help="RayRunner(真分区);不给=NativeRunner 串行")
    ap.add_argument("--ray-num-cpus", type=int, default=None, help="strict 机器模式：硬限 Ray 核预算")
    ap.add_argument("--json-out", default=None, help="metrics JSON 输出路径(供 bench 聚合)")
    args = ap.parse_args()

    task = json.loads(Path(_REPO_ROOT / args.task).read_text())
    from runner.media_derived import configure_media_derived_run
    configure_media_derived_run(Path(args.segments_out).parent)
    pipeline = task.get("pipeline") or []
    from runner.ray_profile import apply_profile_parallelism
    overrides = apply_profile_parallelism(task.get("engine_overrides"))
    use_ray = args.use_ray or bool(overrides.get("use_ray"))
    ray_num_cpus = args.ray_num_cpus or overrides.get("ray_num_cpus")
    object_partitions = (args.object_partitions if args.object_partitions is not None
                         else overrides.get("into_partitions"))
    fanout_partitions = (args.fanout_partitions if args.fanout_partitions is not None
                         else overrides.get("fanout_partitions"))
    objects_lance = args.objects_lance
    if not objects_lance:
        inp = task.get("input") or {}
        rel = inp.get("path")
        if not rel:
            ap.error("task.input.path 缺失，需显式 --objects-lance")
        from paths import resolve_data_path
        objects_lance = str(resolve_data_path(rel))

    if use_ray:  # 必须在任何 daft 执行前设 RayRunner（与 run_two_layer_video_segments 同模式）
        import daft
        from runner.ray_profile import effective_ray_cpus, ray_init_args
        ray_cpus = effective_ray_cpus(ray_num_cpus)
        if ray_cpus:
            import ray
            if ray.is_initialized() and int(ray.cluster_resources().get("CPU", 0) or 0) > ray_cpus:
                ray.shutdown()
            if not ray.is_initialized():
                ray.init(address="local", ignore_reinit_error=True, include_dashboard=False, **ray_init_args(ray_cpus))
            daft.set_runner_ray()
        else:
            daft.set_runner_ray(address="local")

    from runner.two_layer_pipeline import run_two_layer_video

    metrics = run_two_layer_video(
        objects_lance, pipeline, json.loads(args.spec), args.segments_out,
        video_field=args.video_field, frame_height=args.frame_height, frame_width=args.frame_width,
        fanout_partitions=fanout_partitions, use_ray=use_ray,
        object_partitions=object_partitions,
    )
    # P2 shadow:keyframe 帧派生策略推荐 vs 实际(观测,不改执行)。永不抛。
    import platform
    from runner.parallelism_shadow import parallelism_shadow
    _pi = metrics.get("parallel_info") or {}
    metrics["parallelism_shadow"] = parallelism_shadow(
        task, {"ray_num_cpus": ray_num_cpus}, "daft_ray", platform.machine(),
        fanout={"unit": "objects", "units": metrics.get("object_rows_in"), "workload_kind": "keyframe_frames",
                "actual_partitions": _pi.get("fanout_partitions_actual")})
    _op = metrics.get("object_parallel") or {}
    metrics["parallelism_shadow_object"] = parallelism_shadow(
        task, {"ray_num_cpus": ray_num_cpus}, "daft_ray", platform.machine(),
        object_stage={"units": metrics.get("object_rows_in"),
                      "actual_partitions": _op.get("object_partitions_actual")})
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[two-layer-video] metrics:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"[two-layer-video] per-parent frame count: {metrics['per_parent_counts']}")
    print(f"[two-layer-video] object {metrics['object_rows_surviving']}/{metrics['object_rows_in']} survived, "
          f"{metrics['derived_rows']} derived frames -> {metrics['segments_uri']}")
    print(f"[two-layer-video] stages: object={metrics['object_stage_s']}s "
          f"fanout={metrics['fanout_stage_s']}s derived={metrics['derived_stage_s']}s "
          f"total={metrics['total_e2e_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
