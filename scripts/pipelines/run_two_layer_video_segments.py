#!/usr/bin/env python3
"""跑一条两层 video pipeline（object → segment fanout → 可选 frame），产出 **video_segments** Lance。

口径：scene split 的 primary golden 产物是 video_segments（场景/时间片段），
不是 video_frames。物理切片（scene → duration split，真 .mp4 片 + ffprobe 富元数据）。

用法::

    python scripts/pipelines/run_two_layer_video_segments.py \\
        --task tasks/video_scene_split_etl_v1.json \\
        --objects-lance $DE/fixtures/canonical/msrvtt_video.lance \\
        --segments-out  $OUT/two_layer/msrvtt_video_segments.lance

  --objects-lance 不给时用 task.input.path（canonical objects Lance）。
  --seg-spec 不给时从 pipeline 的 split 算子参数推断（scene_threshold + segment_time_s）。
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
    ap = argparse.ArgumentParser(
        description="run two-layer video pipeline -> video_segments Lance（物理切片）")
    ap.add_argument("--task", required=True, help="video scene-split task JSON")
    ap.add_argument("--objects-lance", default=None,
                    help="canonical video objects Lance（默认取 task.input.path）")
    ap.add_argument("--segments-out", required=True, help="派生 video_segments Lance 输出路径")
    ap.add_argument("--seg-spec", default=None,
                    help="segmentation spec JSON（默认从 pipeline split 算子参数推断）")
    ap.add_argument("--video-field", default="file_path")
    ap.add_argument("--fanout-partitions", type=int, default=None,
                    help="Daft fanout 并行分区数（默认 min(对象数, CPU)）；仅 --use-ray 下生效")
    ap.add_argument("--object-partitions", type=int, default=None,
                    help="对象层分区数（消 object_stage 串行地板）；仅 --use-ray 生效，默认不分区（A/B 基线）")
    ap.add_argument("--object-order", choices=("input", "largest_first"), default="input",
                    help="对象层派发顺序：input=表内原序；largest_first=按 ffprobe 估算的帧数×分辨率从大到小先派发（只改调度，输出按原序还原）")
    ap.add_argument("--use-ray", action="store_true",
                    help="用 RayRunner 并行 fanout（into_partitions 才真并行；默认串行 python 基线）")
    ap.add_argument("--ray-num-cpus", type=int, default=None,
                    help="strict 机器模式：硬限 Ray 核预算（ray.init num_cpus，跨机等预算对比）")
    ap.add_argument("--frames-out", default=None,
                    help="video_frames 派生 Lance 输出（默认 <segments-out>__frames.lance）；"
                         "task 含 video_extract_frames_mapper 时执行代表帧派生")
    ap.add_argument("--failures-out", default=None,
                    help="video_frame_failures Lance 输出（默认 <segments-out>__frame_failures.lance）")
    ap.add_argument("--frame-partitions", type=int, default=None,
                    help="帧派生对象层分区数（仅 --use-ray 生效；默认继承 fanout 分区语义）")
    ap.add_argument("--json-out", default=None, help="把 metrics JSON 写到该路径（供 sweep 聚合）")
    ap.add_argument("--candidate-mode", choices=("source-v1",), default=None,
                    help="Opt-in complete preprocessing/scene/4-second/frame candidate with source provenance")
    ap.add_argument("--candidate-executor", choices=("local", "ray"), default=None)
    ap.add_argument("--candidate-duration-filter-scope", choices=("source", "segment"), default=None,
                    help="Candidate requires explicit original-source or post-scene duration filtering")
    args = ap.parse_args()

    if not args.candidate_mode and (args.candidate_executor or args.candidate_duration_filter_scope):
        ap.error("candidate options require --candidate-mode")
    if args.candidate_mode and args.candidate_executor == "local" and (args.use_ray or args.ray_num_cpus is not None):
        ap.error("local candidate conflicts with Ray execution/resource flags")
    if args.candidate_mode and (args.fanout_partitions is not None or args.frame_partitions is not None):
        ap.error("candidate schedules complete objects; separate fanout/frame partitions are not supported")
    if args.candidate_mode and args.object_partitions is not None and args.object_partitions < 1:
        ap.error("candidate object partitions must be positive")
    if args.candidate_mode and (not args.candidate_duration_filter_scope or args.seg_spec):
        ap.error("source-v1 requires explicit --candidate-duration-filter-scope and uses task split parameters, not --seg-spec")
    task = json.loads(Path(_REPO_ROOT / args.task).read_text())
    from runner.media_derived import configure_media_derived_run
    configure_media_derived_run(Path(args.segments_out).parent)
    pipeline = task.get("pipeline") or []
    if args.candidate_mode:
        from runner.media_e2e_candidate import validate_candidate_pipeline
        validate_candidate_pipeline("video", pipeline, duration_filter_scope=args.candidate_duration_filter_scope)
    from runner.ray_profile import apply_profile_parallelism
    overrides = apply_profile_parallelism(task.get("engine_overrides"))
    use_ray = args.use_ray or bool(overrides.get("use_ray"))
    if args.candidate_mode:
        use_ray = (args.candidate_executor or "ray") == "ray"
    ray_num_cpus = args.ray_num_cpus or overrides.get("ray_num_cpus")
    object_partitions = (args.object_partitions if args.object_partitions is not None
                         else overrides.get("into_partitions"))
    fanout_partitions = (args.fanout_partitions if args.fanout_partitions is not None
                         else overrides.get("fanout_partitions"))
    frame_partitions = (args.frame_partitions if args.frame_partitions is not None
                        else overrides.get("frame_partitions"))
    objects_lance = args.objects_lance
    if not objects_lance:
        inp = task.get("input") or {}
        rel = inp.get("path")
        if not rel:
            ap.error("task.input.path 缺失，需显式 --objects-lance")
        from paths import resolve_data_path
        objects_lance = str(resolve_data_path(rel))

    if args.candidate_mode and args.json_out and Path(args.json_out).exists():
        ap.error("candidate metrics output already exists")
    if use_ray:  # 必须在任何 daft 执行前设 RayRunner（与 run_two_layer_audio 同模式）
        import daft
        from runner.ray_profile import effective_ray_cpus, ray_init_args
        ray_cpus = effective_ray_cpus(ray_num_cpus)
        if ray_cpus:  # strict 机器模式：硬限 Ray 核预算（跨机 apples-to-apples）
            import ray
            if ray.is_initialized():
                cur = int(ray.cluster_resources().get("CPU", 0) or 0)
                if cur > ray_cpus:
                    ray.shutdown()
            if not ray.is_initialized():
                ray.init(address="local", ignore_reinit_error=True, include_dashboard=False, **ray_init_args(ray_cpus))
            daft.set_runner_ray()
        else:
            daft.set_runner_ray(address="local")

    if use_ray:
        from runner.ray_profile import record_primary_runtime
        record_primary_runtime("video")
    if args.candidate_mode:
        from runner.media_e2e_candidate import run_candidate
        metrics = run_candidate("video", objects_lance, pipeline, args.segments_out, use_ray=use_ray,
                                duration_filter_scope=args.candidate_duration_filter_scope,
                                media_field=args.video_field, frames_out=args.frames_out, failures_out=args.failures_out,
                                object_partitions=object_partitions,
                                baseline_task_id=task["task_id"],
                                task_id=task["task_id"].split("@")[0] + "_source_candidate@v1")
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k: v for k, v in metrics.items() if k != "results"}, ensure_ascii=False))
        return 1 if metrics["status"] == "failed" else 0

    from runner.two_layer_video_segments import run_two_layer_video_segments

    seg_spec = json.loads(args.seg_spec) if args.seg_spec else None
    metrics = run_two_layer_video_segments(
        objects_lance, pipeline, args.segments_out,
        video_field=args.video_field, seg_spec=seg_spec,
        fanout_partitions=fanout_partitions, use_ray=use_ray,
        object_partitions=object_partitions,
        frames_out=args.frames_out, failures_out=args.failures_out,
        frame_partitions=frame_partitions, object_order=args.object_order,
        task_id=task.get("task_id"),
    )
    from runner.op_ledger import write_operator_receipt
    write_operator_receipt(metrics["operator_execution"], "video")
    # P2 shadow:对象级 fanout 策略推荐 vs 实际(观测,不改执行)。永不抛。
    import platform
    from runner.parallelism_shadow import parallelism_shadow
    _dp = metrics.get("daft_parallel") or {}
    metrics["parallelism_shadow"] = parallelism_shadow(
        task, {"ray_num_cpus": ray_num_cpus}, "daft_ray", platform.machine(),
        fanout={"unit": "objects", "units": metrics.get("object_rows_in"), "workload_kind": "physical_segments",
                "actual_partitions": _dp.get("fanout_partitions_actual")})
    _op = metrics.get("object_parallel") or {}
    metrics["parallelism_shadow_object"] = parallelism_shadow(
        task, {"ray_num_cpus": ray_num_cpus}, "daft_ray", platform.machine(),
        object_stage={"units": metrics.get("object_rows_in"),
                      "actual_partitions": _op.get("object_partitions_actual")})
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[two-layer-video-segments] metrics:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"[two-layer-video-segments] per-parent segment count: {metrics['per_parent_counts']}")
    print(f"[two-layer-video-segments] object {metrics['object_rows_surviving']}/{metrics['object_rows_in']} "
          f"survived, {metrics['derived_rows']} segments -> {metrics['segments_uri']}")
    print(f"[two-layer-video-segments] stages: object={metrics['object_stage_s']}s "
          f"fanout={metrics['fanout_stage_s']}s total={metrics['total_e2e_s']}s")
    _fm = metrics.get("frame_stage")
    if _fm:
        print(f"[two-layer-video-segments] frames: {_fm['n_frames']} frames + {_fm['n_failures']} failures "
              f"== {_fm['n_segments']} segments (守恒), frame_stage={_fm.get('frame_stage_s')}s")
        print(f"[two-layer-video-segments]   video_frames -> {_fm['frames_uri']}")
        print(f"[two-layer-video-segments]   failures({_fm['failure_breakdown']}) -> {_fm['failures_uri']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
