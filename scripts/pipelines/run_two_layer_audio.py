#!/usr/bin/env python3
"""Prepare Common Voice audio and write physical slices with Daft."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _source_fingerprint(rows: list[dict]) -> str:
    if rows and all(r.get("sha256") for r in rows):
        from runner.canonical_contract import checksum_rollup
        return checksum_rollup(rows)
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda x: str(x.get("object_id") or x.get("sample_id"))):
        oid = str(r.get("object_id") or r.get("sample_id"))
        h.update(f"{oid}|{r.get('file_path')}".encode("utf-8"))
    return h.hexdigest()


def _physical_ok(seg_rows) -> dict:
    """物理产物校验：文件存在 + bytes>0（dry-run 跳过）。"""
    total = len(seg_rows)
    exist = sum(1 for r in seg_rows if r.get("segment_path") and os.path.exists(r["segment_path"]))
    bytes_ok = sum(1 for r in seg_rows if (r.get("segment_bytes") or 0) > 0)
    return {"segments": total, "files_exist": exist, "bytes_gt0": bytes_ok,
            "all_ok": total > 0 and exist == total and bytes_ok == total}


def main() -> int:
    ap = argparse.ArgumentParser(description="audio preparation and physical fanout")
    ap.add_argument("--task", required=True, help="audio task JSON（取 pipeline / 默认 objects Lance）")
    ap.add_argument("--objects-lance", default=None, help="canonical audio objects Lance（默认 task.input.path）")
    ap.add_argument("--spec", default=None,
                    help="audio segmentation spec（plannable）；默认取任务声明的 audio_segment_mapper 参数，"
                         "任务未声明切分时默认 1000ms 并记为隐式步骤；与声明不一致时报错")
    ap.add_argument("--segments-out", required=True, help="Daft 侧 audio_segments Lance 输出")
    ap.add_argument("--seg-dir", required=True, help="物理切片文件根目录")
    ap.add_argument("--audio-field", default="file_path")
    ap.add_argument("--fanout-partitions", type=int, default=None,
                    help="Daft 切片并行分区数（默认 min(段数, CPU)）；仅 --use-ray 下生效")
    ap.add_argument("--object-partitions", type=int, default=None,
                    help="对象层分区数（消 object_stage 串行地板）；仅 --use-ray 生效，默认不分区（A/B 基线）")
    ap.add_argument("--use-ray", action="store_true",
                    help="用 RayRunner 跑（into_partitions 才真并行；NativeRunner 是 no-op 串行）")
    ap.add_argument("--ray-num-cpus", type=int, default=None,
                    help="strict 机器模式：硬限 Ray 核预算（ray.init num_cpus，跨机等预算对比）")
    ap.add_argument("--dry-run-plan", action="store_true", help="仅生成切片计划，不切文件")
    ap.add_argument("--skip-dj", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--json-out", default=None, help="把本轮机器可读 metrics 记录写到该路径（供 bench 聚合）")
    args = ap.parse_args()

    task = json.loads(Path(_REPO_ROOT / args.task).read_text())
    from runner.media_derived import configure_media_derived_run
    configure_media_derived_run(Path(args.segments_out).parent)
    pipeline = task.get("pipeline") or []
    from runner.op_ledger import write_operator_receipt
    from runner.two_layer_audio import bind_audio_pipeline
    try:
        ledger, declared_spec, object_steps, fanout_impl = bind_audio_pipeline(
            pipeline, cli_spec=json.loads(args.spec) if args.spec else None, task_id=task.get("task_id"))
    except ValueError as exc:
        ap.error(str(exc))
    args.spec = json.dumps(declared_spec)  # 下游统一读 args.spec：即声明的切分规格
    from runner.ray_profile import apply_profile_parallelism
    overrides = apply_profile_parallelism(task.get("engine_overrides"))
    # 任务声明是正式 benchmark 的单一并行预算来源；CLI 仅用于显式 sweep 覆盖。
    use_ray = args.use_ray or bool(overrides.get("use_ray"))
    ray_num_cpus = args.ray_num_cpus or overrides.get("ray_num_cpus")
    object_partitions = (args.object_partitions if args.object_partitions is not None
                         else overrides.get("into_partitions"))
    fanout_partitions = (args.fanout_partitions if args.fanout_partitions is not None
                         else overrides.get("fanout_partitions"))
    spec = json.loads(args.spec)
    objects_lance = args.objects_lance
    if not objects_lance:
        inp = task.get("input") or {}
        rel = inp.get("path")
        if not rel:
            ap.error("task.input.path 缺失，需显式 --objects-lance")
        from paths import resolve_data_path
        objects_lance = str(resolve_data_path(rel))

    if use_ray:  # 必须在任何 daft 执行前设 RayRunner（address=local 忽略外部集群，并行度可控）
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
        record_primary_runtime("audio")
    from runner.segmentation_contract import is_plannable, spec_fingerprint
    from runner.two_layer_audio import run_audio_object_stage

    if not is_plannable(spec):
        ap.error(f"audio 切分 spec 必须 plannable（keyframe 非音频语义）：{spec}")

    # ---- object stage（跑一次，两侧共用存活对象）----
    survivors, object_stage_s, rows_in, obj_parallel = run_audio_object_stage(
        objects_lance, pipeline, audio_field=args.audio_field,
        object_partitions=object_partitions)
    src_fp = _source_fingerprint(survivors)

    # ---- Daft 侧 fan-out：物理切片（Ray 下并行 / native 串行）----
    daft_rows, daft_fanout_s, parallel_info = fanout_impl(
        survivors, spec, args.segments_out, os.path.join(args.seg_dir, "daft"),
        dry_run_plan=args.dry_run_plan, fanout_partitions=fanout_partitions,
        use_ray=use_ray)
    write_operator_receipt(ledger.report(), "audio")

    expect_fp = spec_fingerprint(spec)
    daft_spec_fp = daft_rows[0]["spec_fingerprint"] if daft_rows else expect_fp
    fp_ok = daft_spec_fp == expect_fp
    phys = None if args.dry_run_plan else _physical_ok(daft_rows)
    final_ok = fp_ok and (args.dry_run_plan or bool(phys and phys["all_ok"]))
    print(f"[audio-2layer][curve] object_stage_s={object_stage_s:.4f} objects_in={rows_in} "
          f"surviving={len(survivors)}")
    print(f"[audio-2layer][curve] daft_fanout_stage_s={daft_fanout_s:.4f} "
          f"daft_segments={len(daft_rows)} daft_parallel={json.dumps(parallel_info)}")
    print(f"[audio-2layer][curve] spec_fp_ok={fp_ok} physical={json.dumps(phys)} final_ok={final_ok} "
          f"(dj_skipped=True，本结果不含跨引擎对比)")
    if args.json_out:
        import platform
        from runner.parallelism_shadow import parallelism_shadow
        record = {
            "modality": "audio", "spec": spec, "spec_fingerprint": expect_fp,
            "source_object_fingerprint": src_fp, "dry_run_plan": args.dry_run_plan,
            "objects_in": rows_in, "surviving": len(survivors),
            "object_stage_s": round(object_stage_s, 6),
            "object_parallel": obj_parallel,
            "daft_fanout_stage_s": round(daft_fanout_s, 6),
            "daft_parallel": parallel_info, "daft_segments": len(daft_rows),
            "physical_products": phys, "dj_skipped": True, "final_ok": final_ok,
            "operator_execution": ledger.report(),
            # P2 shadow:段级 fanout + 对象层 策略推荐 vs 实际(观测,不改执行)。永不抛。
            "parallelism_shadow": parallelism_shadow(
                task, {"ray_num_cpus": ray_num_cpus}, "daft_ray", platform.machine(),
                fanout={"unit": "segments", "units": len(daft_rows), "workload_kind": "physical_segments",
                        "actual_partitions": parallel_info.get("fanout_partitions")}),
            "parallelism_shadow_object": parallelism_shadow(
                task, {"ray_num_cpus": ray_num_cpus}, "daft_ray", platform.machine(),
                object_stage={"units": rows_in,
                              "actual_partitions": obj_parallel.get("object_partitions_actual")}),
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(record, ensure_ascii=False))
    return 0 if final_ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
