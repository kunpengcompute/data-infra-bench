#!/usr/bin/env python3
"""audio 两层表 staged 执行 + Daft vs DJ 物理切片 derived-count 比对（业务口径）。

    audio_objects → object stage（复用 audio_asr_prep_canonical 对象层算子）
      → 确定性 fixed_interval_ms plan → **两侧真实 ffmpeg 物理切片**（Daft 并行 / DJ 顺序）
      → audio_segments Lance（富元数据）→ 按 parent_id 比 derived_count（plannable 强制 exact）
      → duration 小容差单列校验（不污染 count exact）+ 物理产物存在/bytes>0 校验。

非 metadata-only；`--dry-run-plan` 仅作结构/计数 parity gate。

用法::

    python scripts/pipelines/run_two_layer_audio.py \\
        --task tasks/audio_asr_prep_canonical_v1.json \\
        --spec '{"strategy":"fixed_interval_ms","interval_ms":1000}' \\
        --segments-out /tmp/librispeech_audio_segments.lance \\
        --seg-dir /tmp/audio_segments \\
        --dj-out /tmp/librispeech_dj_segments.jsonl
"""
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


def _duration_parity(daft_rows, dj_rows, tol_ms: int) -> dict:
    """按 (parent_id, segment_index) 对齐两侧 segment 实测时长，报 |diff| 及超容差数（单列，不影响 count）。"""
    def _key(r):
        return (str(r["parent_id"]), int(r["segment_index"]))
    dj = {_key(r): r for r in dj_rows}
    max_diff = 0
    over = []
    for r in daft_rows:
        o = dj.get(_key(r))
        if o is None or r.get("segment_duration_ms") is None or o.get("segment_duration_ms") is None:
            continue
        d = abs(int(r["segment_duration_ms"]) - int(o["segment_duration_ms"]))
        max_diff = max(max_diff, d)
        if d > tol_ms:
            over.append({"parent_id": r["parent_id"], "segment_index": r["segment_index"], "diff_ms": d})
    return {"tol_ms": tol_ms, "max_duration_diff_ms": max_diff,
            "over_tol_count": len(over), "over_tol_samples": over[:10]}


def _physical_ok(seg_rows) -> dict:
    """物理产物校验：文件存在 + bytes>0（dry-run 跳过）。"""
    total = len(seg_rows)
    exist = sum(1 for r in seg_rows if r.get("segment_path") and os.path.exists(r["segment_path"]))
    bytes_ok = sum(1 for r in seg_rows if (r.get("segment_bytes") or 0) > 0)
    return {"segments": total, "files_exist": exist, "bytes_gt0": bytes_ok,
            "all_ok": total > 0 and exist == total and bytes_ok == total}


def main() -> int:
    ap = argparse.ArgumentParser(description="audio two-layer physical fanout + Daft/DJ derived-count compare")
    ap.add_argument("--task", required=True, help="audio task JSON（取 pipeline / 默认 objects Lance）")
    ap.add_argument("--objects-lance", default=None, help="canonical audio objects Lance（默认 task.input.path）")
    ap.add_argument("--spec", default=None,
                    help="audio segmentation spec（plannable）；默认取任务声明的 audio_segment_mapper 参数，"
                         "任务未声明切分时默认 1000ms 并记为隐式步骤；与声明不一致时报错")
    ap.add_argument("--segments-out", required=True, help="Daft 侧 audio_segments Lance 输出")
    ap.add_argument("--seg-dir", required=True, help="物理切片文件根目录")
    ap.add_argument("--dj-out", default=None,
                    help="DJ 侧 segment 富元数据 JSONL 输出（--skip-dj 时不需要，其余必给）")
    ap.add_argument("--audio-field", default="file_path")
    ap.add_argument("--duration-tol-ms", type=int, default=50, help="segment 时长容差（单列校验，不影响 count exact）")
    ap.add_argument("--fanout-partitions", type=int, default=None,
                    help="Daft 切片并行分区数（默认 min(段数, CPU)）；仅 --use-ray 下生效，DJ 侧恒顺序")
    ap.add_argument("--object-partitions", type=int, default=None,
                    help="对象层分区数（消 object_stage 串行地板）；仅 --use-ray 生效，默认不分区（A/B 基线）")
    ap.add_argument("--use-ray", action="store_true",
                    help="用 RayRunner 跑（into_partitions 才真并行；NativeRunner 是 no-op 串行）")
    ap.add_argument("--ray-num-cpus", type=int, default=None,
                    help="strict 机器模式：硬限 Ray 核预算（ray.init num_cpus，跨机等预算对比）")
    ap.add_argument("--dry-run-plan", action="store_true", help="仅 plan/计数 parity（不切文件）——测试/gate 用，非正式业务链")
    ap.add_argument("--skip-dj", action="store_true",
                    help="曲线/扫并行度模式：跳过 DJ 顺序侧与 count compare（省每轮 DJ 成本）。"
                         "只验 Daft 侧 spec_fingerprint+物理产物；跨引擎正式对比不要用")
    ap.add_argument("--json-out", default=None, help="把本轮机器可读 metrics 记录写到该路径（供 bench 聚合）")
    ap.add_argument("--candidate-mode", choices=("observed-v1",), default=None,
                    help="Opt-in complete preparation/fanout candidate with explicit errors and source provenance")
    ap.add_argument("--candidate-executor", choices=("local", "ray"), default=None,
                    help="Candidate only; local debug avoids Ray even when the old task requests Ray")
    args = ap.parse_args()

    if args.candidate_executor and not args.candidate_mode:
        ap.error("--candidate-executor requires --candidate-mode")
    if args.candidate_mode and args.candidate_executor == "local" and (args.use_ray or args.ray_num_cpus is not None):
        ap.error("local candidate conflicts with Ray execution/resource flags")
    if args.candidate_mode and args.fanout_partitions is not None:
        ap.error("candidate schedules complete objects; per-segment --fanout-partitions is not supported")
    if args.candidate_mode and args.object_partitions is not None and args.object_partitions < 1:
        ap.error("candidate object partitions must be positive")
    if args.candidate_mode and (args.dry_run_plan or not args.skip_dj or args.dj_out):
        ap.error("observed-v1 is physical and not a DJ comparison; requires --skip-dj, no --dry-run-plan/--dj-out")
    if not args.skip_dj and not args.dj_out:
        ap.error("非 --skip-dj 模式必须给 --dj-out（DJ 侧 segment JSONL 输出）")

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
    if args.candidate_mode:
        from runner.media_e2e_candidate import validate_candidate_pipeline
        from runner.segmentation_contract import normalize_spec
        validate_candidate_pipeline("audio", object_steps)
        if normalize_spec(json.loads(args.spec))["strategy"] not in {"fixed_interval_ms", "whole"}:
            ap.error("audio candidate requires physical interval/whole segmentation")
    from runner.ray_profile import apply_profile_parallelism
    overrides = apply_profile_parallelism(task.get("engine_overrides"))
    # 任务声明是正式 benchmark 的单一并行预算来源；CLI 仅用于显式 sweep 覆盖。
    use_ray = args.use_ray or bool(overrides.get("use_ray"))
    if args.candidate_mode:
        use_ray = (args.candidate_executor or "ray") == "ray"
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

    if args.candidate_mode and args.json_out and Path(args.json_out).exists():
        ap.error("candidate metrics output already exists")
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
    if args.candidate_mode:
        from runner.media_e2e_candidate import run_candidate
        record = run_candidate("audio", objects_lance, object_steps, args.segments_out,
                               artifact_dir=Path(args.seg_dir), spec=json.loads(args.spec), use_ray=use_ray,
                               media_field=args.audio_field,
                               object_partitions=object_partitions,
                               baseline_task_id=task["task_id"],
                               task_id=task["task_id"].split("@")[0] + "_observed_candidate@v1")
        record["operator_execution"] = ledger.report()
        write_operator_receipt(record["operator_execution"], "audio")
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k: v for k, v in record.items() if k != "results"}, ensure_ascii=False))
        return 1 if record["status"] == "failed" else 0

    from runner.derived_count_compare import compare_derived_counts
    from runner.dj_baseline_fanout import dj_audio_fanout_physical
    from runner.segmentation_contract import is_plannable, spec_fingerprint
    from runner.two_layer_audio import (
        audio_segment_rows_by_parent,
        run_audio_object_stage,
    )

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
    daft_counts = audio_segment_rows_by_parent(daft_rows)
    write_operator_receipt(ledger.report(), "audio")

    # ---- 曲线模式（--skip-dj）：daft 侧完成即出结果，不跑 DJ/比对 ----
    if args.skip_dj:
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

    # ---- DJ 侧 fan-out：物理切片（顺序）----
    dj_counts, dj_fanout_s, dj_rows = dj_audio_fanout_physical(
        survivors, spec, os.path.join(args.seg_dir, "dj"), dry_run_plan=args.dry_run_plan)
    for r in dj_rows:
        r["source_object_fingerprint"] = src_fp

    # ---- 比对（plannable → 强制 exact，无容差）----
    cmp = compare_derived_counts(daft_counts, dj_counts, spec)  # tolerance 默认 0（plannable）

    # ---- 同源 gate + duration 容差 + 物理产物校验 ----
    expect_fp = spec_fingerprint(spec)
    daft_spec_fp = daft_rows[0]["spec_fingerprint"] if daft_rows else expect_fp
    dj_spec_fp = dj_rows[0]["spec_fingerprint"] if dj_rows else expect_fp
    gate = {
        "parent_id_aligned": not cmp["id_set_mismatch"],
        "spec_fingerprint_daft_ok": daft_spec_fp == expect_fp,
        "spec_fingerprint_dj_ok": dj_spec_fp == expect_fp,
    }
    gate_ok = all(gate.values())
    dur = _duration_parity(daft_rows, dj_rows, args.duration_tol_ms)
    phys = None if args.dry_run_plan else _physical_ok(daft_rows)

    # ---- 写 DJ 侧富元数据 JSONL ----
    Path(args.dj_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.dj_out, "w") as f:
        for r in dj_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 打印 ----
    print(f"[audio-2layer] spec_fingerprint={cmp['spec_fingerprint']} source_object_fingerprint={src_fp} "
          f"dry_run_plan={args.dry_run_plan}")
    print(f"[audio-2layer] object_stage_s={object_stage_s:.4f} objects_in={rows_in} surviving={len(survivors)}")
    hdr = f"{'parent_id':<30} {'daft':>6} {'dj':>6} {'diff':>6} {'exact':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in cmp["per_parent"]:
        print(f"{str(r['parent_id']):<30} {str(r['daft_count']):>6} {str(r['dj_count']):>6} "
              f"{str(r['diff']):>6} {str(r['pass_exact']):>7}")
    print("-" * len(hdr))
    print(f"[audio-2layer] daft_segments={cmp['daft_frames']} dj_segments={cmp['dj_frames']} "
          f"n_parents={cmp['n_parents']} exact_pass={cmp['exact_pass_count']} "
          f"exact_fail={cmp['exact_fail_count']} id_set_mismatch={cmp['id_set_mismatch']}")
    print(f"[audio-2layer] diff_samples={json.dumps(cmp['diff_samples'], ensure_ascii=False)}")
    print(f"[audio-2layer] daft_fanout_stage_s={daft_fanout_s:.4f} dj_fanout_stage_s={dj_fanout_s:.4f} "
          f"daft_fanout={json.dumps(parallel_info)} (DJ 顺序)")
    print(f"[audio-2layer] duration_parity={json.dumps(dur)}")
    print(f"[audio-2layer] physical_products={json.dumps(phys)}")
    print(f"[audio-2layer] gate={json.dumps(gate)} gate_ok={gate_ok}")

    count_ok = cmp["count_compare_status"] == "exact"
    phys_ok = args.dry_run_plan or (phys and phys["all_ok"])
    # 业务硬合约 = plannable count exact + parent 对齐(gate) + 物理产物齐。duration_parity 是
    # Daft-PyAV vs DJ-ffmpeg 的**跨引擎解码器形态差**诊断（同 video keyframe native-diff 口径），
    # 不作硬门——否则把「引擎实现差」误判成「产物坏」。over_tol 醒目记录、单列待查，但不 fail 本轮。
    final_ok = count_ok and gate_ok and phys_ok
    if dur["over_tol_count"] > 0:
        print(f"[audio-2layer][DURATION-DIAG] ⚠️ 跨引擎 duration 超容差 {dur['over_tol_count']} 段"
              f"(tol={dur.get('tol_ms')}ms, max_diff={dur.get('max_duration_diff_ms')}ms)"
              f"——非本轮 fail 项，但需单列排查 Daft-vs-DJ 切片差: "
              f"{json.dumps(dur.get('over_tol_samples'), ensure_ascii=False)}")
    print(f"[audio-2layer] count_compare_status={cmp['count_compare_status']} final_ok={final_ok} "
          f"(duration_over_tol={dur['over_tol_count']}=诊断,非fail)")
    print(f"[audio-2layer] daft audio_segments -> {args.segments_out}")
    print(f"[audio-2layer] dj segments jsonl   -> {args.dj_out}")

    if args.json_out:
        record = {
            "modality": "audio", "spec": spec, "spec_fingerprint": cmp["spec_fingerprint"],
            "source_object_fingerprint": src_fp, "dry_run_plan": args.dry_run_plan,
            "objects_in": rows_in, "surviving": len(survivors),
            "object_stage_s": round(object_stage_s, 6),
            "object_parallel": obj_parallel,
            "daft_fanout_stage_s": round(daft_fanout_s, 6),
            "dj_fanout_stage_s": round(dj_fanout_s, 6),
            "daft_parallel": parallel_info,
            "daft_segments": cmp["daft_frames"], "dj_segments": cmp["dj_frames"],
            "count_compare_status": cmp["count_compare_status"],
            "exact_pass_count": cmp["exact_pass_count"], "exact_fail_count": cmp["exact_fail_count"],
            "duration_parity": dur, "physical_products": phys, "gate": gate, "gate_ok": gate_ok,
            "duration_over_tol_flagged": dur["over_tol_count"] > 0,  # 诊断标记，非 fail
            "final_ok": final_ok,
            "operator_execution": ledger.report(),
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(record, ensure_ascii=False))
    return 0 if final_ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
