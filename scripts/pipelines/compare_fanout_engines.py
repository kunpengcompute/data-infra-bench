#!/usr/bin/env python3
"""⑤ 跨引擎 fan-out derived-count 比对：同一份 media_objects + 同一 spec，
Daft fanout(PyAV) vs DJ fanout(ffmpeg)，按 parent_id 比派生行数（设计 0703 ⑤）。

同源保证（rule 4）：对象层只跑一次，取存活对象后**同一批**分别过两侧 fan-out，
不让 DJ 侧重新扫目录；source_object_fingerprint 写入 DJ 结果侧。

用法::

    # keyframe，默认 exact
    python scripts/pipelines/compare_fanout_engines.py \\
        --task tasks/video_vectorize_cpu.json \\
        --objects-lance $DE/fixtures/canonical/msrvtt_video.lance \\
        --spec '{"strategy":"keyframe"}' \\
        --segments-out /tmp/msrvtt_daft_frames.lance \\
        --dj-out /tmp/msrvtt_dj_frames.jsonl

    # plannable fixed_count=3（必须 exact，验证 spec/parent_id 链路）
    python scripts/pipelines/compare_fanout_engines.py --task ... \\
        --spec '{"strategy":"fixed_count","count":3}' --segments-out ... --dj-out ...

    # 仅当确认 GOP 边界稳定 ±1 才显式放宽（keyframe 专用）
    ... --tolerance 1 --tolerance-reason "decoder keyframe boundary difference: PyAV vs ffmpeg"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def ensure_durations_for_plannable(rows: list[dict], *, use_ffprobe: bool = True) -> int:
    """plannable spec 需要时长才能 plan_segments：对象 Lance 缺 duration 时用 ffprobe 补全。

    同源前提不破（rule 4）：只对**已载入的这批对象**按 file_path ffprobe，不重扫目录；补全后
    同一份 rows 同时喂两侧 fanout，故两侧用同一时长 → plannable 逐 parent 精确一致。
    keyframe 不需时长，调用方据 spec 决定是否调用。缺时长且 --no-ffprobe → loud fail。
    """
    filled = 0
    for r in rows:
        if r.get("duration_ms") is not None or r.get("duration_s") is not None:
            continue
        if not use_ffprobe:
            oid = r.get("object_id") or r.get("sample_id")
            raise KeyError(f"object {oid} 缺时长且 --no-ffprobe-durations；plannable 无法展开")
        from ops.audio_ops import _ffprobe_duration
        path = r.get("file_path")
        r["duration_s"] = float(_ffprobe_duration(str(path)))  # ffprobe 失败即抛（loud fail）
        filled += 1
    return filled


def _source_fingerprint(rows: list[dict]) -> str:
    """存活 fan-out 输入的同源锚（rule 4）：优先 sha256 rollup，缺则 object_id|file_path 指纹。"""
    if rows and all(r.get("sha256") for r in rows):
        from runner.canonical_contract import checksum_rollup
        return checksum_rollup(rows)
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda x: str(x.get("object_id") or x.get("sample_id"))):
        oid = str(r.get("object_id") or r.get("sample_id"))
        h.update(f"{oid}|{r.get('file_path')}".encode("utf-8"))
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="compare Daft vs DJ fan-out derived count by parent_id (⑤)")
    ap.add_argument("--task", required=True, help="video task JSON（取 pipeline / 默认 objects Lance）")
    ap.add_argument("--objects-lance", default=None, help="canonical video objects Lance（默认取 task.input.path）")
    ap.add_argument("--spec", default='{"strategy":"keyframe"}', help="segmentation spec JSON（两侧共用）")
    ap.add_argument("--segments-out", required=True, help="Daft 侧派生 video_frames Lance 输出")
    ap.add_argument("--dj-out", required=True, help="DJ 侧 per-parent 计数 JSONL 输出")
    ap.add_argument("--tolerance", type=int, default=None,
                    help="不传=按 profile 取（keyframe→1、plannable→0）；显式传覆盖 profile")
    ap.add_argument("--tolerance-reason", default=None, help="覆盖 profile reason；tolerance>0 时必须有")
    ap.add_argument("--frame-height", type=int, default=224)
    ap.add_argument("--frame-width", type=int, default=224)
    ap.add_argument("--video-field", default="file_path")
    ap.add_argument("--no-ffprobe-durations", dest="ffprobe_durations", action="store_false",
                    help="plannable 缺时长时不 ffprobe 补全（改为 loud fail）")
    ap.add_argument("--fanout-partitions", type=int, default=None,
                    help="Daft 抽帧并行分区数（默认 min(对象数, CPU)）；仅 --use-ray 下生效，DJ 侧恒顺序")
    ap.add_argument("--use-ray", action="store_true",
                    help="Daft+Ray 并行抽帧（横向扩展路径）；未传=NativeRunner 串行（诚实，无 no-op 假分区）")
    ap.add_argument("--ray-num-cpus", type=int, default=None,
                    help="strict 机器模式：硬限 Ray 核预算（ray.init num_cpus，跨机等预算对比）")
    ap.add_argument("--json-out", default=None, help="把本轮机器可读 metrics 记录写到该路径（供 bench 聚合）")
    args = ap.parse_args()

    if args.use_ray:  # 必须在任何 daft 执行前设 RayRunner（与 audio 同口径，并行度可控）
        import daft
        from runner.ray_profile import effective_ray_cpus, ray_init_args
        ray_cpus = effective_ray_cpus(args.ray_num_cpus)
        if ray_cpus:  # strict：硬限 Ray 核预算（跨机 apples-to-apples）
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

    task = json.loads(Path(_REPO_ROOT / args.task).read_text())
    pipeline = task.get("pipeline") or []
    spec = json.loads(args.spec)
    objects_lance = args.objects_lance
    if not objects_lance:
        inp = task.get("input") or {}
        rel = inp.get("path")
        if not rel:
            ap.error("task.input.path 缺失，需显式 --objects-lance")
        from paths import resolve_data_path
        objects_lance = str(resolve_data_path(rel))

    from runner.dj_baseline_fanout import dj_fanout_counts
    from runner.derived_count_compare import compare_derived_counts, resolve_compare_tolerance
    from runner.segmentation_contract import is_plannable, spec_fingerprint
    from runner.two_layer import segment_rows_by_parent
    from runner.two_layer_pipeline import daft_fanout, run_object_stage

    # 容差 profile（设计裁定 2026-07-03 ratify）：未显式传 --tolerance 时按 spec 取默认
    # （keyframe→1+reason、plannable→0）；显式传则覆盖。
    prof_tol, prof_reason = resolve_compare_tolerance(spec)
    tolerance = prof_tol if args.tolerance is None else args.tolerance
    tolerance_reason = args.tolerance_reason or (prof_reason if tolerance > 0 else None)

    # ---- 对象层跑一次，取存活对象（两侧 fan-out 的同源输入）----
    obj_for_link, object_stage_s, rows_in, _stages, _objpar = run_object_stage(
        objects_lance, pipeline, video_field=args.video_field)

    # plannable 需时长：对同一批存活对象补全（两侧共用同一时长 → 逐 parent 精确）
    if is_plannable(spec):
        filled = ensure_durations_for_plannable(obj_for_link, use_ffprobe=args.ffprobe_durations)
        if filled:
            print(f"[fanout-compare] ffprobe 补全时长 {filled}/{len(obj_for_link)} 对象（plannable）")

    src_fp = _source_fingerprint(obj_for_link)

    # ---- Daft 侧 fan-out ----（真并行旋钮：Ray 下 into_partitions 抽帧；native 串行）
    seg_rows, daft_fanout_s, parallel_info = daft_fanout(
        obj_for_link, spec, args.segments_out,
        frame_height=args.frame_height, frame_width=args.frame_width,
        fanout_partitions=args.fanout_partitions, use_ray=args.use_ray)
    daft_counts = segment_rows_by_parent(seg_rows)

    # ---- DJ 侧 fan-out（同一批存活对象）----
    dj_counts, dj_fanout_s, dj_records = dj_fanout_counts(
        obj_for_link, spec, video_field="file_path")
    for rec in dj_records:
        rec["source_object_fingerprint"] = src_fp

    # ---- 比对 ----
    cmp = compare_derived_counts(
        daft_counts, dj_counts, spec,
        tolerance=tolerance, tolerance_reason=tolerance_reason)

    # ---- 同源/口径 gate（设计 ⑤ 验收规则 1-3）----
    # 两侧派生行都带 spec_fingerprint；DJ 侧带 source_object_fingerprint。逐项断言一致，
    # 任一不满足 → 视为 fail（防止在不同源/不同 spec 下拿容差蒙混过关）。
    expect_fp = spec_fingerprint(spec)
    daft_spec_fp = seg_rows[0]["spec_fingerprint"] if seg_rows else expect_fp
    dj_spec_fp = dj_records[0]["spec_fingerprint"] if dj_records else expect_fp
    dj_src_fps = {r["source_object_fingerprint"] for r in dj_records} or {src_fp}
    gate = {
        "parent_id_aligned": not cmp["id_set_mismatch"],
        "spec_fingerprint_daft_ok": daft_spec_fp == expect_fp,
        "spec_fingerprint_dj_ok": dj_spec_fp == expect_fp,
        "source_object_fingerprint_consistent": dj_src_fps == {src_fp},
    }
    gate_ok = all(gate.values())

    # ---- 写 DJ 侧结果（rule 5：JSONL，字段对齐）----
    Path(args.dj_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.dj_out, "w") as f:
        for rec in dj_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- 打印比对表 + 汇总（rule 3 / 6）----
    print(f"[fanout-compare] spec_fingerprint={cmp['spec_fingerprint']} plannable={cmp['plannable']} "
          f"source_object_fingerprint={src_fp}")
    print(f"[fanout-compare] object_stage_s={object_stage_s:.4f} objects_in={rows_in} "
          f"surviving={len(obj_for_link)}")
    hdr = f"{'parent_id':<28} {'daft':>6} {'dj':>6} {'diff':>6} {'exact':>7} {'tol':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in cmp["per_parent"]:
        print(f"{str(r['parent_id']):<28} {str(r['daft_count']):>6} {str(r['dj_count']):>6} "
              f"{str(r['diff']):>6} {str(r['pass_exact']):>7} {str(r['pass_tolerance']):>5}")
    print("-" * len(hdr))
    # 设计 ⑤：即便 tolerance 通过也必须同时暴露 exact 与 tolerance 结果 + diff_samples
    print(f"[fanout-compare] daft_frames={cmp['daft_frames']} dj_frames={cmp['dj_frames']} "
          f"n_parents={cmp['n_parents']} exact_pass={cmp['exact_pass_count']} "
          f"exact_fail={cmp['exact_fail_count']} tolerance_pass={cmp['tolerance_pass_count']} "
          f"id_set_mismatch={cmp['id_set_mismatch']}")
    print(f"[fanout-compare] diff_samples={json.dumps(cmp['diff_samples'], ensure_ascii=False)}")
    print(f"[fanout-compare] daft_fanout_stage_s={daft_fanout_s:.4f} "
          f"dj_fanout_stage_s={dj_fanout_s:.4f}")
    print(f"[fanout-compare] parallel={json.dumps(parallel_info, ensure_ascii=False)}")
    print(f"[fanout-compare] tolerance={cmp['tolerance']} "
          f"(source={'profile' if args.tolerance is None else 'cli'}) reason={cmp['tolerance_reason']}")
    print(f"[fanout-compare] gate={json.dumps(gate)} gate_ok={gate_ok}")
    final_status = cmp["count_compare_status"] if gate_ok else "fail"
    if not gate_ok:
        print("[fanout-compare] !! 同源/口径 gate 未通过 → 强制 fail（不接受此比对的容差判定）")
    print(f"[fanout-compare] count_compare_status={final_status}")
    print(f"[fanout-compare] daft frames -> {args.segments_out}")
    print(f"[fanout-compare] dj counts  -> {args.dj_out}")

    if args.json_out:
        record = {
            "modality": "video", "spec": spec, "spec_fingerprint": cmp["spec_fingerprint"],
            "source_object_fingerprint": src_fp,
            "objects_in": rows_in, "surviving": len(obj_for_link),
            "object_stage_s": round(object_stage_s, 6),
            "daft_fanout_stage_s": round(daft_fanout_s, 6),
            "dj_fanout_stage_s": round(dj_fanout_s, 6),
            "daft_frames": cmp["daft_frames"], "dj_frames": cmp["dj_frames"],
            "count_compare_status": final_status,
            "exact_pass_count": cmp["exact_pass_count"], "exact_fail_count": cmp["exact_fail_count"],
            "tolerance_pass_count": cmp["tolerance_pass_count"],
            "tolerance": cmp["tolerance"], "tolerance_reason": cmp["tolerance_reason"],
            "diff_samples": cmp["diff_samples"], "gate": gate, "gate_ok": gate_ok,
            "parallel_info": parallel_info,          # runner/requested/actual 分区数（P-4 修假扫描）
            "engine_variant": "daft_ray" if args.use_ray else "daft_native",
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(record, ensure_ascii=False))

    # exact/tolerance(声明后) 通过 且 gate 通过 → 0；否则 fail → 3（供 shell gate 判定）
    return 0 if final_status in ("exact", "tolerance") else 3


if __name__ == "__main__":
    raise SystemExit(main())
