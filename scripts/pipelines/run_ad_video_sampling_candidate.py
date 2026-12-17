#!/usr/bin/env python3
"""随机 clip × 10 Hz 时间格采样候选（rt10，实验，默认关闭）的两路编排入口。

原始 nuScenes 图片与元数据 → H.265 / rosbag（构建段，可选）→ 入湖 → 冻结 rt10 请求（固定种子、显式数量）→
同一份冻结请求分别交给引擎 E 与维护者 B1 的容器适配候选 b1c；B2 只在 --diagnostic-b2 时作诊断，不是主基线。
各段分别计时、分别报告，不相加。当前分析范围只看视频处理（两路各自从冻结请求到 CPU 张量的窗口时间）；
构建、入湖、请求生成、媒体表与 B1 容器准备照常计时，单独报告。两路共用同一公共缩放（--worker-tensor-size）与同一 Ray / 分区 / UDF 并发配置。

结果有独立候选标识 pipeline_ad_video_sampling_candidate，formal=false；采样合同与 B1 容器合同都未批准，
不借 pipeline_ad_video 的 16 个门写成正式通过。

    python scripts/pipelines/run_ad_video_sampling_candidate.py --tier s0 \\
        --build-nusc-root <nuScenes 根> --sample-count 12 --sample-seed 20261112 \\
        --media-python <xmedia/bin/python> --media-fork-root <lance fork> --official <official.py> \\
        --worker-tensor-size 1280x704 --use-ray --ray-num-cpus 16 --partitions 4 --udf-concurrency 4 \\
        --out-dir $OUT --result-json $OUT/sampling_result.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.pipelines.run_ad_video import (ENGINE_LIB, MEDIA_RECORD, MEDIA_TABLE, _build_bags,  # noqa: E402
                                            _prepare_media, _run)

# Batches per timed window (one Daft query). Every window's decoded tensors return to the driver together:
# an rt10 batch is 3 x 6 x 704 x 1280 x 3 bytes = 48.7 MB, so 1500 batches hold about 73 GB, which fits the
# cross_arch object store (600 GiB). s100 in one window (15000 batches, about 730 GB) overfills the object
# store, spills to disk and can stop on a full disk.
# Larger tiers therefore run in several windows of this size; the timed metric sums the window walls.
WINDOW_BATCHES = 1500


def window_batches(sample_count: int, requested: int | None = None) -> int:
    if requested is not None:
        if requested < 1:
            raise ValueError("--batches-per-query must be positive")
        return requested
    return min(sample_count, WINDOW_BATCHES)


def _load(path: Path, key: str) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw.get(key) or raw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tier", required=True)
    ap.add_argument("--task", default=None,
                    help="任务 JSON；给出则按 active_launch.pipeline 核对各子脚本上报的算子执行记录（统一入口总会给）")
    ap.add_argument("--tables-dir", default=None)
    ap.add_argument("--bag-root", default=None)
    ap.add_argument("--build-nusc-root", default=None, help="给出则先跑构建段（单独计时）")
    ap.add_argument("--build-workers", type=int, default=6)
    ap.add_argument("--ray-build", action="store_true", help="统一任务入口将构建编码任务也交给 Ray")
    ap.add_argument("--reuse-ingest", default=None, help="已有入湖 --result-json；给出则跳过构建与入湖")
    ap.add_argument("--sample-count", type=int, required=True, help="要采的 rt10 批数（每批 18 个目标）")
    ap.add_argument("--sample-seed", type=int, default=20261112)
    ap.add_argument("--media-python")
    ap.add_argument("--media-fork-root")
    ap.add_argument("--media-engine-path", default=None)
    ap.add_argument("--media-tools-dir", help="Directory containing the two optional engine preparation scripts")
    ap.add_argument("--media-importer", default=None)
    ap.add_argument("--official", default=None,
                    help="维护者 B1 official.py（按该输出格式登记的 SHA256 校验）；rgb24 必填，gray12le 版登记前可不给")
    ap.add_argument("--video-profile", default="rgb24", choices=("rgb24", "gray12le"),
                    help="视频处理设置档：gray12le = 12-bit 单色 H.265 + GRAY12LE 输出（独立测试线，不与 rgb24 混比）")
    ap.add_argument("--fb-media-engine-path", default=None,
                    help="FB 引擎 .so：与 E（B）同一 fork 提交、同一宿主，只换打七补丁的 FFmpeg；给出则多跑一路 e_fb")
    ap.add_argument("--fb-media-build-stamp", default=None, help="FB 引擎的构建戳（默认取 .so 同目录 media_fork_build.json）")
    ap.add_argument("--worker-tensor-size", default="1280x704")
    ap.add_argument("--diagnostic-b2", action="store_true", help="另跑 B2 作诊断（不是主基线）")
    ap.add_argument("--use-ray", action="store_true")
    ap.add_argument("--ray-num-cpus", type=int, default=None)
    ap.add_argument("--partitions", type=int, default=1)
    ap.add_argument("--ingest-partitions", type=int, default=None,
                    help="统一入口显式传入的入湖分区；不给时保留历史入湖默认")
    ap.add_argument("--udf-concurrency", type=int, default=1)
    ap.add_argument("--udf-batch-size", type=int, default=64, help="rows per decode UDF call (B1c targets / engine groups)")
    ap.add_argument("--batches-per-query", type=int, default=None,
                    help=f"每个计时窗口（一次 Daft 查询）的批数；默认取采样批数与 {WINDOW_BATCHES} 中较小者")
    ap.add_argument("--decode-threads", type=int, default=1,
                    help="libavcodec threads for the repo-side decoders; >1 also sets LANCE_FFMPEG_DECODER_THREADS for the engine")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0, help="各路线计时轮之前的预热轮（不计时；构建、入湖只做一次）")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--result-json", required=True)
    args = ap.parse_args()
    if args.build_nusc_root and (args.bag_root or args.reuse_ingest):
        ap.error("--build-nusc-root 与 --bag-root / --reuse-ingest 互斥")
    if args.video_profile == "rgb24" and not args.official:
        ap.error("rgb24 线必须给 --official（维护者冻结 B1）")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("VOLC_UDF_CONCURRENCY", None)
    env.pop("VOLC_UDF_USE_PROCESS", None)
    with_engine = bool(args.media_python and args.media_fork_root)
    if bool(args.media_python) != bool(args.media_fork_root):
        ap.error("--media-python and --media-fork-root must be supplied together")
    if not with_engine and (not args.official or args.fb_media_engine_path or args.media_engine_path or args.media_importer or args.media_tools_dir):
        ap.error("B1-only requires --official and accepts no engine options")
    env_e = env.copy()
    if with_engine:
        env_e["LD_LIBRARY_PATH"] = str(Path(args.media_python).parent.parent / "lib")
    env_e.pop("LANCE_FFMPEG_OUTPUT_PIXEL_FORMAT", None)
    if args.video_profile != "rgb24":
        # 引擎输出格式是部署期变量：Ray worker 继承本进程环境；取帧 preflight 核对它与入湖格式一致
        env_e["LANCE_FFMPEG_OUTPUT_PIXEL_FORMAT"] = args.video_profile
    ray = ["--use-ray"] + (["--ray-num-cpus", str(args.ray_num_cpus)] if args.ray_num_cpus else []) if args.use_ray else []
    common = ["--partitions", str(args.partitions), "--udf-concurrency", str(args.udf_concurrency),
              "--udf-batch-size", str(args.udf_batch_size), "--worker-tensor-size", args.worker_tensor_size,
              "--batches-per-query", str(window_batches(args.sample_count, args.batches_per_query)), *ray]
    if args.decode_threads > 1:
        env_e["LANCE_FFMPEG_DECODER_THREADS"] = str(args.decode_threads)
    prep: dict[str, float | None] = {}     # 视频处理以外各段的耗时：单独报告，不属于当前分析范围
    reasons: list[str] = []
    from runner.op_ledger import OperatorLedger, write_operator_receipt
    task = json.loads(Path(args.task).read_text(encoding="utf-8")) if args.task else None
    declared = ((task or {}).get("active_launch") or {}).get("pipeline")
    if task is not None and not declared:
        ap.error("--task 缺 active_launch.pipeline 声明")
    ledger = OperatorLedger(declared, runner="ad_video_sampling_workflow",
                            task_id=((task or {}).get("active_launch") or {}).get("task_id"))

    # ---- 构建 + 入湖 ----
    build = None
    if args.build_nusc_root:
        ledger.resolve("nusc_h265_rosbag_build", "ad_stage", route="build")
        build = _build_bags(args, out, env)
        if build is None:
            return 1
        prep["build_s"] = build["build_s"]
        args.bag_root = build["bag_root"]
    ingest_result = Path(args.reuse_ingest) if args.reuse_ingest else out / "ingest_result.json"
    if not args.reuse_ingest:
        argv = ["scripts/pipelines/run_ad_video_ingest.py", "--tier", args.tier, "--out-dir", str(out / "ingest"),
                "--result-json", str(ingest_result), "--metrics-json", str(out / "ingest_metrics.json"), *ray]
        argv += ["--tables-dir", args.tables_dir] if args.tables_dir else []
        argv += ["--bag-root", args.bag_root] if args.bag_root else []
        argv += ["--partitions", str(args.ingest_partitions)] if args.ingest_partitions is not None else []
        t0 = time.perf_counter()
        if not _run("入湖", argv, out / "ingest.log", env):
            return 1
        prep["ingest_wall_s"] = round(time.perf_counter() - t0, 3)
        ingest_metrics = out / "ingest_metrics.json"
        if ingest_metrics.exists():   # 缺记录则入湖各步保持未绑定，核对不通过
            ledger.absorb(json.loads(ingest_metrics.read_text(encoding="utf-8")).get("operator_execution"),
                          route="ingest")
    else:
        ledger.waive(lambda s: s.get("route") in ("build", "ingest"), "复用已有入湖结果（--reuse-ingest）")
    if not args.build_nusc_root:
        ledger.waive(lambda s: s.get("route") == "build", "使用已有 bag，未跑构建段")
    from runner.ad_video_chain import validate_current_b1_ingest, validate_ingest_for_tier
    from runner.ad_video_gop_dataloader import load_ingest_result
    ingest = load_ingest_result(ingest_result)
    try:
        if not with_engine and not args.reuse_ingest and args.bag_root:
            validate_current_b1_ingest(ingest, args.tier, Path(args.bag_root) / args.tier / "bag_manifest.json")
        else:
            validate_ingest_for_tier(ingest, args.tier)
    except ValueError as exc:
        ap.error(str(exc))
    frozen = ingest["frozen_output"]

    # ---- 请求生成（单独计时，冻结后两路共用）----
    from runner.ad_video_sampling import CANDIDATE_ID
    freeze_sampling = ledger.resolve("ad_video_rt10_sampling", "ad_stage", route="requests")
    t0 = time.perf_counter()
    plan = freeze_sampling(frozen["frames_uri"], out / "requests", count=args.sample_count, seed=args.sample_seed)
    prep["request_generation_s"] = round(time.perf_counter() - t0, 6)
    if plan["produced"] == 0:
        reasons.append("sampling_produced_nothing")
    if plan["shortfall"] > 0:
        reasons.append(f"sampling_shortfall: 请求 {plan['requested_count']} 批，只得到 {plan['produced']} 批")
    req_file = plan["requests_file"]

    # ---- 媒体表（单独计时）----
    if with_engine:
        t0 = time.perf_counter()
        args.reuse_media = None
        ledger.resolve("ad_video_media_reference_import", "ad_stage", route="e")
        media_dir = _prepare_media(args, frozen, out, env_e)
        prep["media_prep_s"] = round(time.perf_counter() - t0, 3)
        if media_dir is None:
            return 1

    else:
        ledger.waive(lambda step: step.get("route") == "e", "public B1-only run")

    def dataloader(name: str, paths: str, python: str | None, route_env: dict, extra: list[str],
                   route: str) -> Path | None:
        result = out / f"dataloader_{name}_result.json"
        argv = ["scripts/pipelines/run_ad_video_gop_dataloader.py", "--frames-uri", frozen["frames_uri"],
                "--streams-uri", frozen["streams_uri"], "--ingest-result", str(ingest_result),
                "--request-file", req_file, "--paths", paths, "--batch-limit", "0", "--rounds", str(args.rounds), "--warmup", str(args.warmup),
                *common, "--decode-threads", str(args.decode_threads), *extra,
                "--out-dir", str(out / f"dataloader_{name}"), "--result-json", str(result),
                "--metrics-json", str(out / f"dataloader_{name}_metrics.json")]
        if not _run(f"取帧 {name}", argv, out / f"dataloader_{name}.log", route_env, python=python):
            return None
        ledger.absorb(_load(result, "pipeline_ad_video_gop_dataloader").get("operator_execution"), route=route)
        return result

    e_res = None
    if with_engine:
        record = media_dir / MEDIA_RECORD
        engine = args.media_engine_path or json.loads(record.read_text(encoding="utf-8"))["engine_path"]
        e_res = dataloader("rt10_engine", "e", args.media_python, env_e,
                           ["--media-uri", str(media_dir / MEDIA_TABLE), "--media-engine-path", engine,
                            "--media-build-record", str(record)], "e")
    fb_res = None
    if args.fb_media_engine_path:
        # FB：同一媒体表、同一请求、同一宿主，只换引擎 .so（构建记录单独冻结，preflight 照样逐项核对）
        fb_record = media_dir / "media_fork_build_record_fb.json"
        if not fb_record.is_file():
            print(f"FB 构建记录 {fb_record} 不存在：须由外部媒体引擎构建流程生成", file=sys.stderr)
        else:
            fb_res = dataloader("rt10_engine_fb", "e", args.media_python, env_e,
                                ["--media-uri", str(media_dir / MEDIA_TABLE), "--media-engine-path",
                                 args.fb_media_engine_path, "--media-build-record", str(fb_record)], "e_fb")
    b2_res = dataloader("rt10_pyav_b2_diag", "b2", None, env, [], "b2_diag") if args.diagnostic_b2 else None

    # ---- B1 容器候选（同一冻结请求，对拍引擎）----
    from runner.ad_video_b1_container import OFFICIAL_SHA256_BY_FORMAT
    b1c_json = out / "b1c_result.json"
    b1_pending = args.video_profile != "rgb24" and (not args.official
                                                    or not OFFICIAL_SHA256_BY_FORMAT.get(args.video_profile))
    b1c_ok = False
    if not b1_pending:
        argv = ["scripts/pipelines/run_ad_video_b1_container_candidate.py", "--ingest-result", str(ingest_result),
                "--requests", req_file, "--official", args.official, "--rounds", str(args.rounds), "--warmup", str(args.warmup), *common,
                "--out-dir", str(out / "b1c"), "--result-json", str(b1c_json)]
        if e_res is not None:
            argv += ["--compare", f"e={out / 'dataloader_rt10_engine' / 'ad_video_target_results.lance'}"]
        b1c_ok = _run("B1 容器候选", argv, out / "b1c.log", env)

    # ---- 汇总（候选身份；不借 pipeline_ad_video 的门）----
    from runner.ad_video_common import ANALYSIS_SCOPE, video_processing_metrics

    routes: dict[str, dict] = {}
    video: dict[str, dict | None] = {}
    engine_runs = ([("e", e_res)] if with_engine else []) + ([("e_fb", fb_res)] if args.fb_media_engine_path else [])
    for name, res in engine_runs:
        if res is None:
            reasons.append(f"engine_route_{name}_failed_to_run")
            continue
        e = _load(res, "pipeline_ad_video_gop_dataloader")
        media_engine = ((e.get("path_metrics") or {}).get("e") or {}).get("media_engine") or {}
        routes[name] = {"status": e.get("status"), "formal_sub": e.get("formal"),
                        "ffmpeg_variant": media_engine.get("ffmpeg_variant"),
                        "engine_sha256": media_engine.get("engine_sha256"),
                        "request_rollup_sha256": e.get("request_rollup_sha256"),
                        "n_ok": ((e.get("gates") or {}).get("details") or {}).get("n_ok"),
                        "failed_gates": [k for k, v in ((e.get("gates") or {}).get("gates") or {}).items() if not v],
                        "tensor_spec": {k: (e.get("tensor_spec") or {}).get(k) for k in
                                        ("example_batch_shape", "dtype", "color", "assembled_in", "runner",
                                         "resize_identity")}}
        video[name] = video_processing_metrics(((e.get("path_metrics") or {}).get("e") or {}).get("windows"))
        routes[name]["batch_wall_s_p50"] = (video[name] or {}).get("batch_wall_s_p50")
        if e.get("status") != "ok" or not e.get("formal") or routes[name]["failed_gates"]:
            reasons.append(f"engine_route_{name}_not_ok: {routes[name]['failed_gates']}")
    if b1_pending:
        # GRAY12LE 版维护者 B1 未登记：如实记为待提供，不算失败，也不拿其它实现顶替
        ledger.waive(lambda s: s.get("route") == "b1c", f"{args.video_profile} 版维护者 B1 尚未登记")
        routes["b1c"] = {"status": "pending_user_code",
                         "note": f"{args.video_profile} 版维护者 B1 official.py 尚未登记；登记后三路（B1 / B / FB）对比"}
    elif not b1c_json.exists():
        reasons.append("b1c_failed_to_run")
    else:
        b = json.loads(b1c_json.read_text(encoding="utf-8"))
        ledger.absorb(b.get("operator_execution"), route="b1c")
        routes["b1c"] = {"status": b.get("status"), "failure_reasons": b.get("failure_reasons"),
                         "request_rollup_sha256": (b.get("requests") or {}).get("request_rollup_sha256"),
                         "results": b.get("results"), "compare_routes": b.get("compare_routes"),
                         "build": {k: (b.get("build") or {}).get(k) for k in ("build_s", "cfr_contract_ok",
                                                                             "stream_bytes_total", "mp4_bytes_total")},
                         "tensor": b.get("tensor")}
        video["b1c"] = video_processing_metrics((b.get("timing") or {}).get("windows"))
        routes["b1c"]["batch_wall_s_p50"] = (video["b1c"] or {}).get("batch_wall_s_p50")
        prep["b1c_container_build_s"] = (b.get("build") or {}).get("build_s")
        if not b1c_ok or b.get("status") != "ok":
            reasons.append(f"b1c_not_ok: {b.get('failure_reasons')}")
    if b2_res is not None:
        d = _load(b2_res, "pipeline_ad_video_gop_dataloader")
        routes["b2_diagnostic"] = {"status": d.get("status"), "request_rollup_sha256": d.get("request_rollup_sha256"),
                                   "role": "诊断，不是主基线"}
    for name in ("e", "e_fb", "b1c"):
        if name in routes and routes[name].get("status") != "pending_user_code" and video.get(name) is None:
            reasons.append(f"{name}_video_processing_timing_missing: 子结果没有计时窗口记录")
    operator_execution = ledger.report()
    if operator_execution["consistent"] is False:
        reasons.append("operator_execution_inconsistent: " + json.dumps(
            {k: operator_execution[k] for k in ("unbound", "order_violations", "implicit")}, ensure_ascii=False))
    write_operator_receipt(operator_execution, "ads")
    rollups = {n: r.get("request_rollup_sha256") for n, r in routes.items() if r.get("status") != "pending_user_code"}
    same_requests = bool(rollups) and all(v == plan["request_rollup_sha256"] for v in rollups.values())
    if not same_requests:
        reasons.append(f"routes_not_same_requests: plan={plan['request_rollup_sha256']} routes={rollups}")
    result = {
        "pipeline_id": CANDIDATE_ID, "candidate": True, "status": "failed" if reasons else "ok",
        "failure_reasons": reasons, "formal": False,
        "formal_blockers": ["sampling_contract_unapproved", "b1_container_contract_unapproved"]
                           + (["b1_gray12le_code_pending"] if b1_pending else []),
        "formal_note": "rt10 随机 clip × 10 Hz 时间格是按用户工作解释实现的候选采样，配置待维护者核对；"
                       "b1c 容器适配未获批准。功能通过不等于正式验收，也不经过 pipeline_ad_video 的 16 个门",
        "tier": args.tier, "video_profile": args.video_profile, "sampling": plan, "same_requests_all_routes": same_requests, "request_rollups": rollups,
        "routes": routes, "main_routes": (["e"] if with_engine else []) + (["e_fb"] if args.fb_media_engine_path else []) + ["b1c"],
        "route_labels": {"b1c": "基线 B1（维护者 Lance + PyAV seek）", "e": "B（引擎，原版 FFmpeg）",
                         "e_fb": "FB（同一引擎，打七补丁的 FFmpeg）"}, "diagnostic_routes": ["b2"] if b2_res is not None else [],
        "build": build, "operator_execution": operator_execution,
        "timing": {"analysis_scope": ANALYSIS_SCOPE, ANALYSIS_SCOPE: video, "other_stages": prep},
        "exec": {"worker_tensor_size": args.worker_tensor_size, "use_ray": args.use_ray, "ray_num_cpus": args.ray_num_cpus,
                 "partitions": args.partitions, "udf_concurrency": args.udf_concurrency, "rounds": args.rounds, "warmup": args.warmup,
                 "udf_batch_size": args.udf_batch_size, "decode_threads": args.decode_threads,
                 "engine_decoder_threads_env": env_e.get("LANCE_FFMPEG_DECODER_THREADS"),
                 "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "TOKIO_WORKER_THREADS",
                                                               "LANCE_CPU_THREADS", "LANCE_IO_THREADS")},
                 "thread_policy": os.environ.get("VOLC_THREAD_POLICY")},
        "timing_note": "各段分别计时、分别报告，不相加。当前分析范围只看视频处理：各路线计时轮内，从冻结请求交给 Daft 到"
                       "本窗口 CPU 张量物化的窗口时间，两路用同一算法统计；构建、入湖、请求生成、媒体表与 B1 容器准备见 other_stages",
    }
    Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.result_json).write_text(json.dumps({CANDIDATE_ID: result}, ensure_ascii=False, indent=2, default=str),
                                      encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "failure_reasons", "formal", "formal_blockers",
                                             "same_requests_all_routes", "timing")}, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
