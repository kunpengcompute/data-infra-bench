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


def _load(path: Path, key: str) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw.get(key) or raw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tier", required=True)
    ap.add_argument("--tables-dir", default=None)
    ap.add_argument("--bag-root", default=None)
    ap.add_argument("--build-nusc-root", default=None, help="给出则先跑构建段（单独计时）")
    ap.add_argument("--build-workers", type=int, default=6)
    ap.add_argument("--ray-build", action="store_true", help="统一任务入口将构建编码任务也交给 Ray")
    ap.add_argument("--reuse-ingest", default=None, help="已有入湖 --result-json；给出则跳过构建与入湖")
    ap.add_argument("--sample-count", type=int, required=True, help="要采的 rt10 批数（每批 18 个目标）")
    ap.add_argument("--sample-seed", type=int, default=20261112)
    ap.add_argument("--media-python", required=True)
    ap.add_argument("--media-fork-root", required=True)
    ap.add_argument("--media-engine-path", default=None)
    ap.add_argument("--media-importer", default=None)
    ap.add_argument("--official", required=True, help="维护者 B1 official.py（按冻结 SHA256 校验）")
    ap.add_argument("--worker-tensor-size", default="1280x704")
    ap.add_argument("--diagnostic-b2", action="store_true", help="另跑 B2 作诊断（不是主基线）")
    ap.add_argument("--use-ray", action="store_true")
    ap.add_argument("--ray-num-cpus", type=int, default=None)
    ap.add_argument("--partitions", type=int, default=1)
    ap.add_argument("--ingest-partitions", type=int, default=None,
                    help="统一入口显式传入的入湖分区；不给时保留历史入湖默认")
    ap.add_argument("--udf-concurrency", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--result-json", required=True)
    args = ap.parse_args()
    if args.build_nusc_root and (args.bag_root or args.reuse_ingest):
        ap.error("--build-nusc-root 与 --bag-root / --reuse-ingest 互斥")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("VOLC_UDF_CONCURRENCY", None)
    env.pop("VOLC_UDF_USE_PROCESS", None)
    env_e = {**env, "LD_LIBRARY_PATH": str(Path(args.media_python).parent.parent / "lib")}
    ray = ["--use-ray"] + (["--ray-num-cpus", str(args.ray_num_cpus)] if args.ray_num_cpus else []) if args.use_ray else []
    common = ["--partitions", str(args.partitions), "--udf-concurrency", str(args.udf_concurrency),
              "--worker-tensor-size", args.worker_tensor_size, *ray]
    prep: dict[str, float | None] = {}     # 视频处理以外各段的耗时：单独报告，不属于当前分析范围
    reasons: list[str] = []

    # ---- 构建 + 入湖 ----
    build = None
    if args.build_nusc_root:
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
    from runner.ad_video_chain import validate_ingest_for_tier
    from runner.ad_video_gop_dataloader import load_ingest_result
    ingest = load_ingest_result(ingest_result)
    try:
        validate_ingest_for_tier(ingest, args.tier)
    except ValueError as exc:
        ap.error(str(exc))
    frozen = ingest["frozen_output"]

    # ---- 请求生成（单独计时，冻结后两路共用）----
    from runner.ad_video_sampling import CANDIDATE_ID, freeze_sampling
    t0 = time.perf_counter()
    plan = freeze_sampling(frozen["frames_uri"], out / "requests", count=args.sample_count, seed=args.sample_seed)
    prep["request_generation_s"] = round(time.perf_counter() - t0, 6)
    if plan["produced"] == 0:
        reasons.append("sampling_produced_nothing")
    if plan["shortfall"] > 0:
        reasons.append(f"sampling_shortfall: 请求 {plan['requested_count']} 批，只得到 {plan['produced']} 批")
    req_file = plan["requests_file"]

    # ---- 媒体表（单独计时）----
    t0 = time.perf_counter()
    args.reuse_media = None
    media_dir = _prepare_media(args, frozen, out, env_e)
    prep["media_prep_s"] = round(time.perf_counter() - t0, 3)
    if media_dir is None:
        return 1

    def dataloader(name: str, paths: str, python: str | None, route_env: dict, extra: list[str]) -> Path | None:
        result = out / f"dataloader_{name}_result.json"
        argv = ["scripts/pipelines/run_ad_video_gop_dataloader.py", "--frames-uri", frozen["frames_uri"],
                "--streams-uri", frozen["streams_uri"], "--ingest-result", str(ingest_result),
                "--request-file", req_file, "--paths", paths, "--batch-limit", "0", "--rounds", str(args.rounds),
                *common, *extra, "--out-dir", str(out / f"dataloader_{name}"), "--result-json", str(result),
                "--metrics-json", str(out / f"dataloader_{name}_metrics.json")]
        return result if _run(f"取帧 {name}", argv, out / f"dataloader_{name}.log", route_env, python=python) else None

    record = media_dir / MEDIA_RECORD
    engine = args.media_engine_path or json.loads(record.read_text(encoding="utf-8"))["engine_path"]
    e_res = dataloader("rt10_engine", "e", args.media_python, env_e,
                       ["--media-uri", str(media_dir / MEDIA_TABLE), "--media-engine-path", engine,
                        "--media-build-record", str(record)])
    b2_res = dataloader("rt10_pyav_b2_diag", "b2", None, env, []) if args.diagnostic_b2 else None

    # ---- B1 容器候选（同一冻结请求，对拍引擎）----
    b1c_json = out / "b1c_result.json"
    argv = ["scripts/pipelines/run_ad_video_b1_container_candidate.py", "--ingest-result", str(ingest_result),
            "--requests", req_file, "--official", args.official, "--rounds", str(args.rounds), *common,
            "--out-dir", str(out / "b1c"), "--result-json", str(b1c_json)]
    if e_res is not None:
        argv += ["--compare", f"e={out / 'dataloader_rt10_engine' / 'ad_video_target_results.lance'}"]
    b1c_ok = _run("B1 容器候选", argv, out / "b1c.log", env)

    # ---- 汇总（候选身份；不借 pipeline_ad_video 的门）----
    from runner.ad_video_common import ANALYSIS_SCOPE, video_processing_metrics

    routes: dict[str, dict] = {}
    video: dict[str, dict | None] = {}
    if e_res is None:
        reasons.append("engine_route_failed_to_run")
    else:
        e = _load(e_res, "pipeline_ad_video_gop_dataloader")
        routes["e"] = {"status": e.get("status"), "formal_sub": e.get("formal"),
                       "request_rollup_sha256": e.get("request_rollup_sha256"),
                       "n_ok": ((e.get("gates") or {}).get("details") or {}).get("n_ok"),
                       "failed_gates": [k for k, v in ((e.get("gates") or {}).get("gates") or {}).items() if not v],
                       "tensor_spec": {k: (e.get("tensor_spec") or {}).get(k) for k in
                                       ("example_batch_shape", "dtype", "assembled_in", "runner", "resize_identity")},
                       }
        video["e"] = video_processing_metrics(((e.get("path_metrics") or {}).get("e") or {}).get("windows"))
        routes["e"]["batch_wall_s_p50"] = (video["e"] or {}).get("batch_wall_s_p50")
        if e.get("status") != "ok" or not e.get("formal") or routes["e"]["failed_gates"]:
            reasons.append(f"engine_route_not_ok: {routes['e']['failed_gates']}")
    if not b1c_json.exists():
        reasons.append("b1c_failed_to_run")
    else:
        b = json.loads(b1c_json.read_text(encoding="utf-8"))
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
    for name in ("e", "b1c"):
        if name in routes and video.get(name) is None:
            reasons.append(f"{name}_video_processing_timing_missing: 子结果没有计时窗口记录")
    rollups = {n: r.get("request_rollup_sha256") for n, r in routes.items()}
    same_requests = bool(rollups) and all(v == plan["request_rollup_sha256"] for v in rollups.values())
    if not same_requests:
        reasons.append(f"routes_not_same_requests: plan={plan['request_rollup_sha256']} routes={rollups}")
    result = {
        "pipeline_id": CANDIDATE_ID, "candidate": True, "status": "failed" if reasons else "ok",
        "failure_reasons": reasons, "formal": False,
        "formal_blockers": ["sampling_contract_unapproved", "b1_container_contract_unapproved"],
        "formal_note": "rt10 随机 clip × 10 Hz 时间格是按用户工作解释实现的候选采样，配置待维护者核对；"
                       "b1c 容器适配未获批准。功能通过不等于正式验收，也不经过 pipeline_ad_video 的 16 个门",
        "tier": args.tier, "sampling": plan, "same_requests_all_routes": same_requests, "request_rollups": rollups,
        "routes": routes, "main_routes": ["e", "b1c"], "diagnostic_routes": ["b2"] if b2_res is not None else [],
        "build": build,
        "timing": {"analysis_scope": ANALYSIS_SCOPE, ANALYSIS_SCOPE: video, "other_stages": prep},
        "exec": {"worker_tensor_size": args.worker_tensor_size, "use_ray": args.use_ray, "ray_num_cpus": args.ray_num_cpus,
                 "partitions": args.partitions, "udf_concurrency": args.udf_concurrency, "rounds": args.rounds},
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
