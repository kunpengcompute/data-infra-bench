#!/usr/bin/env python3
"""B1 容器适配候选（实验，默认关闭，路线名 b1c）入口：同一份冻结入湖 + 同一份冻结请求，原样调用维护者冻结的
read_frames_batch_b1。构建 B1 Lance 数据时对 stream.bin 只封装、不重编码成 CFR MP4（单独计时，不计入取帧窗口，并记录存储），
取帧窗口用与其他路线相同的公共缩放与 worker 内张量组装；停表后与独立 oracle、其他路线结果表逐目标对拍。

这不是用户正式 B1 原始码流路线（容器 PTS 为名义帧率时间，见 runner/ad_video_b1_container.py），结果恒为 formal=false。

    python scripts/pipelines/run_ad_video_b1_container_candidate.py \\
        --ingest-result <out>/ingest_result.json --requests <out>/dataloader_t10_engine/ad_video_requests.jsonl \\
        --official <official.py> --worker-tensor-size 1280x704 --use-ray --ray-num-cpus 16 --partitions 4 \\
        --udf-concurrency 4 --compare e=<out>/dataloader_t10_engine/ad_video_target_results.lance \\
        --out-dir <out>/b1c --result-json <out>/b1c_result.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ingest-result", required=True, help="入湖 --result-json（含冻结 frames / streams）")
    ap.add_argument("--requests", required=True, help="冻结请求 JSONL（与其他路线同一份）")
    ap.add_argument("--official", required=True, help="维护者 official.py（按冻结 SHA256 校验）")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--result-json", required=True)
    ap.add_argument("--worker-tensor-size", default="1280x704")
    ap.add_argument("--fps", type=int, default=None, help="名义帧率；默认取 configs/ad_video_tiers.json encoder.framerate")
    ap.add_argument("--stream-root", default=None)
    ap.add_argument("--use-ray", action="store_true")
    ap.add_argument("--ray-num-cpus", type=int, default=None)
    ap.add_argument("--partitions", type=int, default=1)
    ap.add_argument("--udf-concurrency", type=int, default=1)
    ap.add_argument("--udf-batch-size", type=int, default=64)
    ap.add_argument("--batches-per-query", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0, help="计时轮之前的预热轮（不计时、不进结果）")
    ap.add_argument("--compare", action="append", default=[], help="name=<ad_video_target_results.lance>，可多次")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()

    import daft
    if args.use_ray:
        import ray
        if not ray.is_initialized():
            from runner.ray_profile import ray_init_args
            ray.init(address="local", ignore_reinit_error=True, include_dashboard=False, **ray_init_args(args.ray_num_cpus))
        daft.set_runner_ray(address="local")
    else:
        daft.set_runner_native()

    from runner.ray_profile import record_primary_runtime
    record_primary_runtime("ads_b1")
    from runner.ad_video_b1_container import run_b1c_candidate
    from runner.ad_video_gop_dataloader import ExecConfig, load_ingest_result
    ingest = load_ingest_result(args.ingest_result)
    frozen = ingest["frozen_output"]
    fps = args.fps or json.loads((_REPO / "configs" / "ad_video_tiers.json").read_text(encoding="utf-8"))["encoder"]["framerate"]
    reqs = [json.loads(x) for x in Path(args.requests).read_text(encoding="utf-8").splitlines() if x.strip()]
    cfg = ExecConfig(runner="ray" if args.use_ray else "native", ray_num_cpus=args.ray_num_cpus,
                     partitions=args.partitions, udf_concurrency=args.udf_concurrency,
                     udf_batch_size=args.udf_batch_size, batches_per_query=args.batches_per_query,
                     worker_tensor_size=args.worker_tensor_size)
    compare = dict(x.split("=", 1) for x in args.compare)
    report = run_b1c_candidate(frozen["frames_uri"], frozen["streams_uri"], args.out_dir, ingest_result=ingest,
                               requests=reqs, official_path=args.official, exec_config=cfg, fps=int(fps),
                               rounds=args.rounds, warmup=args.warmup, stream_root=args.stream_root, compare_results=compare,
                               ffmpeg=args.ffmpeg)
    Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.result_json).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    brief = {k: report.get(k) for k in ("status", "failure_reasons", "formal", "formal_blockers", "candidate",
                                        "requests", "results", "compare_routes")}
    brief["build"] = {k: (report.get("build") or {}).get(k) for k in ("build_s", "streams", "cfr_contract_ok",
                                                                      "stream_bytes_total", "mp4_bytes_total")}
    print(json.dumps(brief, ensure_ascii=False, indent=2, default=str))
    return 0 if report.get("status") == "ok" else 1   # 功能失败（含轮间不一致、对拍不一致）一律非零退出


if __name__ == "__main__":
    raise SystemExit(main())
