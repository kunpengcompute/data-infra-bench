#!/usr/bin/env python3
"""运行 AD GOP dataloader（F–I）：冻结输入 → 请求 → Daft 规划 + 解码 UDF（native / Ray）→ CPU 张量 → oracle/golden 产物。

计时边界见 runner.ad_video_gop_dataloader.TIMING_BOUNDARY；单次运行只是正确性，不是吞吐结论。
native 与 Ray 对比时，第二次运行用第一次输出目录里的 ad_video_requests.jsonl 作 --request-file。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _json_rows(path: str | None) -> list[dict] | None:
    if path is None:
        return None
    raw = Path(path).read_text(encoding="utf-8")
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    value = json.loads(raw)
    if not isinstance(value, list):
        raise SystemExit("--request-file 必须是 JSON list 或 JSONL")
    return value


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames-uri", required=True, help="M1 ad_video_frames.lance（固定版本）")
    ap.add_argument("--streams-uri", required=True, help="M1 ad_video_streams.lance（固定版本）")
    ap.add_argument("--ingest-result", required=True, help="M1 的 --result-json；内含冻结版本和 rollup")
    ap.add_argument("--stream-root", help="streams 表 stream_key 的根目录；默认 streams 表所在目录（整个入湖目录拷到别的机器即可）")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shape", choices=("r1", "r2s"), default="r1")
    ap.add_argument("--paths", default="b1,b2", help="逗号分隔：b1,b2")
    ap.add_argument("--batch-limit", type=int, default=1, help="最多保留的 batch 数；0 = 不限")
    ap.add_argument("--batch-stride", type=int, default=1, help="候选 batch 等间隔抽样（覆盖全部 clip）")
    ap.add_argument("--request-file", help="冻结请求 JSON 或 JSONL（复跑 / 跨 runner / C 负例），给出后忽略 --shape")
    ap.add_argument("--use-ray", action="store_true")
    ap.add_argument("--ray-num-cpus", type=int, default=None)
    ap.add_argument("--partitions", type=int, default=1, help="Ray 下 B1 目标行 / B2 (batch,stream) 组行的分区数")
    ap.add_argument("--udf-concurrency", type=int, default=1, help="每个解码 UDF 的实例数")
    ap.add_argument("--udf-use-process", action="store_true", help="native 下解码 UDF 放进独立进程")
    ap.add_argument("--udf-batch-size", type=int, default=64)
    ap.add_argument("--decode-threads", type=int, default=1, help="libavcodec 线程数（1 = 单线程基线）")
    ap.add_argument("--batches-per-query", type=int, default=1, help="每个计时窗口（一次 Daft 查询）的 batch 数")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--result-json", help="golden run_result")
    ap.add_argument("--metrics-json")
    args = ap.parse_args()

    import daft
    if args.use_ray:
        import ray
        if not ray.is_initialized():
            ray.init(address="local", num_cpus=args.ray_num_cpus, ignore_reinit_error=True, include_dashboard=False)
        daft.set_runner_ray(address="local")
    else:
        daft.set_runner_native()

    from runner.ad_video_gop_dataloader import ExecConfig, load_ingest_result, run_ad_video_gop_dataloader
    cfg = ExecConfig(runner="ray" if args.use_ray else "native", ray_num_cpus=args.ray_num_cpus,
                     partitions=args.partitions, udf_concurrency=args.udf_concurrency,
                     udf_use_process=args.udf_use_process, udf_batch_size=args.udf_batch_size,
                     decode_threads=args.decode_threads, batches_per_query=args.batches_per_query)
    metrics = run_ad_video_gop_dataloader(
        args.frames_uri, args.streams_uri, args.out_dir,
        ingest_result=load_ingest_result(args.ingest_result), shape=args.shape,
        paths=tuple(x.strip() for x in args.paths.split(",") if x.strip()), batch_limit=args.batch_limit or None, batch_stride=args.batch_stride,
        request_rows=_json_rows(args.request_file), exec_config=cfg, rounds=args.rounds, warmup=args.warmup,
        stream_root=args.stream_root,
    )
    if args.result_json:
        Path(args.result_json).write_text(json.dumps({"pipeline_ad_video_gop_dataloader": metrics["run_result"]},
                                                      ensure_ascii=False, indent=2), encoding="utf-8")
    if args.metrics_json:
        Path(args.metrics_json).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    rr = metrics["run_result"]
    brief = {k: metrics[k] for k in ("shape", "paths", "requests", "unique_gops", "read_ranges")}
    brief["path_metrics"] = {p: {k: v for k, v in m.items() if k != "windows"} for p, m in metrics["path_metrics"].items()}
    brief.update({"formal": rr["formal"], "gates": rr["gates"]["gates"], "tensor": rr["tensor_spec"].get("example_batch_shape"),
                  "request_rollup_sha256": rr["request_rollup_sha256"]})
    if not rr["gates"]["all_ok"]:
        brief["details"] = rr["gates"]["details"]
    print(json.dumps(brief, ensure_ascii=False, indent=2, default=str))
    return 0 if metrics["run_result"]["gates"]["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
