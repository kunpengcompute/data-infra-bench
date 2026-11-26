#!/usr/bin/env python3
"""跑 AD 视频入湖任务（pipeline_ad_video_rosbag_ingest，A–E）→ Lance 帧索引/码流表 + 分阶段指标 + 入湖门禁。

前置（一次性）：
    python scripts/data/build_nusc_tables_lance.py --nusc-root <nuScenes 根>       # nuScenes 元数据 → Lance
    python scripts/data/build_nusc_h265_rosbag.py --tables-dir fixtures/nusc_tables/<version> --tier s0 [--freeze]

跑::

    python scripts/pipelines/run_ad_video_ingest.py --tier s0 --out-dir $OUT/ad_video_ingest \\
        [--use-ray --ray-num-cpus 32] --metrics-json $OUT/ad_video_ingest_metrics.json

入湖门禁任一不过 → 退出码 1（产物保留，便于排查）。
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

_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
if os.environ.get("VOLC_THREAD_POLICY") != "library_default":   # out-of-box launches keep library defaults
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
    ap = argparse.ArgumentParser(description="AD video rosbag ingest (rosbag -> H.265 stream + frame index -> Lance)")
    ap.add_argument("--tables-dir", default=None, help="build_nusc_tables_lance 产物目录（默认唯一的 fixtures/nusc_tables/*）")
    ap.add_argument("--bag-root", default="fixtures/ad_video", help="build_nusc_h265_rosbag 产物根（相对 $VOLC_DE_BENCH_ROOT）")
    ap.add_argument("--tier", required=True, help="configs/ad_video_tiers.json 的分档：s0 / s10 / s100 / all")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--verify-bags", choices=("sha", "size"), default="sha",
                    help="计时前复核 bag：sha=逐文件 sha256（默认，正式档）/ size=只比字节数（formal=false）")
    ap.add_argument("--partitions", type=int, default=None)
    ap.add_argument("--use-ray", action="store_true")
    ap.add_argument("--ray-num-cpus", type=int, default=None)
    ap.add_argument("--cache-state", choices=("cold", "warm", "unknown"), default="unknown")
    ap.add_argument("--result-json", default=None, help="golden run_result（check_golden_acceptance --core-set deep_extension）")
    ap.add_argument("--metrics-json", default=None)
    args = ap.parse_args()

    import daft
    if args.use_ray:
        from runner.ray_profile import effective_ray_cpus, ray_init_args
        ray_cpus = effective_ray_cpus(args.ray_num_cpus)
        if ray_cpus:
            import ray
            if not ray.is_initialized():
                ray.init(address="local", ignore_reinit_error=True, include_dashboard=False, **ray_init_args(ray_cpus))
            daft.set_runner_ray()
        else:
            daft.set_runner_ray(address="local")
    else:
        daft.set_runner_native()
        if args.partitions:
            print(f"[ad-video-ingest] native runner 忽略 --partitions={args.partitions}")
            args.partitions = None

    from runner.ray_profile import record_primary_runtime
    record_primary_runtime("ads_ingest")
    from paths import resolve_data_path
    from runner.ad_video_rosbag_ingest import run_ad_video_ingest

    metrics = run_ad_video_ingest(str(_resolve_tables_dir(args.tables_dir)), str(resolve_data_path(args.bag_root)),
                                  args.out_dir, tier=args.tier, verify_bags_mode=args.verify_bags,
                                  partitions=args.partitions)
    metrics["runner"] = "daft_ray" if args.use_ray else "daft_native"
    metrics["ray_num_cpus"] = args.ray_num_cpus
    metrics["thread_env"] = {k: os.environ.get(k) for k in _THREAD_ENV}
    metrics["cache_state"] = args.cache_state
    if args.result_json:
        Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.result_json).write_text(json.dumps({"pipeline_ad_video_rosbag_ingest": metrics["run_result"]},
                                                     ensure_ascii=False, indent=2), encoding="utf-8")
    if args.metrics_json:
        Path(args.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_json).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    rr = metrics["run_result"]
    brief = {k: metrics[k] for k in ("dataset_version", "tier", "n_scenes", "runner", "stage_s", "total_s",
                                     "peak_rss_mb", "summary")}
    brief["formal"] = rr["formal"]
    brief["gates"] = {k: v["ok"] for k, v in rr["gates"]["gates"].items()}
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if rr["gates"]["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
