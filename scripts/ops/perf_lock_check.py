#!/usr/bin/env python3
"""Performance-lock preflight/post-run checker.

Examples:
  python3 scripts/ops/perf_lock_check.py --profile fair_e2e \
    --task tasks/pipeline_text_fineweb_minhash_lsh_v1.json \
    --engine daft_ray \
    --cluster_profile '{"ray_num_cpus":4,"dj_np":4,"materialize_policy":"end","timing_tier":"p0"}'

  python3 scripts/ops/perf_lock_check.py --result /path/to/result.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from runner.perf_lock import evaluate_perf_lock  # noqa: E402


def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_cluster_profile(args: argparse.Namespace) -> dict:
    if args.cluster_profile_file:
        return _read_json(args.cluster_profile_file)
    if args.cluster_profile:
        return json.loads(args.cluster_profile)
    return {}


def main() -> None:
    ap = argparse.ArgumentParser(description="性能锁 preflight/post-run checker")
    ap.add_argument("--profile", default=None, help="smoke / fair_e2e / scale / attribution / engine_best or JSON path")
    ap.add_argument("--task", help="Task JSON path for preflight")
    ap.add_argument("--engine", help="Engine id: daft_ray/datajuicer_native")
    ap.add_argument("--cluster_profile", help="Cluster profile JSON string")
    ap.add_argument("--cluster-profile-file", help="Cluster profile JSON file")
    ap.add_argument("--mode", default="timing", help="timing/profile/perfrecord")
    ap.add_argument("--result", help="Existing run_perf_suite result JSON for post-run validation")
    ap.add_argument("--env-only", action="store_true",
                    help="只校验机器/环境层(线程锁/governor/swap/NUMA/ulimit),跳过 cluster_profile 与 result;"
                         "用于纯机器 preflight,避免无跑批配置时误报 materialize_policy/timing_tier 缺失")
    ap.add_argument("--out", help="Write perf_lock JSON block to file")
    ap.add_argument("--no-fail", action="store_true", help="Always exit 0; useful for exploratory scripts")
    args = ap.parse_args()

    task = None
    result = None
    cluster_profile = _load_cluster_profile(args)
    engine = args.engine
    task_path = args.task
    profile = args.profile

    if args.result:
        result = _read_json(args.result)
        task = result.get("task_spec")
        cluster_profile = result.get("cluster_profile") or cluster_profile
        engine = result.get("engine_id") or engine
        profile = profile or (result.get("perf_lock") or {}).get("profile")
    elif args.task:
        task = _read_json(args.task)

    if not profile:
        profile = "fair_e2e"

    block = evaluate_perf_lock(
        profile,
        cluster_profile=cluster_profile,
        task=task,
        task_path=task_path,
        engine_id=engine,
        mode=args.mode,
        result=result,
        env_meta=((result or {}).get("resources") or {}).get("env"),
        env_only=args.env_only,
    )
    text = json.dumps(block, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if block["status"] == "fail" and not args.no_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
