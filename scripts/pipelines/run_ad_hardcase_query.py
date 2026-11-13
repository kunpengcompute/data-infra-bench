#!/usr/bin/env python3
"""难例挖掘 I 的独立候选（pipeline_ad_hardcase_query@v1，实验）入口：读 pipeline_ad_hardcase_core@v1 的产出，
只做场景统计、回归集（anti_join + checkpoint）与（有模型链时）向量索引 + Top-K 检索；输出写新路径，源表只读。

    python scripts/pipelines/run_ad_hardcase.py --tier s10 --skip-stage-i --out-dir $OUT/core \\
        --result-json $OUT/core_result.json
    python scripts/pipelines/run_ad_hardcase_query.py --core-result $OUT/core_result.json \\
        --tables-dir <fixtures/nusc_tables/v1.0-mini> --out-dir $OUT/query --result-json $OUT/query_result.json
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
    ap.add_argument("--core-result", required=True, help="run_ad_hardcase.py --skip-stage-i 的 --result-json")
    ap.add_argument("--tables-dir", required=True, help="与核心运行同一份 nuScenes 元数据 Lance 表")
    ap.add_argument("--scope-config", default=None)
    ap.add_argument("--out-dir", required=True, help="新路径；不得与核心产出目录相同或嵌套")
    ap.add_argument("--checkpoint-uri", default=None, help="回归集 checkpoint（跨次增量）；默认放在本次输出目录")
    ap.add_argument("--use-ray", action="store_true")
    ap.add_argument("--ray-num-cpus", type=int, default=None)
    ap.add_argument("--result-json", required=True)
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

    from runner.ad_hardcase_query import QUERY_PIPELINE_ID, HardcaseQueryInputError, run_ad_hardcase_query
    try:
        rr = run_ad_hardcase_query(args.core_result, args.tables_dir, args.out_dir,
                                   checkpoint_uri=args.checkpoint_uri, scope_config=args.scope_config)
    except HardcaseQueryInputError as exc:
        print(f"[ad-hardcase-query] 拒绝：{exc}", file=sys.stderr)
        return 2
    rr["runner"] = "daft_ray" if args.use_ray else "daft_native"
    Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.result_json).write_text(json.dumps({QUERY_PIPELINE_ID: rr}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: rr.get(k) for k in ("status", "formal", "formal_blockers", "gates", "query_s", "phase_s", "prep")},
                     ensure_ascii=False, indent=2))
    return 0 if rr["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
