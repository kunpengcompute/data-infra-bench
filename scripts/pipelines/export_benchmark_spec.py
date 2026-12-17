#!/usr/bin/env python3
"""导出公开用例的 Benchmark Spec。

  python scripts/pipelines/export_benchmark_spec.py --case-id BM-VID-01 --out spec.json
  python scripts/pipelines/export_benchmark_spec.py --all --out benchmark_spec_all.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description="导出公开用例的 Benchmark Spec")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pipeline-id", help="单条 pipeline")
    g.add_argument("--case-id", help="业务用例编号，例如 BM-VID-01")
    g.add_argument("--all", "--primary", action="store_true", help="全部公开用例及汇总")
    ap.add_argument("--out", default=None, help="输出 JSON 路径(不给则打印到 stdout)")
    ap.add_argument("--timings-json", default=None,
                    help="单条:含 operator_timings 的运行 metrics JSON,按 order+dj_ops 回挂执行算子耗时")
    args = ap.parse_args()

    from runner.benchmark_spec import (
        attach_operator_timings,
        compile_all,
        compile_case_spec,
        compile_pipeline_spec,
        to_stable_json,
    )
    if args.all:
        if args.timings_json:
            ap.error("--timings-json requires --case-id or --pipeline-id")
        obj = compile_all()
    else:
        obj = compile_case_spec(args.case_id) if args.case_id else compile_pipeline_spec(args.pipeline_id)
        if args.timings_json:
            m = json.loads(Path(args.timings_json).read_text(encoding="utf-8"))
            obj = attach_operator_timings(obj, m.get("operator_timings") or [])
    text = to_stable_json(obj)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        n = obj.get("n_pipelines", 1)
        print(f"[benchmark-spec] 导出 {n} 条 → {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
