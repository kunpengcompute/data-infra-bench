#!/usr/bin/env python3
"""P-4 归因：分析 BGE/vectorize 模型加载探针，判「加载是否真瓶颈」（只归因,不改复用）。

先带探针跑 vectorize（两机同输入同预算，Attribution 级）::

    export VOLC_MODEL_LOAD_DIAG=1
    export VOLC_MODEL_LOAD_DIAG_FILE=$OUT/model_load_$(uname -m).jsonl
    python -m runner.run_perf_suite --task tasks/pipeline_text_vectorize_full_min.json \
        --engine daft_ray --out_dir $OUT   # 用足够 into_partitions 才有多 worker

再分析::

    python scripts/bench/analyze_model_load.py \
        --diag $OUT/model_load_$(uname -m).jsonl \
        --run-json $OUT/pipeline_text_vectorize_full_min@v0__daft_ray__*.json

两机无共享 FS：各机各出一份，贴回聚合判读。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_records(diag_path: str) -> list[dict]:
    p = Path(diag_path)
    if not p.is_file():
        return []
    recs = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return recs


def _run_facts(run_json: str | None) -> tuple[float | None, int | None]:
    """从 run 结果 JSON 取 (elapsed_s, rows)；支持 glob（取最新）。"""
    if not run_json:
        return None, None
    matches = sorted(glob.glob(run_json))
    if not matches:
        return None, None
    d = json.loads(Path(matches[-1]).read_text(encoding="utf-8"))
    m = d.get("metrics") or {}
    elapsed = m.get("elapsed_s")
    rows = m.get("input_rows") or m.get("output_rows")
    return (float(elapsed) if elapsed else None), (int(rows) if rows else None)


def main() -> int:
    ap = argparse.ArgumentParser(description="analyze vectorize model-load probe (attribution)")
    ap.add_argument("--diag", required=True, help="模型加载探针 jsonl（VOLC_MODEL_LOAD_DIAG_FILE 产出）")
    ap.add_argument("--run-json", default=None, help="run 结果 JSON（取 elapsed_s + rows；支持 glob）")
    ap.add_argument("--run-elapsed", type=float, default=None, help="手动给运行时长(秒)，覆盖 --run-json")
    ap.add_argument("--rows", type=int, default=None, help="手动给行数，覆盖 --run-json")
    ap.add_argument("--out", default=None, help="分析结果写到该 JSON")
    args = ap.parse_args()

    from ops._model_load_probe import analyze

    recs = _load_records(args.diag)
    elapsed, rows = _run_facts(args.run_json)
    if args.run_elapsed is not None:
        elapsed = args.run_elapsed
    if args.rows is not None:
        rows = args.rows

    result = analyze(recs, run_elapsed_s=elapsed, rows=rows)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[model-load] diag={args.diag}  records={result.get('n_loads', 0)}")
    if result.get("status") != "ok":
        print(f"[model-load] {result.get('note')}")
        return 0
    print(f"[model-load] distinct_pids={result['distinct_pids']}  max_loads_per_pid={result['max_loads_per_pid']}"
          f"  redundant={result['redundant_loading']}  peak_concurrency={result.get('peak_concurrency')}"
          f"  concurrent_stampede={result.get('concurrent_stampede')}")
    fl = result["first_load_s"]
    print(f"[model-load] 首次加载时延(s): min={fl['min']} median={fl['median']} max={fl['max']}"
          f"  total_load_cpu_s={result['total_load_cpu_s']}(CPU秒和)  wall_clock_load_s={result['wall_clock_load_s']}(区间并集)")
    print(f"[model-load] 模型内存: footprint≈{result.get('model_footprint_mb')}MB  peak_rss={result.get('peak_rss_mb')}MB")
    if "run_elapsed_s" in result:
        print(f"[model-load] run_elapsed_s={result['run_elapsed_s']}  load_wall_fraction={result.get('load_wall_fraction')}(墙钟占比,判瓶颈用这个)"
              f"  load_cpu_fraction={result.get('load_cpu_fraction')}(CPU秒/墙秒,可>1)")
        if "overall_throughput_rows_s" in result:
            print(f"[model-load] 吞吐(rows/s): 整体={result['overall_throughput_rows_s']}  扣加载后推理={result['infer_throughput_rows_s']}")
    print(f"[model-load] 判决: {result['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
