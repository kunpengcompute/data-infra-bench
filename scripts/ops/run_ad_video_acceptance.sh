#!/bin/bash
# 视频处理总入口 pipeline_ad_video 的正确性验收：在 Ray 上跑一次 A–I（入湖、媒体表、PyAV B2 与 Lance 动态库引擎 E 取帧），
# 再跑一次 golden。正式运行统一用 Ray；本地执行器只作开发调试（run_ad_video.py 不加 --use-ray），不在此验收。
# 每一步按真实退出码判定，任一失败整体退出码为 1。不产出性能结论。
# 用法（仓库根目录）：
#   VOLC_DE_BENCH_ROOT=... PY_B=... PY_E=... FORK_ROOT=... bash scripts/ops/run_ad_video_acceptance.sh [OUT 目录]
# 必需环境变量：
#   VOLC_DE_BENCH_ROOT  数据根（bag 在 fixtures/ad_video/<TIER>，元数据表在 fixtures/nusc_tables）
#   PY_B       开源 Lance 环境的 python（入湖 + B2）
#   PY_E       媒体 fork 环境的 python（E），构建见 docs/ops/EXTENDED_PIPELINES.md §5.1
#   FORK_ROOT  Lance fork 仓库根（HEAD 须等于正式基线，已构建 target/release 下的引擎与 importer）
# 可选：TIER（默认 s10）、RAY_CPUS（默认 16）、RAY_PARTITIONS（默认 4）、RAY_UDF_CONCURRENCY（默认 4）、BATCHES_PER_QUERY（默认 1）、
# ROUNDS（默认 2）、SHAPES（默认 r1,r2g）。日志都在 OUT 下。
set -u
cd "$(dirname "$0")/../.."
: "${VOLC_DE_BENCH_ROOT:?先 export VOLC_DE_BENCH_ROOT}"
: "${PY_B:?先 export PY_B}"
: "${PY_E:?先 export PY_E}"
: "${FORK_ROOT:?先 export FORK_ROOT}"
TIER=${TIER:-s10}
RAY_CPUS=${RAY_CPUS:-16}
RAY_PARTITIONS=${RAY_PARTITIONS:-4}
RAY_UDF_CONCURRENCY=${RAY_UDF_CONCURRENCY:-4}
BATCHES_PER_QUERY=${BATCHES_PER_QUERY:-1}
ROUNDS=${ROUNDS:-2}
SHAPES=${SHAPES:-r1,r2g}
OUT=${1:-$VOLC_DE_BENCH_ROOT/bench-results/ad_video_acceptance_$(date +%m%d_%H%M)}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY_B")")/lib"
mkdir -p "$OUT"
FAILED=()
step() {   # step <名字> <日志> <命令...>：记录退出码，失败不中断，最后汇总
  local name=$1 log=$2; shift 2
  "$@" > "$log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] $name rc=$rc"
  [ $rc -eq 0 ] || FAILED+=("$name")
}
COMMON=(--tier "$TIER" --shapes "$SHAPES" --batch-limit 0 --batch-stride 1 --rounds "$ROUNDS"
        --media-python "$PY_E" --media-fork-root "$FORK_ROOT")

echo "commit=$(git rev-parse --short HEAD) host=$(hostname) arch=$(uname -m) tier=$TIER out=$OUT"
"$PY_B" -c "import daft, lance, av; print('B env: daft', daft.__version__, 'lance', lance.__version__, 'av', av.__version__)" || exit 1
LD_LIBRARY_PATH="$(dirname "$(dirname "$PY_E")")/lib" "$PY_E" -c "import daft, lance; print('E env: daft', daft.__version__, 'lance', lance.__version__)" || exit 1

step "ray" "$OUT/ray.log" "$PY_B" scripts/pipelines/run_ad_video.py "${COMMON[@]}" \
  --use-ray --ray-num-cpus "$RAY_CPUS" --partitions "$RAY_PARTITIONS" --udf-concurrency "$RAY_UDF_CONCURRENCY" --batches-per-query "$BATCHES_PER_QUERY" \
  --out-dir "$OUT/ray" --result-json "$OUT/ray_result.json"
if [ -f "$OUT/ray_result.json" ]; then
  step "golden ray" "$OUT/golden_ray.log" "$PY_B" scripts/validation/check_golden_acceptance.py --core-set deep_extension \
    --pipeline-id pipeline_ad_video --result-json "$OUT/ray_result.json"
else
  FAILED+=("golden ray（无结果文件）")
fi

echo "================ 汇总（$OUT）"
"$PY_B" - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
for runner in ("ray",):
    path = os.path.join(out, f"{runner}_result.json")
    if not os.path.exists(path):
        print(runner, "无结果")
        continue
    r = json.load(open(path, encoding="utf-8"))["pipeline_ad_video"]
    gates = r["gates"]["gates"]
    print(runner, "formal", r["formal"], "coverage", r["scope"]["coverage_mode"], "bag",
          (r["fingerprints"]["bag_rollup_sha256"] or "")[:12], "failed gates", [k for k, v in gates.items() if not v])
    agreement = r["gates"]["details"].get("route_agreement") or {}
    for shape, v in (agreement.get("by_shape") or {}).items():
        print(f"  {shape}: {v['identical_ok']}/{v['targets']} 目标两路线逐字节一致")
    for shape, paths in r.get("route_comparison", {}).items():   # 诊断，不是性能结论
        for path, m in paths.items():
            print(f"  {shape} {path}: lance={m.get('lance_version')} batch_p50={m.get('batch_wall_s_p50')}s"
                  f" read_calls={m.get('read_calls')} workers={m.get('udf_worker_processes')}")
PY
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "AD_VIDEO_ACCEPTANCE_PASS"
else
  echo "AD_VIDEO_ACCEPTANCE_FAIL：${#FAILED[@]} 步失败"; printf '  - %s\n' "${FAILED[@]}"; exit 1
fi
