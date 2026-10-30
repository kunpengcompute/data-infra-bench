#!/usr/bin/env bash
set -uo pipefail
# ============================================================
# cleanup_bench_artifacts:归档/清理测试区 bench-results,保持工作目录干净。
#   **安全优先**:默认 dry-run 只打印将做什么;--apply 才真动;且**只移动到 archive/,不删除结果数据**。
#   唯一会真删的是 __pycache__(可重建,且 --apply 才删)。
#
# 做三件事:
#   1. bench-results/<ts> 时间戳目录:保留最新 KEEP 个,其余移到 $ARCHIVE/bench-results/。
#   2. __pycache__ / *.pyc:清理(仅 --apply)。
#   3. 打印保留/归档清单,便于复核。
#
# 用法:
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
#   bash scripts/ops/cleanup_bench_artifacts.sh              # dry-run,只看计划
#   bash scripts/ops/cleanup_bench_artifacts.sh --apply      # 真执行
#   KEEP=10 bash scripts/ops/cleanup_bench_artifacts.sh --apply
#
# 可覆盖:KEEP(保留最新几个时间戳目录,默认 5) / ARCHIVE(归档根,默认 $DE/archive)
# ============================================================
APPLY=0
[[ "${1:-}" == "--apply" ]] && APPLY=1
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DE="${VOLC_DE_BENCH_ROOT:?请先 export VOLC_DE_BENCH_ROOT}"
BR="$DE/bench-results"
KEEP="${KEEP:-5}"
ARCHIVE="${ARCHIVE:-$DE/archive}"
TS_NOW="$(date +%Y%m%d_%H%M%S)"

_do() {  # 打印 + (apply 时)执行
  echo "    $*"
  [[ "$APPLY" == "1" ]] && eval "$@"
}

echo "[cleanup] mode=$([[ $APPLY == 1 ]] && echo APPLY || echo DRY-RUN)  keep=$KEEP  archive=$ARCHIVE"

# 1) bench-results 时间戳目录归档(保留最新 KEEP 个)
if [[ -d "$BR" ]]; then
  mapfile -t TSDIRS < <(find "$BR" -maxdepth 1 -mindepth 1 -type d -printf '%f\n' | sort)
  total=${#TSDIRS[@]}
  if (( total > KEEP )); then
    drop=$(( total - KEEP ))
    echo "[cleanup] bench-results 共 $total 个时间戳目录 → 保留最新 $KEEP,归档最旧 $drop:"
    _do "mkdir -p '$ARCHIVE/bench-results'"
    for d in "${TSDIRS[@]:0:$drop}"; do
      _do "mv '$BR/$d' '$ARCHIVE/bench-results/$d'"
    done
    echo "[cleanup] 保留: ${TSDIRS[*]:$drop}"
  else
    echo "[cleanup] bench-results 仅 $total 个目录(≤ keep=$KEEP),不归档。"
  fi
else
  echo "[cleanup] 无 $BR,跳过时间戳归档。"
fi

# 2) __pycache__ / *.pyc(仅 repo 内;可重建,--apply 才删)
echo "[cleanup] __pycache__ / *.pyc(repo 内):"
pyc_dirs=$(find "$REPO" -type d -name __pycache__ 2>/dev/null | wc -l)
echo "    发现 $pyc_dirs 个 __pycache__ 目录"
if [[ "$APPLY" == "1" ]]; then
  find "$REPO" -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
  find "$REPO" -type f -name '*.pyc' -delete 2>/dev/null
  echo "    已清理"
fi

# 3) 复核提示
echo "[cleanup] done.$([[ $APPLY == 0 ]] && echo ' (DRY-RUN — 加 --apply 真执行)')"
echo "[cleanup] 归档区: $ARCHIVE/bench-results/  (数据未删,可随时取回)"
