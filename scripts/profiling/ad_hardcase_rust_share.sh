#!/usr/bin/env bash
# ============================================================
# AD hardcase 的 Rust 占比归因：native runner 单进程 + perf record 只采五阶段窗口（--control fifo），
# 再按 DSO 归类（scripts/profiling/perf_dso_share.py）。Ray 模式的调度进程会稀释采样，故只用 native。
#
# 用法：OUT=<dir> TIER=s10 bash scripts/profiling/ad_hardcase_rust_share.sh [run_ad_hardcase.py 额外参数]
#   产物：$OUT/perf.data  $OUT/rust_share.json  $OUT/metrics.json  $OUT/tables/*.lance
#   FREQ（默认 999Hz）可调；需 root 或 perf_event_paranoid<=1。
# ============================================================
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-$(bash "$REPO/scripts/env/resolve_py.sh")}"
: "${OUT:?需设 OUT=<输出目录>}"
TIER="${TIER:-s10}"
FREQ="${FREQ:-999}"
mkdir -p "$OUT"
CTL="$OUT/.perf_ctl.fifo"; ACK="$OUT/.perf_ack.fifo"
rm -f "$CTL" "$ACK"; mkfifo "$CTL" "$ACK"
trap 'rm -f "$CTL" "$ACK"' EXIT

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
       MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
VOLC_PERF_CTL_FIFO="$CTL" VOLC_PERF_ACK_FIFO="$ACK" \
  perf record -F "$FREQ" --delay=-1 --control "fifo:$CTL,$ACK" -o "$OUT/perf.data" -- \
  "$PY" "$REPO/scripts/pipelines/run_ad_hardcase.py" --tier "$TIER" \
    --out-dir "$OUT/tables" --metrics-json "$OUT/metrics.json" "$@"
"$PY" "$REPO/scripts/profiling/perf_dso_share.py" "$OUT/perf.data" --json "$OUT/rust_share.json"
