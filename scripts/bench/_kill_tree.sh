#!/usr/bin/env bash
# 递归杀进程树（供 sweep 的并发用例超时清理；抽出以便单测）。
#
# 为什么要它：phase-2 并发用例超时后，外层只杀直接子进程会**遗漏孙进程**
# （run_perf_rounds → run_perf_suite → ray raylet/gcs/worker），残留会污染下一点。
# 用 `pgrep -P`（按父 PID 找子，**不按名字匹配**）自顶向下递归杀，安全、不自杀调用方。
#
# 用法: source scripts/bench/_kill_tree.sh; kill_tree <root_pid> [SIGNAL=TERM]

kill_tree() {
  local pid="$1" sig="${2:-TERM}"
  [[ -n "$pid" ]] || return 0
  local kids k
  kids="$(pgrep -P "$pid" 2>/dev/null || true)"
  for k in $kids; do
    kill_tree "$k" "$sig"
  done
  kill -"$sig" "$pid" 2>/dev/null || true
}
