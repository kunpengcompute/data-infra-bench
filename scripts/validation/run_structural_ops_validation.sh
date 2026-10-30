#!/usr/bin/env bash
set -uo pipefail

# One-shot validation for Daft-only structural / sink / join operators:
#   explode, anti_join, write_lance, read_lance round-trip.
#
# Usage on a benchmark host:
#   cd <repo> && git pull origin master && conda activate xarch
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
#   bash scripts/validation/run_structural_ops_validation.sh

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
export VOLC_DE_BENCH_ROOT="${VOLC_DE_BENCH_ROOT:?set VOLC_DE_BENCH_ROOT to the de_bench data root}"
HOST="${VOLC_BENCH_HOST:-$(uname -m)}"
OUT_DIR="${OUT_DIR:-$VOLC_DE_BENCH_ROOT/outputs/structural_ops/$HOST}"
LOG_DIR="$OUT_DIR/logs"
SUMMARY="$OUT_DIR/STRUCTURAL_OPS_SUMMARY.md"
FAILURES="$OUT_DIR/FAILED_TASKS.txt"

mkdir -p "$OUT_DIR" "$LOG_DIR"

log() {
  printf '[structural] %s\n' "$*"
}

run_step() {
  local name="$1"
  shift
  local log_path="$LOG_DIR/${name}.log"
  log "START $name"
  {
    echo "## $name"
    echo "cwd=$REPO_ROOT"
    echo "VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT"
    echo "cmd=$*"
    echo
    "$@"
  } >"$log_path" 2>&1
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    log "OK    $name  log=$log_path"
  else
    log "FAIL  $name  rc=$rc log=$log_path"
  fi
  return "$rc"
}

run_task() {
  local name="$1"
  local task="$2"
  run_step "$name" "$PYTHON" "$REPO_ROOT/runner/run_perf_suite.py" \
    --task "$task" --engine daft_ray --out_dir "$OUT_DIR"
}

write_summary() {
  "$PYTHON" - "$OUT_DIR" "$SUMMARY" "$FAILURES" <<'PY'
import glob
import json
import os
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
summary = Path(sys.argv[2])
failures = Path(sys.argv[3])

rows = []
failed = []
for p in sorted(glob.glob(str(out_dir / "*.json"))):
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    m = d.get("metrics") or {}
    task = d.get("task_id") or Path(p).name
    status = d.get("status")
    err = d.get("error")
    row = {
        "file": Path(p).name,
        "task": task,
        "status": status,
        "input_rows": m.get("input_rows"),
        "output_rows": m.get("output_rows"),
        "error": err,
    }
    rows.append(row)
    if status != "ok":
        failed.append(row)

lines = [
    "# Structural Ops Validation Summary",
    "",
    f"- out_dir: `{out_dir}`",
    "",
    "| Task | Status | Input Rows | Output Rows | Error | JSON |",
    "|---|---|---:|---:|---|---|",
]
for r in rows:
    err = (r["error"] or "").replace("|", "\\|")
    if len(err) > 160:
        err = err[:157] + "..."
    lines.append(
        f"| {r['task']} | {r['status']} | {r['input_rows']} | {r['output_rows']} | "
        f"{err or '-'} | `{r['file']}` |"
    )
summary.write_text("\n".join(lines) + "\n", encoding="utf-8")

if failed:
    failures.write_text(
        "\n".join(f"{r['task']}\t{r['status']}\t{r['error']}" for r in failed) + "\n",
        encoding="utf-8",
    )
else:
    try:
        failures.unlink()
    except FileNotFoundError:
        pass

print(summary)
if failed:
    print(failures)
    raise SystemExit(1)
PY
}

main() {
  cd "$REPO_ROOT" || exit 2
  : > "$FAILURES"

  log "repo=$REPO_ROOT"
  log "VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT"
  log "OUT_DIR=$OUT_DIR"

  local overall=0

  run_step "00_build_min_fixtures" bash "$REPO_ROOT/scripts/data/build_min_fixtures.sh" || overall=1

  run_task "01_video_explode" "tasks/video_explode_test.json" || overall=1
  run_task "02_text_anti_join" "tasks/text_anti_join_test.json" || overall=1
  run_task "03_text_lake_sink" "tasks/text_lake_sink_test.json" || overall=1
  run_task "04_text_lake_readback" "tasks/text_lake_readback_test.json" || overall=1

  if write_summary; then
    log "SUMMARY OK $SUMMARY"
  else
    overall=1
    log "SUMMARY HAS FAILURES $SUMMARY"
  fi

  log "logs=$LOG_DIR"
  log "summary=$SUMMARY"
  if [[ -s "$FAILURES" ]]; then
    log "failures=$FAILURES"
  fi

  return "$overall"
}

main "$@"
