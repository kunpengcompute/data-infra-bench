#!/usr/bin/env bash
set -uo pipefail

# Formal group runner.
#
# Default:
#   GROUP=core_dual_engine PROFILE_NAME=smoke ROUNDS=1
#
# Usage:
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
#   bash scripts/pipelines/run_all_pipelines.sh
#   GROUP=target_14 PROFILE_NAME=smoke bash scripts/pipelines/run_all_pipelines.sh
#   TASKS="image_laion_clean audio_asr_prep" bash scripts/pipelines/run_all_pipelines.sh

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG="${CONFIG:-$REPO/configs/pipelines/formal_pipelines.json}"
GROUP="${GROUP:-core_dual_engine}"
PROFILE_NAME="${PROFILE_NAME:-smoke}"

tasks_from_config() {
  python3 - "$CONFIG" "$GROUP" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
group = sys.argv[2]
groups = cfg.get("groups", {})
if group == "all":
    seen = []
    for name, g in groups.items():
        if name == "attribution_only":
            continue
        for t in g.get("tasks") or []:
            if t not in seen:
                seen.append(t)
    print(" ".join(seen))
elif group in groups:
    print(" ".join(groups[group].get("tasks") or []))
else:
    raise SystemExit(f"Unknown GROUP={group}. Available: {', '.join(sorted(groups))}, all (all includes legacy media regressions)")
PY
}

TASKS="${TASKS:-$(tasks_from_config)}"
if [[ -z "$TASKS" ]]; then
  echo "[pipelines][ERR] no tasks selected for GROUP=$GROUP" >&2
  exit 2
fi

echo "[pipelines] group=$GROUP profile=$PROFILE_NAME tasks=$TASKS"

"$REPO/scripts/pipelines/summarize_dataset_totals.py" --config "$CONFIG" --group "$GROUP" --format table || true

for TASK in $TASKS; do
  echo ""
  echo "========== FORMAL PIPELINE: $TASK =========="
  TASK="$TASK" PROFILE_NAME="$PROFILE_NAME" CONFIG="$CONFIG" \
    bash "$REPO/scripts/pipelines/run_pipeline.sh"
  RC=$?
  if [[ $RC -ne 0 ]]; then
    echo "[pipelines][ERR] stop at $TASK rc=$RC" >&2
    exit "$RC"
  fi
done

echo ""
echo "[pipelines] final summary profile=$PROFILE_NAME"
python3 "$REPO/scripts/capture/compare_engines.py" --bench-summary --bench-stats --profile "$PROFILE_NAME" "${OUT_ROOT:-${VOLC_DE_BENCH_ROOT:?}/bench-results}" || true
