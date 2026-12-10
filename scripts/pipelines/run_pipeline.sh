#!/usr/bin/env bash
set -uo pipefail

# Formal single-pipeline runner.
#
# Usage:
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
#   TASK=pipeline_text_fineweb_minhash_lsh_v1 PROFILE_NAME=smoke bash scripts/pipelines/run_pipeline.sh
#   TASK=pipeline_image_full_min_v2 ENGINES="daft_ray" ROUNDS=1 bash scripts/pipelines/run_pipeline.sh
#
# Env overrides:
#   TASK / ENGINES / PROFILE_NAME / ROUNDS / OUT_ROOT / DAFT_PY / DJ_PY / FAIR_PROFILE

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG="${CONFIG:-$REPO/configs/pipelines/formal_pipelines.json}"
TASK="${TASK:-${1:-}}"
if [[ -z "$TASK" ]]; then
  echo "[pipeline][ERR] set TASK=<task_name> or pass task name as first arg" >&2
  exit 2
fi

DE="${VOLC_DE_BENCH_ROOT:?请先 export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT}"
CB="$(conda info --base 2>/dev/null || echo "${CONDA_PREFIX%/envs/*}")"
DAFT_PY="${DAFT_PY:-$CB/envs/xarch/bin/python}"
DJ_PY="${DJ_PY:-$CB/envs/xdj/bin/python}"
PROFILE_NAME="${PROFILE_NAME:-smoke}"
OUT_ROOT="${OUT_ROOT:-$DE/bench-results}"
if [[ -z "${DATA_JUICER_MODELS_CACHE:-}" ]]; then
  if [[ -f "$DE/models/lid.176.bin" ]]; then
    export DATA_JUICER_MODELS_CACHE="$DE/models"
  elif [[ -f "$(dirname "$DE")/de_bench/models/lid.176.bin" ]]; then
    export DATA_JUICER_MODELS_CACHE="$(dirname "$DE")/de_bench/models"
  fi
fi

read_cfg() {
  python3 - "$CONFIG" "$TASK" "$PROFILE_NAME" "$1" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
task = sys.argv[2]
profile = sys.argv[3]
field = sys.argv[4]
defaults = cfg.get("defaults", {})
pipe = (cfg.get("pipelines") or {}).get(task, {})
if field == "engines":
    print(" ".join(pipe.get("engines") or ["daft_ray"]))
elif field == "rounds":
    env_key = f"{profile}_rounds"
    print(defaults.get(env_key, 1))
elif field == "cluster_profile":
    print(json.dumps(defaults.get("cluster_profile", {"materialize_policy": "end", "timing_tier": "p0"}), separators=(",", ":")))
elif field == "known":
    print("1" if pipe else "0")
PY
}

if [[ "$(read_cfg known)" != "1" ]]; then
  echo "[pipeline][WARN] $TASK not listed in $CONFIG; defaulting to daft_ray only. Add it to formal_pipelines.json if it is a formal pipeline." >&2
fi

ENGINES="${ENGINES:-$(read_cfg engines)}"
ROUNDS="${ROUNDS:-$(read_cfg rounds)}"
FAIR_PROFILE="${FAIR_PROFILE:-$(read_cfg cluster_profile)}"

export RAY_LIFECYCLE="${RAY_LIFECYCLE:-warm}"
export CACHE_MODE="${CACHE_MODE:-warm}"
export NUMA_POLICY="${NUMA_POLICY:-cpunode0_membind0}"

py_for() {
  [[ "$1" == "datajuicer_native" ]] && echo "$DJ_PY" || echo "$DAFT_PY"
}

check_py() {
  "$1" -c "import sys" >/dev/null 2>&1
}

for ENGINE in $ENGINES; do
  PY="$(py_for "$ENGINE")"
  if ! check_py "$PY"; then
    echo "[pipeline][ERR] Python env not usable for $ENGINE: $PY" >&2
    exit 1
  fi
done

echo "[pipeline] task=$TASK engines=$ENGINES profile=$PROFILE_NAME rounds=$ROUNDS out=$OUT_ROOT"
echo "[pipeline] cluster_profile=$FAIR_PROFILE"

for ROUND in $(seq 1 "$ROUNDS"); do
  echo "########## $TASK ROUND $ROUND/$ROUNDS ##########"
  for ENGINE in $ENGINES; do
    PY="$(py_for "$ENGINE")"
    echo "----- $TASK / $ENGINE -----"
    TASK="$TASK" ENGINE="$ENGINE" PY="$PY" \
      PERF_LOCK_PROFILE="$PROFILE_NAME" PROFILE="$FAIR_PROFILE" MODE=timing \
      OUT_ROOT="$OUT_ROOT" bash "$REPO/scripts/capture/bench_capture.sh"
    RC=$?
    if [[ $RC -ne 0 ]]; then
      echo "[pipeline][ERR] $TASK / $ENGINE failed rc=$RC" >&2
      exit "$RC"
    fi
  done
done

echo "[pipeline] summary profile=$PROFILE_NAME task=$TASK"
python3 "$REPO/scripts/capture/compare_engines.py" --bench-summary --bench-stats --profile "$PROFILE_NAME" "$OUT_ROOT" || true
