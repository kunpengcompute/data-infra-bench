#!/usr/bin/env bash
set -euo pipefail

# Canonical-media compatibility regression gate.
#
# Scope:
#   1. core_dual_engine: canonical text/image/audio/video formal matrix.
#   2. legacy_media_file_manifest: smoke/debug fallback must stay runnable.
#
# This is not the 14-pipeline target-matrix acceptance and does not run golden
# full. Use collect_d4_facts.sh for the full core fact/golden collection.
#
# Usage:
#   export VOLC_DE_BENCH_ROOT=${VOLC_DE_BENCH_ROOT:?set VOLC_DE_BENCH_ROOT to the de_bench data root}
#   PROFILE_NAME=smoke ROUNDS=1 bash scripts/validation/run_canonical_media_regression.sh

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${VOLC_DE_BENCH_ROOT:?set VOLC_DE_BENCH_ROOT}"

PROFILE_NAME="${PROFILE_NAME:-smoke}"
ROUNDS="${ROUNDS:-1}"
ENGINES="${ENGINES:-daft_ray datajuicer_native}"
OUT_ROOT="${OUT_ROOT:-$VOLC_DE_BENCH_ROOT/bench-results}"

echo "[canonical-media-regression] profile=$PROFILE_NAME rounds=$ROUNDS engines=$ENGINES out=$OUT_ROOT"

GROUP=core_dual_engine \
PROFILE_NAME="$PROFILE_NAME" \
ROUNDS="$ROUNDS" \
ENGINES="$ENGINES" \
OUT_ROOT="$OUT_ROOT" \
bash "$REPO/scripts/pipelines/run_all_pipelines.sh"

GROUP=legacy_media_file_manifest \
PROFILE_NAME="$PROFILE_NAME" \
ROUNDS="$ROUNDS" \
ENGINES="$ENGINES" \
OUT_ROOT="$OUT_ROOT" \
bash "$REPO/scripts/pipelines/run_all_pipelines.sh"

python3 "$REPO/scripts/capture/compare_engines.py" \
  --bench-summary --bench-stats --profile "$PROFILE_NAME" "$OUT_ROOT"
