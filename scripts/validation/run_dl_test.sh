#!/usr/bin/env bash
set -euo pipefail
# ============================================================
# 数据源下载测试 — 各 benchmark 主机(x86/ARM)运行同一条命令。
#
# 对每个 spec 数据集 × 每个候选镜像端点，用 curl 对 /resolve/ 做前 N MB Range 下载，
# 量出本机真实可达性 + 吞吐 + sha256(前缀)。结果按 arch 打标，便于 ARM↔x86 diff。
#
# 用法（两机相同）：
#   cd <repo> && git pull origin master && conda activate xarch
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT/../de_bench
#   bash scripts/validation/run_dl_test.sh                 # 全部数据集，每文件 16MB
#   bash scripts/validation/run_dl_test.sh --mb 8          # 每文件只下 8MB（更快）
#   bash scripts/validation/run_dl_test.sh --only TXT-1,AUD-1
#   bash scripts/validation/run_dl_test.sh --only VID-1,IMG-1b,IMG-2,AUD-1S2,PDF-2,AD-1
#
# 输出：
#   $VOLC_DE_BENCH_ROOT/outputs/dl_test/<arch>/DL_TEST_<arch>.md   ← 人读
#   $VOLC_DE_BENCH_ROOT/outputs/dl_test/<arch>/dl_test_<arch>.json ← 机读/对比
#
# 两台机器各运行一次，对比 DL_TEST_*.md 得到各机实际可达性。
# ============================================================
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
export VOLC_DE_BENCH_ROOT="${VOLC_DE_BENCH_ROOT:-$REPO_ROOT/.de_bench}"
ARCH="$(uname -m)"
HOST="${VOLC_BENCH_HOST:-$ARCH}"
OUT_DIR="${OUT_DIR:-$VOLC_DE_BENCH_ROOT/outputs/dl_test/$HOST}"
export DLTEST_TMP="${DLTEST_TMP:-$VOLC_DE_BENCH_ROOT/tmp/dltest}"

# 离线开关会让任何 HF 操作直接抛错；下载测试必须联网。
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE || true

mkdir -p "$OUT_DIR" "$DLTEST_TMP"
echo "[run_dl_test] arch=$ARCH host=$HOST out=$OUT_DIR endpoints=${DLTEST_HF_ENDPOINTS:-default}"
"$PYTHON" "$REPO_ROOT/scripts/validation/dl_test_mirrors.py" --out-dir "$OUT_DIR" "$@"
echo "[run_dl_test] 报告: $OUT_DIR/DL_TEST_$HOST.md"
