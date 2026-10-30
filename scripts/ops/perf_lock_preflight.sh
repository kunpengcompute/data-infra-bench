#!/usr/bin/env bash
# 性能锁 preflight（相5）：跑 benchmark 前固定「除 CPU 架构外」的全部变量，并采集指纹。
#
# 必须 source 才能把线程锁写进当前 shell：
#   source scripts/ops/perf_lock_preflight.sh            # 默认 4 线程
#   source scripts/ops/perf_lock_preflight.sh --threads 4
# 然后再跑 run_perf_suite / small24。两机用同一 --threads。
#
# 它做三件事：
#   1. export 线程锁(OMP/OPENBLAS/MKL/NUMEXPR/RAYON=N, TOKENIZERS_PARALLELISM=false)
#      —— 否则 BGE/perplexity/numpy 在两机线程数不同 → 假性能差距。
#   2. 探测并告警 governor/turbo/NUMA/内存（只读，需 root 的改动给出命令不自动执行）。
#   3. 写环境指纹 JSON（含上面锁好的线程值），供 --check 两机对比。
#
# 两机指纹对比：
#   python3 scripts/ops/perf_env_fingerprint.py --check env_aarch64.json env_x86_64.json

# ---- 仅在被 source 时锁才有意义 ----
_PLP_SOURCED=1
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  _PLP_SOURCED=0
  echo "[perf-lock] 警告：未 source 运行，线程锁不会保留到你的 shell。请用：source $0" >&2
fi

PLP_THREADS=4
PLP_OUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --threads) PLP_THREADS="$2"; shift 2;;
    --out) PLP_OUT="$2"; shift 2;;
    *) echo "[perf-lock] 未知参数: $1" >&2; shift;;
  esac
done
[[ -z "$PLP_OUT" ]] && PLP_OUT="perf_env_$(uname -m).json"

# 1) 线程锁（benchmark 旋钮，两机一致；非机器机密，可入库）
export OMP_NUM_THREADS="$PLP_THREADS"
export OPENBLAS_NUM_THREADS="$PLP_THREADS"
export MKL_NUM_THREADS="$PLP_THREADS"
export NUMEXPR_NUM_THREADS="$PLP_THREADS"
export RAYON_NUM_THREADS="$PLP_THREADS"      # lance/daft rust 侧
export TOKENIZERS_PARALLELISM="false"
echo "[perf-lock] 线程锁 = $PLP_THREADS (OMP/OPENBLAS/MKL/NUMEXPR/RAYON), TOKENIZERS_PARALLELISM=false"

# 2) 只读探测 + 告警（需 root 的改动只给命令，不自动执行）
_gov="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
if [[ "$_gov" != "performance" ]]; then
  echo "[perf-lock] ⚠️ CPU governor=$_gov（非 performance，频率会浮动 → 墙钟不稳）。两机都设："
  echo "[perf-lock]    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
else
  echo "[perf-lock] governor=performance ✅"
fi
_noturbo="/sys/devices/system/cpu/intel_pstate/no_turbo"
[[ -f "$_noturbo" ]] && echo "[perf-lock] intel turbo no_turbo=$(cat $_noturbo 2>/dev/null) (1=关turbo,两机一致即可)"
_numa="$(ls -d /sys/devices/system/node/node[0-9]* 2>/dev/null | wc -l)"
echo "[perf-lock] NUMA 节点=$_numa（>1 建议 numactl --cpunodebind=0 --membind=0 跑，两机一致）"
echo "[perf-lock] 冷/热缓存：冷跑前 'sync; echo 3 | sudo tee /proc/sys/vm/drop_caches'，或统一预热一轮丢弃"

# 3) 采集指纹（锁好线程后采，指纹里 *_NUM_THREADS 即锁值）
python3 "$(dirname "${BASH_SOURCE[0]}")/perf_env_fingerprint.py" --out "$PLP_OUT" >/dev/null
echo "[perf-lock] 指纹 -> $PLP_OUT（两机各跑后用 --check 对比）"

if [[ "$_PLP_SOURCED" == "0" ]]; then
  exit 0
fi
