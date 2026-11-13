#!/usr/bin/env bash
set -uo pipefail
# ============================================================
# bench_capture:单次 run_perf_suite 的"带仪表"采集,把所有证据收进一个 artifact 目录。
# 角色(两模式分离里的"干净计时+轻仪表"一侧):perf stat(近零开销硬件计数器)+ 进程树采样器
#   (全树峰值RSS/CPU+USE)+ stdout/err + metadata,统一落 bench-results/<ts>/<arch>/<engine>/<case>/。
#   ≥5 轮的纯墙钟统计仍由 run_perf_rounds 负责;重型 profiling(perf record/py-spy 火焰图)是 profile 模式,后加。
#
# 嵌套:proc_sampler 拉起 → perf stat → run_perf_suite。采样器采"perf 子树"=含 run_perf_suite+Ray worker。
# perf stat -- 默认随 fork 计全后代,故拿到全树硬件计数器。
#
# 用法:
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
#   TASK=video_resize_resolution_bench ENGINE=daft_ray PY=$(conda info --base)/envs/xarch/bin/python \
#     PROFILE='{"ray_num_cpus":4,"materialize_policy":"per_op"}' bash scripts/capture/bench_capture.sh
#   # 冒烟(不跑真任务,包一个原始命令):
#   CASE=smoke bash scripts/capture/bench_capture.sh -- python3 -c 'import time;time.sleep(1)'
# 可覆盖:TASK ENGINE PY PROFILE CASE OUT_ROOT INTERVAL SAMPLER_PY
# ============================================================
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ARCH="$(uname -m)"
TS="$(date +%Y%m%d_%H%M%S)"
ENGINE="${ENGINE:-daft_ray}"
PY="${PY:-python3}"
if [[ -z "${PROFILE+x}" ]]; then
  PROFILE='{"ray_num_cpus":4,"materialize_policy":"per_op"}'
fi
INTERVAL="${INTERVAL:-0.2}"
SAMPLER_PY="${SAMPLER_PY:-$PY}"          # 跑采样器的 python(需 psutil)
OUT_ROOT="${OUT_ROOT:-${VOLC_DE_BENCH_ROOT:-$REPO/outputs}/bench-results}"
PERF_LOCK_PROFILE="${PERF_LOCK_PROFILE:-attribution}"

# -- 后接原始命令时,直接包它(冒烟/灵活);否则按 TASK/ENGINE 构建 run_perf_suite 命令。
RAW_CMD=()
if [[ "${1:-}" == "--" ]]; then shift; RAW_CMD=("$@"); fi

CASE="${CASE:-${TASK:-rawcmd}}"
ART="$OUT_ROOT/$TS/$ARCH/$ENGINE/$CASE"
mkdir -p "$ART"

if [[ ${#RAW_CMD[@]} -eq 0 && -n "${TASK:-}" ]]; then
  if ! "$PY" -c 'import json,sys; json.loads(sys.argv[1])' "$PROFILE" 2> "$ART/profile-json-error.txt"; then
    echo "[bench][ERROR] PROFILE 不是合法 JSON: $PROFILE" >&2
    cat "$ART/profile-json-error.txt" >&2
    exit 2
  fi
fi

# env/bin + env/lib 前置(同 run_perf_rounds:x86 媒体解码 LD 顺序坑)
if [[ "$PY" != "python3" ]]; then
  PYENV_ROOT="$(dirname "$(dirname "$PY")")"
  PYENV_BIN="$PYENV_ROOT/bin"
  PYENV_LIB="$PYENV_ROOT/lib"
  [[ -d "$PYENV_BIN" ]] && export PATH="$PYENV_BIN:${PATH:-}"
  [[ -d "$PYENV_LIB" ]] && export LD_LIBRARY_PATH="$PYENV_LIB:${LD_LIBRARY_PATH:-}"
fi

# 线程钉死(默认 1):并行已由 Ray ray_num_cpus 个 worker 在**行级**提供;算子内 numpy/cv2 的
# OpenBLAS/OMP/MKL 线程池会与之嵌套 → 几十线程超额订阅自旋(blas_thread_server
# 占去可观 cycles,污染跨架构 cycles/IPC)。钉死单线程 → 每 worker 单线程,per-core compute 口径才公平。
# 媒体 ffmpeg 子进程不受影响。需要算子内多线程时 THREADS_PER_PROC= 覆盖。
export OMP_NUM_THREADS="${THREADS_PER_PROC:-1}"
export OPENBLAS_NUM_THREADS="${THREADS_PER_PROC:-1}"
export MKL_NUM_THREADS="${THREADS_PER_PROC:-1}"
export NUMEXPR_NUM_THREADS="${THREADS_PER_PROC:-1}"
export VECLIB_MAXIMUM_THREADS="${THREADS_PER_PROC:-1}"

# 性能锁运行时声明:fair_e2e profile 硬要求 ray_lifecycle/cache_mode(见 configs/perf_lock/fair_e2e.json),
# 但 perf_lock 只从 PERF_LOCK_* env 读取。这里允许用简写 RAY_LIFECYCLE/CACHE_MODE/NUMA_POLICY/
# VIRTUALIZATION 传入并导出给子进程,否则 fair_e2e 通过标准 bench_capture 路径无法 pass(会判
# ray_lifecycle_missing/cache_mode_missing)。设计要求显式声明,故不静默默认,只在缺失时 WARN。
[[ -n "${RAY_LIFECYCLE:-}" ]] && export PERF_LOCK_RAY_LIFECYCLE="$RAY_LIFECYCLE"
[[ -n "${CACHE_MODE:-}" ]] && export PERF_LOCK_CACHE_MODE="$CACHE_MODE"
[[ -n "${NUMA_POLICY:-}" ]] && export PERF_LOCK_NUMA_POLICY="$NUMA_POLICY"
[[ -n "${VIRTUALIZATION:-}" ]] && export PERF_LOCK_VIRTUALIZATION="$VIRTUALIZATION"
if [[ "$PERF_LOCK_PROFILE" == "fair_e2e" && ( -z "${PERF_LOCK_RAY_LIFECYCLE:-}" || -z "${PERF_LOCK_CACHE_MODE:-}" ) ]]; then
  echo "[bench][WARN] fair_e2e 需声明运行时锁:export RAY_LIFECYCLE=warm CACHE_MODE=warm (可选 NUMA_POLICY/VIRTUALIZATION),否则 perf_lock 判 fail" >&2
fi

if [[ ${#RAW_CMD[@]} -gt 0 ]]; then
  RUN_CMD=("${RAW_CMD[@]}")
else
  RUN_CMD=("$PY" "$REPO/runner/run_perf_suite.py" --task "$REPO/tasks/${TASK:?需 TASK= 或 -- 原始命令}.json"
           --engine "$ENGINE" --out_dir "$ART" --cluster_profile "$PROFILE"
           --perf_lock_profile "$PERF_LOCK_PROFILE")
fi
printf '%q ' "${RUN_CMD[@]}" > "$ART/command.txt"; echo >> "$ART/command.txt"

# CPU benchmark 中心开关:默认关 CUDA。所有正式跑法(run_pipeline.sh/collect/裸 TASK)最终都进
# bench_capture,故此处是唯一主控制点——torch 在 Ray worker 带 CUDA context 会 GIL 段错误(ARM+GPU
# 机 torch 2.12+cu130),清空 CUDA_VISIBLE_DEVICES 让其纯 CPU。要测 GPU 显式 VOLC_ALLOW_CUDA=1。
if [[ "${VOLC_ALLOW_CUDA:-0}" != "1" ]]; then
  export CUDA_VISIBLE_DEVICES=""
fi

# perf stat 前缀:用**显式事件集**而非 -d -d -d。
#   -d -d -d 会塞入 20+ 事件 → 超过 PMU 通用计数器数 → 多路复用按覆盖率缩放,曾致 x86 IPC=9.47 假象。
#   显式集只列需要的:cycles/instructions 走 fixed counter 不被复用→IPC 稳;cache/branch 为 GP 计数器,
#   超额仍会复用缩放(行尾 [xx%] 覆盖率),但与 parse_perf_stat_text 的事件名对齐可算 L1D/LLC/cache miss%。
#   PMU 不支持的 generic 事件显示 <not supported> 不报错。可 PERF_EVENTS= 覆盖;PERF_REPEAT=3 让 perf -r 多轮(出 mean±stddev)。
PERF_EVENTS="${PERF_EVENTS:-cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses,branches,branch-misses,context-switches,cpu-migrations,page-faults}"
# MODE=timing(默认):轻仪表(进程树采样器 + perf stat,不污染墙钟)。
# MODE=profile:py-spy --native 火焰图(穿透 Daft Rust + Ray worker),单独跑、不挂 sampler/perf-stat,
#   目标=解释 CPU_s 花在哪(Ray/ffmpeg/numpy/序列化);RSS 1.6× 由页大小解释,不靠火焰图。两模式分离避免互相加噪。
MODE="${MODE:-timing}"
export PERF_LOCK_MODE="$MODE"
PERF_PREFIX=()
if [[ "$MODE" == "timing" ]] && command -v perf >/dev/null 2>&1; then
  PERF_REPEAT_ARG=()
  [[ -n "${PERF_REPEAT:-}" ]] && PERF_REPEAT_ARG=(-r "$PERF_REPEAT")
  PERF_PREFIX=(perf stat -e "$PERF_EVENTS" "${PERF_REPEAT_ARG[@]}" -o "$ART/perf-stat.txt" --)
  echo "[bench] perf stat 已挂 events=$PERF_EVENTS ${PERF_REPEAT:+repeat=$PERF_REPEAT} (-> perf-stat.txt)"
elif [[ "$MODE" == "timing" ]]; then
  echo "[bench][WARN] 无 perf,跳过硬件计数器(yum/apt install perf 可补;火焰图层另走 py-spy)"
fi

echo "[bench] mode=$MODE $ARCH/$ENGINE/$CASE -> $ART"
if [[ "$MODE" == "perfrecord" ]]; then
  # 跨架构原生火焰图(首选):perf record -g 抓全树(含 Ray worker + cv2/libopencv/libjpeg 原生符号),
  # 两机 perf 均可用,不受 py-spy --native 平台限制(aarch64 不支持 --native)。
  # 产物:perf.data + perf-report.txt(符号占比,可直接粘贴证明 cv2 主导)+ perf-script.txt(供折叠成火焰图)。
  if command -v perf >/dev/null 2>&1; then
    perf record -g -F "${PERF_FREQ:-99}" -o "$ART/perf.data" -- "${RUN_CMD[@]}" \
      > "$ART/stdout.log" 2> "$ART/stderr.log"
    RC=$?
    perf report --stdio -i "$ART/perf.data" 2>/dev/null | head -150 > "$ART/perf-report.txt" || true
    perf script -i "$ART/perf.data" 2>/dev/null > "$ART/perf-script.txt" || true
    echo "[bench] perf record -> perf.data / perf-report.txt (rc=$RC)"
  else
    echo "[bench][WARN] 无 perf;perfrecord 降级直接跑" >&2
    "${RUN_CMD[@]}" > "$ART/stdout.log" 2> "$ART/stderr.log"; RC=$?
  fi
elif [[ "$MODE" == "profile" ]]; then
  if command -v py-spy >/dev/null 2>&1; then
    # --native 在 aarch64 不支持 → 失败自动回退非 native(仍证明时间在 UDF 非 gc/import;
    # 但无 cv2 C 帧)。要 cv2/libopencv 原生帧用 MODE=perfrecord。PYSPY_NATIVE=0 可直接关。
    PYSPY_BASE=(py-spy record --subprocesses --rate "${PYSPY_RATE:-99}" --format flamegraph -o "$ART/cpu.svg")
    NATIVE_ARG=(); [[ "${PYSPY_NATIVE:-1}" == "1" ]] && NATIVE_ARG=(--native)
    "${PYSPY_BASE[@]}" "${NATIVE_ARG[@]}" -- "${RUN_CMD[@]}" > "$ART/stdout.log" 2> "$ART/stderr.log"
    RC=$?
    if [[ $RC -ne 0 && ${#NATIVE_ARG[@]} -gt 0 ]] && grep -qi "not supported" "$ART/stderr.log"; then
      echo "[bench][WARN] py-spy --native 本平台不支持,回退非 native(要原生帧用 MODE=perfrecord)" >&2
      "${PYSPY_BASE[@]}" -- "${RUN_CMD[@]}" >> "$ART/stdout.log" 2>> "$ART/stderr.log"; RC=$?
    fi
    echo "[bench] py-spy 火焰图 -> cpu.svg (rc=$RC)"
  else
    echo "[bench][WARN] 无 py-spy(pip install py-spy);profile 降级为直接跑,无火焰图" >&2
    "${RUN_CMD[@]}" > "$ART/stdout.log" 2> "$ART/stderr.log"; RC=$?
  fi
else
  "$SAMPLER_PY" "$REPO/scripts/capture/proc_sampler.py" --out-dir "$ART" --interval "$INTERVAL" -- \
    "${PERF_PREFIX[@]}" "${RUN_CMD[@]}" > "$ART/stdout.log" 2> "$ART/stderr.log"
  RC=$?
  [[ -f "$ART/summary.json" ]] && mv "$ART/summary.json" "$ART/sampler-summary.json"
fi

# roll-up:从 result JSON(metrics/env)+ sampler-summary 汇成一份 summary.json
"$SAMPLER_PY" - "$ART" "$ENGINE" "$ARCH" "$CASE" "$TS" "$RC" <<'PY'
import json, sys, glob, os
art, engine, arch, case, ts, rc = sys.argv[1:7]
def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None
def tail_text(name, limit=4000):
    path = os.path.join(art, name)
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            data = f.read()
    except Exception:
        return None
    return data[-limit:] if data else ""
res = None
cand = sorted(glob.glob(os.path.join(art, f"*__{engine}__*.json")))
if cand:
    res = load(cand[-1])
samp = load(os.path.join(art, "sampler-summary.json"))
m = (res or {}).get("metrics", {})
env = ((res or {}).get("resources", {}) or {}).get("env", {})
perf_lock = (res or {}).get("perf_lock")
summary = {
    "case": case, "engine": engine, "arch": arch, "timestamp": ts,
    "returncode": int(rc), "status": (res or {}).get("status"),
    "elapsed_s": m.get("elapsed_s"),
    "input_rows": m.get("input_rows"), "output_rows": m.get("output_rows"),
    "op_boundaries": m.get("op_boundaries"),
    "timeline_t0_epoch": m.get("timeline_t0_epoch"),
    "peak_tree_rss_mb": (samp or {}).get("peak_tree_rss_mb"),
    "peak_tree_nproc": (samp or {}).get("peak_tree_nproc"),
    "tree_cpu_time_s": (samp or {}).get("tree_cpu_time_s"),
    "sampler_returncode": (samp or {}).get("returncode"),
    "rusage_lower_bound": ((res or {}).get("resources", {}) or {}).get("rusage"),
    "perf_lock": perf_lock,
    "env": {k: env.get(k) for k in ("arch", "git_sha", "kernel", "os", "cpu_logical", "mem_total_gb")},
    "lib_versions": env.get("lib_versions"),
    "diagnostics": {
        "result_json_found": bool(cand),
        "command": tail_text("command.txt", 12000),
        "stdout_tail": tail_text("stdout.log"),
        "stderr_tail": tail_text("stderr.log"),
        "perf_stat_tail": tail_text("perf-stat.txt"),
    },
    "artifacts": {
        "result_json": os.path.basename(cand[-1]) if cand else None,
        "stdout": "stdout.log", "stderr": "stderr.log",
        "samples": "samples.jsonl" if os.path.exists(os.path.join(art, "samples.jsonl")) else None,
        "sampler_summary": "sampler-summary.json" if samp else None,
        "perf_stat": "perf-stat.txt" if os.path.exists(os.path.join(art, "perf-stat.txt")) else None,
        "flamegraph": "cpu.svg" if os.path.exists(os.path.join(art, "cpu.svg")) else None,
        "perf_report": "perf-report.txt" if os.path.exists(os.path.join(art, "perf-report.txt")) else None,
        "command": "command.txt",
    },
}
json.dump(summary, open(os.path.join(art, "summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("[bench] summary.json:")
print(json.dumps({k: summary[k] for k in
                  ("case", "arch", "engine", "status", "elapsed_s", "peak_tree_rss_mb",
                   "peak_tree_nproc", "tree_cpu_time_s")}, ensure_ascii=False, indent=2))
# 性能锁状态即时可见:跑完直接看 profile/status/违规,不用再翻 result JSON
if perf_lock:
    _v = "; ".join(x.get("code", "") for x in (perf_lock.get("violations") or [])) or "—"
    print(f"[bench] perf_lock: profile={perf_lock.get('profile')} status={perf_lock.get('status')} "
          f"violations={_v}")
    if perf_lock.get("status") == "fail":
        print("[bench][WARN] perf_lock=fail → 该结果不进公平主表(compare_engines 默认排除)")
if int(rc) != 0 or not cand:
    print("[bench][WARN] runner 没有产出完整成功结果; 查看 summary.json diagnostics.stderr_tail/stdout_tail")
PY
echo "[bench] artifact -> $ART  (rc=$RC)"
exit "$RC"
