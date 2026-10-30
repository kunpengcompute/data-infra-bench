#!/usr/bin/env bash
# ============================================================
# 并行度 sweep：扫 CPU 预算 N(=ray_num_cpus=dj_np)，找每引擎/架构的最优 worker 数。
#
# 分两阶段用（用户口径：先小数据快速定方向 → 再扩 11 条出结论）：
#   ① 快速粗扫(默认)：2 条代表 × 粗 N × 2 轮 —— 十几分钟看出曲线形状和拐点方向
#        bash scripts/bench/sweep_cpu_budget.sh
#   ② 全量精扫：11 条(单层 7 条走本脚本) × 细 N × 3 轮 —— 出正式并行度结论
#        SWEEP_TASKS=all BUDGETS="1 2 4 8 16 32 64" ROUNDS=3 bash scripts/bench/sweep_cpu_budget.sh
#
# 每个 N 对每条 (task,engine) 调 run_perf_rounds.py --cluster_profile '{"ray_num_cpus":N,"dj_np":N}'，
# 产物落 <OUT>/<arch>/N<N>/<task>__<engine>__rounds.json；跑完用 sweep_report.py 归并出报告。
#
# 可调环境变量：
#   BUDGETS   要扫的 N 列表（默认粗档 "1 4 16 64"；精扫用 "1 2 4 8 16 32 64"）
#   ROUNDS    每点测量轮（默认 2；正式 3）   WARMUP 预热轮（默认 1）
#   SWEEP_TASKS  "rep"(默认,2 条代表) | "all"(单层 7 条) | 自定义 "task:eng1,eng2;..." 串
#   OUT       输出根（默认 $VOLC_DE_BENCH_ROOT/bench-results/sweep_<arch>_<ts>）
#   DAFT_PY / DJ_PY  两引擎 python（默认 resolve_py + xdj）
#   NUMA      非空则每次跑套 numactl --cpunodebind=$NUMA --membind=$NUMA（绑单节点更干净）
# ============================================================
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ARCH="$(uname -m)"
TS="$(date +%Y%m%d_%H%M%S)"

# ⚠️ 2026-07-21 血泪：sweep 自己控制并发（phase-1=无并发基线；phase-2 每点显式设
# VOLC_UDF_CONCURRENCY=$C）。若 shell 里泄漏了 export VOLC_UDF_CONCURRENCY=64，phase-1
# 会继承它 → 行式 mapper 被强编成 ActorUDF(64 actor)，挤爆 ray_cpus 集群 →
# "UDF actors failed to start within 120s"，全 sweep 假失败（排查耗了整整一天）。
# 顶部无条件清掉，杜绝泄漏污染；phase-2 在子进程内自己显式 set，不受影响。
unset VOLC_UDF_CONCURRENCY VOLC_UDF_USE_PROCESS VOLC_UDF_BATCH_SIZE

BUDGETS="${BUDGETS:-1 4 16 64}"
ROUNDS="${ROUNDS:-2}"
WARMUP="${WARMUP:-1}"
SWEEP_TASKS="${SWEEP_TASKS:-rep}"

# ---- python 解析（daft→对齐主线；dj→xdj）----
DAFT_PY="${DAFT_PY:-$(PY="" bash "$REPO/scripts/env/resolve_py.sh" 2>/dev/null || true)}"
if [[ -z "$DAFT_PY" ]]; then echo "[sweep][FATAL] 解析不到 daft 主线 python(见 rebuild_xarch.sh)"; exit 2; fi
# DJ python = 同 conda 下的 xdj 环境：直接把路径里的 /xarch/ 换成 /xdj/，稳（避免拼 conda base 时
# 多拼一层 envs/ 的坑）。若 DAFT_PY 不含 /xarch/ 则原样，下方 [[ -x ]] 检查会兜底 SKIP。
DJ_PY="${DJ_PY:-${DAFT_PY/\/xarch\//\/xdj\/}}"

DE="${VOLC_DE_BENCH_ROOT:?set VOLC_DE_BENCH_ROOT to the de_bench data root}"
OUT="${OUT:-$DE/bench-results/sweep_${ARCH}_${TS}}"
mkdir -p "$OUT"

# DJ 文本算子的离线模型缓存(lid.176.bin)。models 和 data-juicer-main 一样,可能在
# 同级的 $(dirname $DE)/de_bench/ 下,不在 $DE 里(见 docs/ops/INSTALL_DEPLOY.md 的目录布局说明)。
# 缺了它 DJ 不报错:language_id_score_filter 给所有行打 0 分 → min_score 全过滤 → output_rows=0,
# 而 status 仍是 ok。解析逻辑与 scripts/pipelines/run_pipeline.sh 保持一致。
if [[ -z "${DATA_JUICER_MODELS_CACHE:-}" ]]; then
  if [[ -f "$DE/models/lid.176.bin" ]]; then
    export DATA_JUICER_MODELS_CACHE="$DE/models"
  elif [[ -f "$(dirname "$DE")/de_bench/models/lid.176.bin" ]]; then
    export DATA_JUICER_MODELS_CACHE="$(dirname "$DE")/de_bench/models"
  fi
fi
if [[ -n "${DATA_JUICER_MODELS_CACHE:-}" ]]; then
  echo "[sweep] DATA_JUICER_MODELS_CACHE=$DATA_JUICER_MODELS_CACHE"
else
  echo "[sweep][WARN] 没找到 lid.176.bin（查过 $DE/models 和 $(dirname "$DE")/de_bench/models）"
  echo "[sweep][WARN] 含 language_id_score_filter 的 DJ pipeline 会被 dj_native loud fail"
fi

# ---- task→引擎适用表（按 scope：daft_only 只扫 daft；两引擎可跑的扫两条）----
# 单层 pipeline 才能走 run_perf_rounds；两层 audio/video(4 条)需各自 fanout 旋钮，本脚本不含(另做)。
declare -a SPECS=()
case "$SWEEP_TASKS" in
  rep)
    SPECS=(
      "pipeline_text_vectorize_full_min:daft_ray"                       # CPU-bound，Daft 纯扩展曲线
      "text_corpus_minhash_dedup:daft_ray"                             # MinHash=Daft-only(设计裁定 2026-07-22 裁定);DJ 仅显式诊断
    ) ;;
  all)
    SPECS=(
      "pipeline_text_fineweb_full_min:daft_ray,datajuicer_native"
      "pipeline_text_vectorize_full_min:daft_ray"
      "text_corpus_minhash_dedup:daft_ray"                             # MinHash=Daft-only(设计裁定 2026-07-22 裁定);DJ 仅显式诊断
      "image_laion_clean_canonical:daft_ray,datajuicer_native"
      "image_coco_audit:daft_ray"
      "pipeline_pdf_full_min:daft_ray"
      "pipeline_ad_nuscenes_min:daft_ray"
    ) ;;
  *) IFS=';' read -r -a SPECS <<< "$SWEEP_TASKS" ;;   # 自定义："task:eng1,eng2;task2:eng"
esac

# 可测接缝：SWEEP_LIST_ONLY=1 时只打印解析后的 SPECS(每行一条)后退出，不跑任何点。
# scope 回归测试(tests/test_sweep_scope.py)据此断言默认集合的引擎归属(如 MinHash=Daft-only)。
if [[ -n "${SWEEP_LIST_ONLY:-}" ]]; then
  for _spec in "${SPECS[@]}"; do echo "$_spec"; done
  exit 0
fi

echo "[sweep] arch=$ARCH budgets='$BUDGETS' rounds=$ROUNDS tasks=$SWEEP_TASKS out=$OUT"
echo "[sweep] daft_py=$DAFT_PY"
echo "[sweep] dj_py=$DJ_PY"

py_for_engine() { [[ "$1" == daft_ray ]] && echo "$DAFT_PY" || echo "$DJ_PY"; }

# shellcheck source=scripts/bench/_kill_tree.sh
source "$REPO/scripts/bench/_kill_tree.sh"

# ---- phase-2 参数（提前定义：RAY_CPUS 天花板计算要用 CONC_BUDGETS/CONC_PARTS）----
# CONC_BUDGETS 默认空 → 不跑 phase-2，行为不变。CONC_RUN_TIMEOUT 在 phase-2 块附近定义。
CONC_BUDGETS="${CONC_BUDGETS:-}"                 # 例 "1 2 4 8"；空=关闭 phase-2
CONC_PARTS="${CONC_PARTS:-16}"                   # phase-2 固定的 into_partitions（后续可换成 phase-1 最佳 N）

# RAY_CPUS = 覆盖扫描区间的固定资源上限（**不是整机核**）。
# ⚠ 2026-07-21 修正：曾默认 $(nproc)=整机逻辑核(384/320)，行式 phase-1 在该 ceiling 下失败。
# 改为 max(BUDGETS, CONC_PARTS, phase-2 actor 天花板)——既"固定不随轴动"，又够大能容 actor 池。
# 可用 RAY_CPUS=<n> 显式覆盖。
_sweep_max_axis() {
  local mx=1 v
  for v in $BUDGETS "$CONC_PARTS"; do
    [[ "$v" =~ ^[0-9]+$ ]] && (( v > mx )) && mx=$v
  done
  echo "$mx"
}

# phase-2 天花板：每个可并发 mapper 起一个独立 actor 池，总 actor = 池数 × concurrency，
# 必须 ≤ ray_cpus，否则 actor 挤不进集群 → "UDF actors failed to start within 120s"
# （2026-07-21：7 mapper × conc=4 = 28 > ray_cpus=16 全挂；ray_cpus=48 则通）。
# 取 SPECS 里各 daft_ray task 的 max(池数 × max(CONC_BUDGETS))；CONC_BUDGETS 空则 0。
_phase2_actor_ceiling() {
  [[ -n "$CONC_BUDGETS" ]] || { echo 0; return; }
  local maxc=0 c
  for c in $CONC_BUDGETS; do [[ "$c" =~ ^[0-9]+$ ]] && (( c > maxc )) && maxc=$c; done
  (( maxc > 0 )) || { echo 0; return; }
  local ceil=0 spec task pools need
  for spec in "${SPECS[@]}"; do
    [[ "$spec" == *daft_ray* ]] || continue
    task="${spec%%:*}"
    pools="$("$DAFT_PY" "$REPO/scripts/bench/phase2_axis.py" --pool-count "$REPO/tasks/${task}.json" 2>/dev/null || echo 0)"
    [[ "$pools" =~ ^[0-9]+$ ]] || pools=0
    need=$(( pools * maxc ))
    (( need > ceil )) && ceil=$need
  done
  echo "$ceil"
}

# ---- 四旋钮解耦（设计 review 2026-07-21）----
# 旧实现把 ray_num_cpus/dj_np/into_partitions 同设为 N，无法把变化归因到单根轴。改为：
# **ray_num_cpus 固定为资源上限**（RAY_CPUS，默认整机核），phase-1 只动引擎的原生轴：
#   daft_ray → into_partitions（dj_np 无关，设 1）；datajuicer_native → dj_np（into_partitions 无关，设 1）。
# phase-2 固定 ray_num_cpus + into_partitions，只动 udf_concurrency。fanout 轴在两层 runner，不在此。
if [[ -z "${RAY_CPUS:-}" ]]; then
  RAY_CPUS="$(_sweep_max_axis)"
  _p2ceil="$(_phase2_actor_ceiling)"
  if [[ "$_p2ceil" =~ ^[0-9]+$ ]] && (( _p2ceil > RAY_CPUS )); then
    echo "[sweep] RAY_CPUS 由 $RAY_CPUS 抬到 $_p2ceil（phase-2 actor 天花板=mapper池数×max_conc；否则 actor 挤不进 → 起不来）"
    RAY_CPUS="$_p2ceil"
  fi
fi

run_one() {   # <task> <engine> <N>  —— phase-1：扫引擎原生轴，ray_num_cpus 固定
  local task="$1" engine="$2" N="$3"
  local tjson="$REPO/tasks/${task}.json"
  [[ -f "$tjson" ]] || { echo "[sweep][SKIP] 无 task 文件 $tjson"; return 0; }
  local py; py="$(py_for_engine "$engine")"
  [[ -x "$py" ]] || { echo "[sweep][SKIP] $engine python 不可用 $py"; return 0; }
  local od="$OUT/$ARCH/N${N}"; mkdir -p "$od"
  if ls "$od/${task}"*"__${engine}__rounds.json" >/dev/null 2>&1; then
    echo "[sweep] skip(已存在) $task/$engine N=$N"; return 0
  fi
  local profile
  if [[ "$engine" == daft_ray ]]; then
    profile="{\"ray_num_cpus\":$RAY_CPUS,\"dj_np\":1,\"into_partitions\":$N}"   # 轴=into_partitions
  else
    profile="{\"ray_num_cpus\":1,\"dj_np\":$N,\"into_partitions\":1}"           # 轴=dj_np（DJ 单独扫）
  fi
  echo "[sweep] === $task / $engine / N=$N ray_cpus=$RAY_CPUS (rounds=$ROUNDS) ==="
  local -a pre=()
  [[ -n "${NUMA:-}" ]] && pre=(numactl --cpunodebind="$NUMA" --membind="$NUMA")
  "${pre[@]}" "$py" "$REPO/runner/run_perf_rounds.py" \
    --task "$tjson" --engine "$engine" --out_dir "$od" \
    --cluster_profile "$profile" \
    --rounds "$ROUNDS" --warmup "$WARMUP" --python "$py" \
    || echo "[sweep][WARN] $task/$engine N=$N 非零退出(见上)；继续下一点"
}

# ---- phase-2：固定 ray_cpus+分区，只扫 udf_concurrency（纯 Python 逐行 UDF 的主轴）----
# GIL 下 into_partitions 无效，逃 GIL 靠 udf_concurrency（actor pool 多进程）。filter 恒行式不进
# actor pool（1215346），故 concurrency 只作用于 mapper。仅对**适用**的 pipeline 扫（phase2_axis.py：
# 纯 filter/含 vector-emit 跳过）。actor 启动挂起**不触发 Daft 内部 timeout** → 外层墙钟兜底 + 进程树清理。
# CONC_BUDGETS / CONC_PARTS 已在 RAY_CPUS 天花板计算前提前定义（见上）。
CONC_RUN_TIMEOUT="${CONC_RUN_TIMEOUT:-900}"      # 每点外层墙钟(秒)

run_one_conc() {   # <task> <engine> <C>  —— phase-2：仅 daft_ray、仅适用 pipeline
  local task="$1" engine="$2" C="$3"
  [[ "$engine" == daft_ray ]] || { echo "[sweep][SKIP-phase2] $task/$engine：非 daft_ray 无 udf_concurrency"; return 0; }
  local tjson="$REPO/tasks/${task}.json"
  [[ -f "$tjson" ]] || { echo "[sweep][SKIP] 无 task 文件 $tjson"; return 0; }
  # 适用性门禁：纯 filter/含 vector-emit 的跳过
  local elig; elig="$("$DAFT_PY" "$REPO/scripts/bench/phase2_axis.py" "$tjson" 2>/dev/null)"
  local elig_rc=$?
  if (( elig_rc != 0 )); then echo "[sweep][SKIP-phase2] $task：$elig"; return 0; fi
  local py; py="$(py_for_engine "$engine")"
  [[ -x "$py" ]] || { echo "[sweep][SKIP] $engine python 不可用 $py"; return 0; }
  local od="$OUT/$ARCH/conc_P${CONC_PARTS}_C${C}"; mkdir -p "$od"
  if ls "$od/${task}"*"__${engine}__rounds.json" >/dev/null 2>&1; then
    echo "[sweep] skip(已存在) $task/$engine conc=$C"; return 0
  fi
  echo "[sweep] === $task / $engine / ray_cpus=$RAY_CPUS parts=$CONC_PARTS conc=$C (墙钟 ${CONC_RUN_TIMEOUT}s) ==="
  local -a pre=()
  [[ -n "${NUMA:-}" ]] && pre=(numactl --cpunodebind="$NUMA" --membind="$NUMA")
  local log="$od/${task}__${engine}__conc.log"
  VOLC_UDF_CONCURRENCY="$C" VOLC_UDF_USE_PROCESS=1 \
    "${pre[@]}" "$py" "$REPO/runner/run_perf_rounds.py" \
      --task "$tjson" --engine "$engine" --out_dir "$od" \
      --cluster_profile "{\"ray_num_cpus\":$RAY_CPUS,\"dj_np\":1,\"into_partitions\":$CONC_PARTS}" \
      --rounds "$ROUNDS" --warmup "$WARMUP" --python "$py" > "$log" 2>&1 &
  local child=$! waited=0 timed_out=0
  while kill -0 "$child" 2>/dev/null; do
    sleep 5; waited=$((waited+5))
    if (( waited >= CONC_RUN_TIMEOUT )); then timed_out=1; break; fi
  done
  if (( timed_out )); then
    # 普通墙钟超时(有 measure 产物=在算但太慢) vs actor 启动超时(挂在计划阶段、无产物)，分开记
    local kind="actor_start_timeout"
    if find "$od/.rounds" -type f -path '*measure*' -name '*.json' 2>/dev/null | grep -q .; then
      kind="wall_clock_timeout"
    fi
    echo "[sweep][TIMEOUT:$kind] $task conc=$C 超 ${CONC_RUN_TIMEOUT}s；清本轮进程树(root=$child)" \
      | tee "$od/${task}__${engine}__${kind}.txt"
    kill_tree "$child" TERM; sleep 15; kill_tree "$child" KILL
  fi
  wait "$child" 2>/dev/null; local rc=$?
  (( timed_out == 0 && rc != 0 )) && echo "[sweep][WARN] $task conc=$C 非零退出 rc=$rc；继续下一点"
}

echo "[sweep] ===== phase-1：扫 into_partitions=$BUDGETS ====="
for N in $BUDGETS; do
  for spec in "${SPECS[@]}"; do
    task="${spec%%:*}"; engines="${spec#*:}"
    IFS=',' read -r -a elist <<< "$engines"
    for eng in "${elist[@]}"; do run_one "$task" "$eng" "$N"; done
  done
done

if [[ -n "$CONC_BUDGETS" ]]; then
  echo "[sweep] ===== phase-2：固定 into_partitions=$CONC_PARTS，扫 udf_concurrency=$CONC_BUDGETS ====="
  for C in $CONC_BUDGETS; do
    for spec in "${SPECS[@]}"; do
      task="${spec%%:*}"; engines="${spec#*:}"
      IFS=',' read -r -a elist <<< "$engines"
      for eng in "${elist[@]}"; do run_one_conc "$task" "$eng" "$C"; done
    done
  done
fi

echo "[sweep] ===== 全部点跑完，归并报告 ====="
"$DAFT_PY" "$REPO/scripts/bench/sweep_report.py" --root "$OUT" \
  --md "$OUT/sweep_report_${ARCH}.md" --json "$OUT/sweep_report_${ARCH}.json" || true
echo "[sweep] 报告: $OUT/sweep_report_${ARCH}.md"
echo "[sweep] 两架构都跑完后，把两个 <arch> 目录并到同一 root 再跑一次 sweep_report.py，② 跨架构公共最优 N 表才会出。"

# ---- 结果健康检查（不把全失败包装成干净空报告）----
# 全部跑点无有效结果时 **loud fail 退非零**，而不是安静出一份空表让人误以为跑成了。
echo "[sweep] ===== 结果健康检查 ====="
"$DAFT_PY" - "$OUT/sweep_report_${ARCH}.json" "$OUT/$ARCH" <<'PY'
import glob, json, os, sys
rep, root = sys.argv[1], sys.argv[2]
try:
    series = (json.load(open(rep)).get("per_series") or [])
except Exception as e:
    print(f"[sweep][FATAL] 报告 JSON 读不出: {e}"); sys.exit(3)
# 统计实际产出的 rounds.json 及其 status
rj = glob.glob(os.path.join(root, "**", "*__*__rounds.json"), recursive=True)
ok = failed = 0
for f in rj:
    try:
        st = json.load(open(f)).get("status")
    except Exception:
        st = None
    ok += (st == "ok"); failed += (st != "ok")
print(f"[sweep] rounds.json: 共 {len(rj)}，status=ok {ok}，非 ok {failed}；有效系列 {len(series)}")
if not series or ok == 0:
    print("[sweep][FATAL] **所有跑点均无有效结果** —— 这是 sweep 全失败，不是可用报告。")
    print("[sweep][FATAL] 逐点排障：cat 各 N*/conc_* 下 *__rounds.json 的 status/error，"
          "或 <out>/logs 与 .rounds/*/measure_*/*.json 的 stderr_tail。")
    sys.exit(3)
PY
health_rc=$?
[[ $health_rc -ne 0 ]] && echo "[sweep][FATAL] 健康检查未通过（exit $health_rc）——本轮 sweep 无效，勿采信报告。"
exit $health_rc
