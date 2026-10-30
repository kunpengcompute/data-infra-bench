#!/usr/bin/env bash
# ============================================================
# object_partitions N-sweep 两机通用入口(B3 标定,设计裁定 2026-07-25)。
#
# 一条命令两台机(ARM/x86)都能跑——不手动 conda activate、不硬编 LD_LIBRARY_PATH:
#   - PY 由 scripts/env/resolve_py.sh 自动解析(对齐 pin 的 xarch,两种 conda 前缀都扫);
#   - env/lib 从 $PY 反推前置(同 bench_capture.sh:x86 媒体解码 LD 顺序坑);
#   - 数据根用 $VOLC_DE_BENCH_ROOT(两机各自的 $VOLC_DE_BENCH_ROOT,环境变量已通用);
#   - --out 自动带 $(uname -m),两机产物不撞名,事后 sweep 一起判读。
#
# 用法(每台 benchmark 主机各运行一次,无需改任何路径)::
#     bash scripts/bench/sweep_object_partitions.sh
#
# 可覆盖(环境变量):
#   RAY_NUM_CPUS(默认 64,两机需相等才可比)  GRID("1 8 16 32 64 96")
#   ROUNDS(3)  WARMUP(1)  OUT_DIR($DE/bench-results/objsweep_0727)
#   OBJSWEEP_DRYRUN=1  只打印将执行的真实 argv 后退出(验分词,不跑)
# ============================================================
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

# ---- 1) 统一解析主线 python(免手动 activate;两机同一入口)----
PY="$(bash scripts/env/resolve_py.sh)" || {
  echo "[objsweep] 找不到对齐的 xarch python(见 resolve_py.sh 提示)" >&2; exit 2; }
echo "[objsweep] PY=$PY"

# ---- 2) env/lib 前置(从 $PY 反推,不硬编 conda 安装路径)----
if [[ "$PY" == */* ]]; then
  PYENV_ROOT="$(dirname "$(dirname "$PY")")"
  [[ -d "$PYENV_ROOT/lib" ]] && export LD_LIBRARY_PATH="$PYENV_ROOT/lib:${LD_LIBRARY_PATH:-}"
fi

# ---- 3) 防 shell 残留变量(继承 VOLC_UDF_CONCURRENCY/USE_PROCESS 会破坏标定)----
unset VOLC_UDF_CONCURRENCY USE_PROCESS

# ---- 3b) scratch 落盘 + 开跑前清残留 + 空间预检(目标:一条命令两台机都跑得下、不再爆盘)。
# 两个 temp sink:① Ray spill/session → CLI ray.init(_temp_dir=$VOLC_RAY_TEMP_DIR);
#                ② 物理切片 vsplit_*/中间 Lance/work → 认 $TMPDIR(Python tempfile/ffmpeg 都读)。
# 单盘机(如 ARM,只有根盘)无处可挪——靠每轮自清(sweep_point._purge_round_temp)把峰值压到一轮;
# 多盘机(如 x86)自动挑**可用空间最大**的盘放 scratch。可显式覆盖 VOLC_RAY_TEMP_DIR/TMPDIR。
_pick_scratch_base() {  # 候选里选 avail 字节数最大的可写目录(单盘机自然落根盘,多盘机落大盘)
  local best="" ba=0 a
  for d in /data/data1 /data/data2 /data/data-bak /data "${TMPDIR:-/tmp}" /tmp; do
    [[ -d "$d" && -w "$d" ]] || continue
    a=$(df -P -B1 "$d" 2>/dev/null | awk 'NR==2{print $4+0}')
    [[ "${a:-0}" -gt "$ba" ]] && { ba="$a"; best="$d"; }
  done
  echo "$best"
}
_SB="$(_pick_scratch_base)"
if [[ -n "$_SB" ]]; then
  export VOLC_RAY_TEMP_DIR="${VOLC_RAY_TEMP_DIR:-$_SB/ray_tmp_$(id -u)}"
  [[ -z "${VOLC_OBJSWEEP_KEEP_TMPDIR:-}" ]] && export TMPDIR="${TMPDIR:-$_SB/tmp_$(id -u)}"
  mkdir -p "$VOLC_RAY_TEMP_DIR" "$TMPDIR" 2>/dev/null || true
fi
# 开跑前清历史崩溃残留(本工具的切片/临时/ray 会话;find 逐个删,不撑爆 argv;只清本 uid 私有目录 + /tmp 本项目前缀)
for _p in "${TMPDIR:-/tmp}" "${VOLC_RAY_TEMP_DIR:-}" /tmp; do
  [[ -d "$_p" ]] && find "$_p" -maxdepth 1 \
    \( -name 'vsplit_*' -o -name 'vframes_*' -o -name 'objsweep_*' -o -name 'session_*' \) \
    -exec rm -rf {} + 2>/dev/null || true
done
_AVG=$(df -P -BG "${TMPDIR:-/tmp}" 2>/dev/null | awk 'NR==2{gsub("G","",$4); print $4+0}')
echo "[objsweep] scratch=${_SB:-/tmp} 可用=${_AVG:-?}G  RAY=${VOLC_RAY_TEMP_DIR:-/tmp/ray} TMPDIR=${TMPDIR:-/tmp}"
if [[ -n "${_AVG:-}" && "${_AVG:-0}" -lt "${OBJSWEEP_MIN_FREE_GB:-40}" ]]; then
  echo "[objsweep][WARN] scratch 盘可用 ${_AVG}G < ${OBJSWEEP_MIN_FREE_GB:-40}G 阈值:单轮物理切片可能装不下。" >&2
  echo "[objsweep][WARN] 先腾空间(清缓存/旧结果)或设更大盘;继续跑有爆盘风险。" >&2
fi

# ---- 4) 数据根 / 参数(环境变量已通用;可覆盖)----
DE="${VOLC_DE_BENCH_ROOT:?set VOLC_DE_BENCH_ROOT to the de_bench data root}"
# fixture 规模:scale=接近 A/B 的 ~1000 对象(**定量标定平台/回落点**);
#              canonical=20 对象 smoke(只定性,分区数会 ≥ 对象数,best_n 是伪最优,勿据此定默认)。
FIXTURE="${FIXTURE:-scale}"
if [[ "$FIXTURE" == "scale" ]]; then
  VIDEO_LANCE="${VIDEO_LANCE:-$DE/fixtures/canonical/msrvtt_scale_video.lance}"
  AUDIO_LANCE="${AUDIO_LANCE:-$DE/fixtures/canonical/librispeech_scale_audio.lance}"
else
  VIDEO_LANCE="${VIDEO_LANCE:-$DE/fixtures/canonical/msrvtt_video.lance}"
  AUDIO_LANCE="${AUDIO_LANCE:-$DE/fixtures/canonical/librispeech_audio.lance}"
fi
OUT_DIR="${OUT_DIR:-$DE/bench-results/objsweep_0727_$FIXTURE}"
RAY_NUM_CPUS="${RAY_NUM_CPUS:-64}"
GRID="${GRID:-1 8 16 32 64 96}"
ROUNDS="${ROUNDS:-3}"
WARMUP="${WARMUP:-1}"
ARCH="$(uname -m)"
SWEEP="scripts/bench/sweep_object_partitions.py"
# 只跑指定模态(默认三条全跑);补单条时用 MODALITIES="video_segments"
MODALITIES="${MODALITIES:-audio video video_segments}"
echo "[objsweep] FIXTURE=$FIXTURE MODALITIES=\"$MODALITIES\" video=$VIDEO_LANCE audio=$AUDIO_LANCE"

run() {  # run <modality> <extra args...>
  local mod="$1"; shift
  case " $MODALITIES " in *" $mod "*) ;; *) return 0 ;; esac  # 不在清单则跳过
  local -a cmd=("$PY" "$SWEEP" --modality "$mod"
    --ray-num-cpus "$RAY_NUM_CPUS" --grid "$GRID"
    --rounds "$ROUNDS" --warmup "$WARMUP"
    --out "$OUT_DIR/${mod}_${ARCH}.json" "$@")
  if [[ "${OBJSWEEP_DRYRUN:-0}" == "1" ]]; then
    printf '[objsweep][dryrun]'; printf ' %q' "${cmd[@]}"; printf '\n'; return 0
  fi
  echo "[objsweep] === $mod ($ARCH) ==="
  "${cmd[@]}"
}

run audio \
  --task tasks/audio_asr_prep_canonical.json \
  --objects-lance "$AUDIO_LANCE" \
  --spec '{"strategy":"fixed_interval_ms","interval_ms":1000}'

run video \
  --task tasks/video_vectorize_cpu.json \
  --objects-lance "$VIDEO_LANCE" \
  --spec '{"strategy":"keyframe"}'

run video_segments \
  --task tasks/video_scene_split_etl.json \
  --objects-lance "$VIDEO_LANCE"

echo "[objsweep] 完成 -> $OUT_DIR/{audio,video,video_segments}_${ARCH}.json"
