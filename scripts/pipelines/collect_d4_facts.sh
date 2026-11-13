#!/usr/bin/env bash
# Collect D4 real-run facts without treating expected golden full FAIL as fatal.
#
# This script is for fact collection, not formal perf. It runs representative
# core pipelines, emits golden manifests, records golden full results, and
# freezes scale sidecars. Golden exit 3 is preserved in logs and summary instead
# of aborting the whole collection.

set -uo pipefail

REPO="${REPO:-<repo>}"
DE="${VOLC_DE_BENCH_ROOT:?set VOLC_DE_BENCH_ROOT to the de_bench data root}"
# PY 探测：只判 -x/import sys 不够——残废 xarch 环境(缺 daft/lance/pyarrow)也过 import sys，
# 却让每条 pipeline 报 ModuleNotFoundError: daft。
# 逐候选验证**真运行依赖**齐全，选不到就早 FATAL，不让后面糊一屏 traceback。
_py_usable() { [[ -n "${1:-}" ]] && "$1" -c 'import sys, daft, lance, pyarrow' >/dev/null 2>&1; }

if [[ -n "${PY:-}" ]] && ! _py_usable "$PY"; then
  echo "[D4][WARN] 显式 PY 不可用（缺 daft/lance/pyarrow），忽略：$PY"
  PY=""
fi
# 免手动 conda activate / export PY（一键跑）：解析器自动找**完整对齐 x86 的 xarch**
# (daft/lance/pyarrow/av 全等 pin，排除 DJ 基线 xdj)，命中写机器本地缓存，下次秒中。
if [[ -z "${PY:-}" ]]; then
  PY="$(PY="" bash "$REPO/scripts/env/resolve_py.sh" || true)"
fi
if [[ -z "${PY:-}" ]] || ! _py_usable "$PY"; then
  echo "[D4][FATAL] 解析不到完整对齐 x86 的 xarch(daft 0.7.2/lance 8.0.1/pyarrow 22.0.0/av 17.1.0)。" >&2
  echo "[D4][FATAL] 建/修同名 xarch：conda deactivate && FORCE_RECREATE=1 bash scripts/env/rebuild_xarch.sh" >&2
  exit 2
fi
if [[ -n "${PY:-}" ]]; then
  PY_BIN_DIR="$(dirname "$PY")"
  export PATH="$PY_BIN_DIR:$PATH"
fi
PROFILE_NAME="${PROFILE_NAME:-smoke}"
ROUNDS="${ROUNDS:-1}"
OUT_ROOT="${OUT_ROOT:-$DE/bench-results/d4_real_run_$(uname -m)_$(date +%Y%m%d_%H%M%S)}"

export VOLC_DE_BENCH_ROOT="$DE"
export OUT_ROOT
# CPU 基准：强制 torch 走纯 CPU。本机是 ARM+GPU(Grace-Hopper 类，torch 2.12+cu130)，Ray worker
# 里带 CUDA context 的 torch 在 encode .to() 时 GIL/PyInterpreter incref 段错误(SIGSEGV)。清空
# CUDA_VISIBLE_DEVICES 让 torch 不初始化 CUDA→纯 CPU，规避该崩(GPU 算子本就 deferred，不需要 GPU)。
export CUDA_VISIBLE_DEVICES=""

mkdir -p "$OUT_ROOT"/{manifests,two_layer,scale,logs}
echo "$OUT_ROOT" > /tmp/d4_latest_out_root.txt

fatal_step() {
  local label="$1"
  shift
  echo "========== FATAL STEP: $label =========="
  "$@"
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "[FATAL FAIL] $label rc=$rc"
    exit "$rc"
  fi
  echo "[FATAL OK]   $label"
}

run_step() {
  local label="$1"
  shift
  echo "========== STEP: $label =========="
  "$@"
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "[STEP OK]   $label"
  else
    echo "[STEP FAIL] $label rc=$rc"
  fi
  return 0
}

run_step_logged() {
  local label="$1"
  local log_path="$2"
  local rc_path="$3"
  shift 3
  echo "========== STEP: $label =========="
  "$@" > "$log_path" 2>&1
  local rc=$?
  echo "$rc" > "$rc_path"
  if [[ $rc -eq 0 ]]; then
    echo "[STEP OK]   $label log=$log_path"
  else
    echo "[STEP FAIL] $label rc=$rc log=$log_path"
  fi
  tail -80 "$log_path" || true
  return 0
}

golden_full() {
  local task_name="$1"
  local manifest="$2"
  local log="$OUT_ROOT/manifests/${task_name}.golden_full.log"
  "$PY" scripts/validation/check_golden_acceptance.py \
    --pipeline-id "$task_name" \
    --result-json "$manifest" \
    --result-root "$VOLC_DE_BENCH_ROOT" \
    > "$log" 2>&1
  local rc=$?
  echo "$rc" > "$OUT_ROOT/manifests/${task_name}.golden_full.rc"
  echo "[golden] $task_name rc=$rc log=$log"
  tail -60 "$log" || true
  return 0
}

run_single_pipeline() {
  local task_name="$1"
  local run_log="$OUT_ROOT/logs/${task_name}.run.log"
  local manifest="$OUT_ROOT/manifests/${task_name}.golden_manifest.json"

  echo "========== single pipeline: $task_name =========="
  TASK="$task_name" ENGINES=daft_ray ROUNDS="$ROUNDS" PROFILE_NAME="$PROFILE_NAME" OUT_ROOT="$OUT_ROOT" \
    bash scripts/pipelines/run_pipeline.sh > "$run_log" 2>&1
  local run_rc=$?
  echo "$run_rc" > "$OUT_ROOT/logs/${task_name}.run.rc"
  echo "[run] $task_name rc=$run_rc log=$run_log"
  tail -40 "$run_log" || true
  if [[ $run_rc -ne 0 ]]; then
    echo "[SKIP] $task_name: run failed; skip manifest/golden for this task"
    return 0
  fi

  local result_json
  result_json=$(find "$OUT_ROOT" -type f -name "${task_name}@v0__daft_ray__*.json" | sort | tail -1)
  if [[ -z "$result_json" ]]; then
    echo "[SKIP] $task_name: no result json found under $OUT_ROOT"
    return 0
  fi
  echo "[result] $task_name result=$result_json"

  run_step "emit:$task_name" "$PY" scripts/pipelines/emit_run_manifest.py \
    --task "$task_name" \
    --result-json "$result_json" \
    --out "$manifest"

  if [[ -f "$manifest" ]]; then
    golden_full "$task_name" "$manifest"
  else
    echo "[SKIP] $task_name: manifest missing after emit"
  fi
}

# 读对象输入 Lance 的 sidecar dataset_fingerprint（build_input_fingerprint_sidecar 生成）。
# 两层 emit 手工拼 manifest（无 --result-json），故从 sidecar 取真实 input_fingerprint 传进去。
sidecar_fp() {
  local lance="$1"
  local meta="${lance%.lance}.mirror.meta.json"
  [[ -f "$meta" ]] || return 0
  "$PY" - "$meta" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("dataset_fingerprint", ""))
except Exception:
    pass
PY
}

freeze_input() {
  local pipeline="$1"
  local input_path="$2"
  shift 2
  run_step "freeze:$pipeline" "$PY" scripts/validation/freeze_scale_input.py \
    --pipeline "$pipeline" \
    --input "$input_path" \
    --out "$OUT_ROOT/scale/${pipeline}.scale.freeze.json" \
    "$@"
}

summarize() {
  echo "========== summary =========="
  echo "OUT_ROOT=$OUT_ROOT"
  echo "[files] manifests"
  find "$OUT_ROOT/manifests" -type f | sort || true
  echo "[files] scale"
  find "$OUT_ROOT/scale" -type f -name '*.scale.freeze.json' | sort || true

  "$PY" - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["OUT_ROOT"])
print("| item | path | status |")
print("|---|---|---|")
for p in sorted((out / "logs").glob("*.run.rc")):
    task = p.name.removesuffix(".run.rc")
    rc = p.read_text().strip()
    print(f"| run:{task} | {out / 'logs' / (task + '.run.log')} | rc={rc} |")
for p in sorted((out / "manifests").glob("*.golden_full.rc")):
    task = p.name.removesuffix(".golden_full.rc")
    rc = p.read_text().strip()
    status = "OK" if rc == "0" else f"FAIL rc={rc}"
    print(f"| golden:{task} | {out / 'manifests' / (task + '.golden_full.log')} | {status} |")
for p in sorted((out / "scale").glob("*.scale.freeze.json")):
    try:
        j = json.load(open(p))
        print(
            f"| scale:{j.get('pipeline')} | {p} | "
            f"bytes={j.get('bytes')} rows={j.get('rows')} "
            f"threshold={j.get('threshold_status')} unblocked={j.get('perf_unblocked')} |"
        )
    except Exception as exc:
        print(f"| scale | {p} | unreadable:{exc} |")
PY
}

cd "$REPO" || exit 2

echo "[D4] repo=$REPO"
echo "[D4] VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT"
echo "[D4] OUT_ROOT=$OUT_ROOT"
echo "[D4] PY=$PY"

# 数据根守卫：真跑前先探关键 fixtures 是否在。缺太多几乎必是 VOLC_DE_BENCH_ROOT 指错
# （如误指冒烟数据根而非正式数据根）——早报，别让后面糊一屏 traceback。
check_data_root() {
  local expected=(
    "fixtures/text_fineweb_edu_s0.lance"
    "fixtures/text_corpus_s0.lance"
    "fixtures/canonical/laion_subset_image.lance"
    "fixtures/media/image_manifest.jsonl"
    "fixtures/media/pdf_manifest.jsonl"
    "fixtures/media/ad_manifest.jsonl"
    "fixtures/canonical/librispeech_audio.lance"
    "fixtures/canonical/msrvtt_video.lance"
  )
  local missing=0 total=${#expected[@]}
  for rel in "${expected[@]}"; do
    [[ -e "$VOLC_DE_BENCH_ROOT/$rel" ]] || { echo "[D4][data] 缺: $VOLC_DE_BENCH_ROOT/$rel"; missing=$((missing+1)); }
  done
  echo "[D4][data] 关键输入 $((total-missing))/$total 命中"
  if (( missing * 2 > total )); then
    echo "[D4][WARN] ⚠️ 过半关键输入缺失——VOLC_DE_BENCH_ROOT 很可能指向了冒烟数据根而非正式数据根。"
    echo "[D4][WARN]    继续跑只会收到大量假失败。确认后 export VOLC_DE_BENCH_ROOT=<真数据根> 重跑。"
    if [[ "${D4_ALLOW_SPARSE_ROOT:-0}" != "1" ]]; then
      echo "[D4][FATAL] 数据根疑似错误，已中止（如确要在稀疏根上跑，设 D4_ALLOW_SPARSE_ROOT=1 覆盖）。" >&2
      exit 2
    fi
  fi
}
check_data_root

# Setup/preflight remains fatal. If these fail, collected facts are not usable.
fatal_step "git-pull" git pull origin master
fatal_step "python-version" "$PY" -V
fatal_step "emitter-tests" "$PY" -m pytest tests/test_emit_run_manifest.py -q
fatal_step "golden-scale-tests" "$PY" -m pytest tests/test_golden_extract.py tests/test_golden_acceptance.py tests/test_scale_freeze.py -q
fatal_step "op-source-gate" "$PY" scripts/validation/check_op_sources.py
fatal_step "golden-dry-gate" "$PY" scripts/validation/check_golden_acceptance.py

# input_fingerprint sidecar 预检：缺 .mirror.meta.json 的 lance 输入会让 golden
# required_fingerprints=input_fingerprint 判缺失 FAIL（如 text_corpus_s0.lance）。
# 幂等补齐（同内容→同指纹）；已存在则跳过，不重复扫 216MB。
ensure_sidecar() {
  local lance="$1"
  local meta="${lance%.lance}.mirror.meta.json"
  if [[ -e "$meta" ]]; then
    echo "[D4][sidecar] 已存在，跳过：$meta"
    return 0
  fi
  if [[ ! -e "$lance" ]]; then
    echo "[D4][sidecar] 输入不存在，跳过：$lance"
    return 0
  fi
  echo "[D4][sidecar] 补建：$lance → $meta"
  "$PY" scripts/data/build_input_fingerprint_sidecar.py --input "$lance" || \
    echo "[D4][sidecar][WARN] 补建失败（golden input_fingerprint 可能仍缺）：$lance"
}

# dedup fixture 预检：text_corpus_minhash_dedup 需含**已知重复**才能满足 golden
# has_kept_and_dropped（真实语料前 2000 行既无重复又全过 filter → dropped=0 FAIL）。
# 从真实 text_corpus_s0.lance 派生：全量 + 前部注入 50 精确重复（真实文本复制）。缺则幂等建。
DEDUP_SRC="$VOLC_DE_BENCH_ROOT/fixtures/text_corpus_s0.lance"
DEDUP_FIXTURE="$VOLC_DE_BENCH_ROOT/fixtures/text_corpus_dedup_s0.lance"
ensure_dedup_fixture() {
  if [[ -e "$DEDUP_FIXTURE" ]]; then
    echo "[D4][dedup-fixture] 已存在，跳过：$DEDUP_FIXTURE"
    return 0
  fi
  if [[ ! -e "$DEDUP_SRC" ]]; then
    echo "[D4][dedup-fixture][WARN] 源语料不存在，无法派生：$DEDUP_SRC（minhash golden 将 FAIL）"
    return 0
  fi
  echo "[D4][dedup-fixture] 从 $DEDUP_SRC 派生（全量 + 注入 50 精确重复）→ $DEDUP_FIXTURE"
  "$PY" scripts/data/build_dedup_fixture.py \
    --source "$DEDUP_SRC" --out "$DEDUP_FIXTURE" \
    --sample-rows 200000 --inject-dups 50 --field text || \
    echo "[D4][dedup-fixture][WARN] 派生失败（minhash golden 可能仍 FAIL）"
}
ensure_dedup_fixture
ensure_sidecar "$DEDUP_FIXTURE"

# Single-layer representative core runs. Any individual run/golden failure is recorded, not fatal.
run_single_pipeline pipeline_text_fineweb_full_min
run_single_pipeline pipeline_text_vectorize_full_min
run_single_pipeline text_corpus_minhash_dedup
run_single_pipeline image_laion_clean_canonical
run_single_pipeline image_coco_audit
run_single_pipeline pipeline_pdf_full_min
run_single_pipeline pipeline_ad_nuscenes_min

# Freeze sidecars for known same-source inputs. Missing paths are recorded per pipeline.
freeze_input pipeline_text_fineweb_full_min "$VOLC_DE_BENCH_ROOT/fixtures/text_fineweb_edu_s0.lance"
freeze_input pipeline_text_vectorize_full_min "$VOLC_DE_BENCH_ROOT/fixtures/text_fineweb_edu_s0.lance"
freeze_input text_corpus_minhash_dedup "$VOLC_DE_BENCH_ROOT/fixtures/text_corpus_dedup_s0.lance"
freeze_input image_laion_clean_canonical "$VOLC_DE_BENCH_ROOT/fixtures/canonical/laion_subset_image.lance"
freeze_input image_coco_audit "$VOLC_DE_BENCH_ROOT/fixtures/media/image_manifest.jsonl"
freeze_input pipeline_pdf_full_min "$VOLC_DE_BENCH_ROOT/fixtures/media/pdf_manifest.jsonl"
freeze_input pipeline_ad_nuscenes_min "$VOLC_DE_BENCH_ROOT/fixtures/media/ad_manifest.jsonl"

echo "========== two-layer audio =========="
run_step_logged "audio-two-layer-run" \
  "$OUT_ROOT/logs/audio_two_layer.run.log" \
  "$OUT_ROOT/logs/audio_two_layer.run.rc" \
  "$PY" scripts/pipelines/run_two_layer_audio.py \
  --task tasks/audio_asr_prep_canonical.json \
  --objects-lance "$VOLC_DE_BENCH_ROOT/fixtures/canonical/librispeech_audio.lance" \
  --spec '{"strategy":"fixed_interval_ms","interval_ms":1000}' \
  --segments-out "$OUT_ROOT/two_layer/librispeech_audio_segments.lance" \
  --seg-dir "$OUT_ROOT/two_layer/audio_segments_files" \
  --dj-out "$OUT_ROOT/two_layer/librispeech_dj_segments.jsonl" \
  --json-out "$OUT_ROOT/two_layer/audio_two_layer_metrics.json"

audio_status="failed"
if [[ "$(cat "$OUT_ROOT/logs/audio_two_layer.run.rc" 2>/dev/null || echo 1)" == "0" ]]; then
  audio_status="ok"
fi
audio_fp="$(sidecar_fp "$VOLC_DE_BENCH_ROOT/fixtures/canonical/librispeech_audio.lance")"
audio_fp_args=()
[[ -n "$audio_fp" ]] && audio_fp_args=(--fingerprint "input_fingerprint=$audio_fp")
run_step "emit:audio_asr_prep_canonical" "$PY" scripts/pipelines/emit_run_manifest.py \
  --task audio_asr_prep_canonical \
  --status "$audio_status" \
  --lance-output objects=fixtures/canonical/librispeech_audio.lance \
  --lance-output segments="$OUT_ROOT/two_layer/librispeech_audio_segments.lance" \
  --primary-output segments \
  --parent-link 'audio_segments.parent_id->media_objects:segments.parent_id->objects.sample_id' \
  "${audio_fp_args[@]}" \
  --note 'filter counts unavailable unless object-stage counters are emitted' \
  --out "$OUT_ROOT/manifests/audio_asr_prep_canonical.golden_manifest.json"
golden_full audio_asr_prep_canonical "$OUT_ROOT/manifests/audio_asr_prep_canonical.golden_manifest.json"

audio_segments="$("$PY" - <<'PY'
import json
import os
p = os.environ["OUT_ROOT"] + "/two_layer/audio_two_layer_metrics.json"
try:
    print(json.load(open(p)).get("daft_segments", 0))
except Exception:
    print(0)
PY
)"
freeze_input audio_asr_prep_canonical "$VOLC_DE_BENCH_ROOT/fixtures/canonical/librispeech_audio.lance" --metric "segments=$audio_segments"

echo "========== two-layer video =========="
# 注：改用 video_vectorize_cpu 跑帧派生。video_clip_etl_canonical 的对象层过滤把
# msrvtt_video 20 条全滤掉(survived 0/20, derived_rows=0, 空 Lance)——这是**待查事实**
# (fixture 太小/编解码不符 vs 对象层 filter 阈值过严)，非成功结果。此处换 task 是为收
# 帧派生事实，video_clip_etl_canonical 的 0-survivor 需单独回 pipeline/fixture 排查，不静默吞。
run_step_logged "video-two-layer-run" \
  "$OUT_ROOT/logs/video_two_layer.run.log" \
  "$OUT_ROOT/logs/video_two_layer.run.rc" \
  "$PY" scripts/pipelines/run_two_layer_video.py \
  --task tasks/video_vectorize_cpu.json \
  --objects-lance "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance" \
  --segments-out "$OUT_ROOT/two_layer/msrvtt_video_frames.lance" \
  --spec '{"strategy":"keyframe"}' \
  --frame-height 224 \
  --frame-width 224

video_status="failed"
if [[ "$(cat "$OUT_ROOT/logs/video_two_layer.run.rc" 2>/dev/null || echo 1)" == "0" ]]; then
  video_status="ok"
fi
video_fp="$(sidecar_fp "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance")"
video_fp_args=()
[[ -n "$video_fp" ]] && video_fp_args=(--fingerprint "input_fingerprint=$video_fp")
run_step "emit:video_vectorize_cpu" "$PY" scripts/pipelines/emit_run_manifest.py \
  --task video_vectorize_cpu \
  --status "$video_status" \
  --lance-output objects=fixtures/canonical/msrvtt_video.lance \
  --lance-output segments="$OUT_ROOT/two_layer/msrvtt_video_frames.lance" \
  --primary-output segments \
  --parent-link 'video_frames.parent_id->media_objects:segments.parent_id->objects.sample_id' \
  "${video_fp_args[@]}" \
  --note 'input_fingerprint 取自对象输入 sidecar（build_input_fingerprint_sidecar 生成）' \
  --out "$OUT_ROOT/manifests/video_vectorize_cpu.golden_manifest.json"
golden_full video_vectorize_cpu "$OUT_ROOT/manifests/video_vectorize_cpu.golden_manifest.json"

freeze_input video_vectorize_cpu "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance"

echo "========== two-layer video segments (scene_split) =========="
# 设计裁定 2026-07-08 口径：scene split 的 primary golden 产物是 **video_segments**（物理场景/时间
# 片段），非 video_frames。真物理切片（scene→duration split）+ ffprobe 富元数据（parent_id/
# segment_index/start_ms/end_ms/duration_ms/segment_path/spec_fingerprint）。
run_step_logged "video-segments-run" \
  "$OUT_ROOT/logs/video_segments.run.log" \
  "$OUT_ROOT/logs/video_segments.run.rc" \
  "$PY" scripts/pipelines/run_two_layer_video_segments.py \
  --task tasks/video_scene_split_etl.json \
  --objects-lance "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance" \
  --segments-out "$OUT_ROOT/two_layer/msrvtt_video_segments.lance" \
  --frames-out "$OUT_ROOT/two_layer/msrvtt_video_frames.lance" \
  --failures-out "$OUT_ROOT/two_layer/msrvtt_video_frame_failures.lance"

vseg_status="failed"
if [[ "$(cat "$OUT_ROOT/logs/video_segments.run.rc" 2>/dev/null || echo 1)" == "0" ]]; then
  vseg_status="ok"
fi
vseg_fp="$(sidecar_fp "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance")"
vseg_fp_args=()
[[ -n "$vseg_fp" ]] && vseg_fp_args=(--fingerprint "input_fingerprint=$vseg_fp")
run_step "emit:video_scene_split_etl" "$PY" scripts/pipelines/emit_run_manifest.py \
  --task video_scene_split_etl \
  --status "$vseg_status" \
  --lance-output objects=fixtures/canonical/msrvtt_video.lance \
  --lance-output segments="$OUT_ROOT/two_layer/msrvtt_video_segments.lance" \
  --lance-output frames="$OUT_ROOT/two_layer/msrvtt_video_frames.lance" \
  --lance-output frame_failures="$OUT_ROOT/two_layer/msrvtt_video_frame_failures.lance" \
  --primary-output segments \
  --parent-link 'video_segments.parent_id->media_objects:segments.parent_id->objects.sample_id' \
  --parent-link 'video_frames.parent_id->video_segments.segment_id:frames.parent_id->segments.segment_id' \
  "${vseg_fp_args[@]}" \
  --note 'video_segments 物理切片（scene→duration）+ P-3 代表帧派生（frames/frame_failures）；derived_frame 三表集合守恒；input_fingerprint 取自对象输入 sidecar' \
  --out "$OUT_ROOT/manifests/video_scene_split_etl.golden_manifest.json"
golden_full video_scene_split_etl "$OUT_ROOT/manifests/video_scene_split_etl.golden_manifest.json"
freeze_input video_scene_split_etl "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance"

echo "========== two-layer video frames (clip_etl) =========="
# video_clip_etl_canonical -> video_frames（复用 run_two_layer_video，keyframe）。
# 若对象层 filter 把输入全部滤掉（0-survivor），golden 会因 frames 空而 FAIL；须排查对象层
# filter 阈值与 fixture 编解码/尺寸。不静默吞：如实运行、如实记 rc/golden。
run_step_logged "video-clip-frames-run" \
  "$OUT_ROOT/logs/video_clip_frames.run.log" \
  "$OUT_ROOT/logs/video_clip_frames.run.rc" \
  "$PY" scripts/pipelines/run_two_layer_video.py \
  --task tasks/video_clip_etl_canonical.json \
  --objects-lance "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance" \
  --segments-out "$OUT_ROOT/two_layer/msrvtt_clip_frames.lance" \
  --spec '{"strategy":"keyframe"}' \
  --frame-height 224 \
  --frame-width 224

vclip_status="failed"
if [[ "$(cat "$OUT_ROOT/logs/video_clip_frames.run.rc" 2>/dev/null || echo 1)" == "0" ]]; then
  vclip_status="ok"
fi
vclip_fp="$(sidecar_fp "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance")"
vclip_fp_args=()
[[ -n "$vclip_fp" ]] && vclip_fp_args=(--fingerprint "input_fingerprint=$vclip_fp")
run_step "emit:video_clip_etl_canonical" "$PY" scripts/pipelines/emit_run_manifest.py \
  --task video_clip_etl_canonical \
  --status "$vclip_status" \
  --lance-output objects=fixtures/canonical/msrvtt_video.lance \
  --lance-output segments="$OUT_ROOT/two_layer/msrvtt_clip_frames.lance" \
  --primary-output segments \
  --parent-link 'video_frames.parent_id->media_objects:segments.parent_id->objects.sample_id' \
  "${vclip_fp_args[@]}" \
  --note 'video_frames keyframe 派生；0-survivor 时 golden 应 FAIL（待查对象层 filter）' \
  --out "$OUT_ROOT/manifests/video_clip_etl_canonical.golden_manifest.json"
golden_full video_clip_etl_canonical "$OUT_ROOT/manifests/video_clip_etl_canonical.golden_manifest.json"
freeze_input video_clip_etl_canonical "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance"

summarize
