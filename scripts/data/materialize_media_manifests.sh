#!/usr/bin/env bash
set -uo pipefail
# ============================================================
# materialize_media_manifests:一键(重)建核心媒体任务的 file_manifest(image/audio/video[/pdf]),
#   带内容指纹(每文件 sha256+bytes + rollup),写到 $VOLC_DE_BENCH_ROOT/fixtures/media/。
#   配 scripts/validation/check_media_parity.py 做跨机同源校验。
#
# 解决的问题:核心 4 条里 video_clip_etl 两机 manifest 行数同(20)但内容不同源
#   (各从不对齐的 raw 各建一份)。本入口让重建**确定性 + 可指纹比对**:
#   raw 对齐后两机重建得到相同 rollup;未对齐时 check_media_parity 精确指出哪条不同。
#
# 用法:
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
#   # 默认建 video(就是当前不对齐的那条),limit 取 task 声明(video=1000,但受 raw 实际数量约束)
#   KINDS=video bash scripts/data/materialize_media_manifests.sh
#   # 全三模态,各取 50:
#   KINDS="image audio video" LIMIT=50 bash scripts/data/materialize_media_manifests.sh
#   # 指定源目录(raw 布局因机而异,务必两机一致):
#   SRC_video=$VOLC_DE_BENCH_ROOT/raw/msrvtt KINDS=video bash scripts/data/materialize_media_manifests.sh
#
# 可覆盖:KINDS / LIMIT / SRC_image / SRC_audio / SRC_video / SRC_pdf / OUT_DIR / NO_HASH(=1 关 sha256)
# ============================================================
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DE="${VOLC_DE_BENCH_ROOT:?请先 export VOLC_DE_BENCH_ROOT}"
KINDS="${KINDS:-video}"
LIMIT="${LIMIT:-50}"
OUT_DIR="${OUT_DIR:-$DE/fixtures/media}"
BUILDER="$REPO/scripts/data/build_file_manifest_dataset.py"

# 各模态默认源目录(raw 布局因机而异 → 两机务必一致;不存在则跳过并告警)
SRC_image="${SRC_image:-$DE/raw/extracted/images}"
SRC_audio="${SRC_audio:-$DE/raw/extracted}"
SRC_video="${SRC_video:-$DE/raw/extracted}"
SRC_pdf="${SRC_pdf:-$DE/raw/extracted}"

mkdir -p "$OUT_DIR"
HASH_FLAG=(); [[ "${NO_HASH:-0}" == "1" ]] && HASH_FLAG=(--no-hash)
echo "[materialize] arch=$(uname -m) kinds='$KINDS' limit=$LIMIT out=$OUT_DIR hash=$([[ ${NO_HASH:-0} == 1 ]] && echo off || echo on)"

rc=0
for KIND in $KINDS; do
  src_var="SRC_${KIND}"; SRC="${!src_var}"
  MAN="$OUT_DIR/${KIND}_manifest.jsonl"
  if [[ ! -e "$SRC" ]]; then
    echo "[materialize][WARN] $KIND 源不存在: $SRC（用 SRC_${KIND}= 指定;两机须一致）"; rc=1; continue
  fi
  echo "----- $KIND  src=$SRC -> $MAN -----"
  python3 "$BUILDER" --kind "$KIND" --source "$SRC" --manifest "$MAN" --limit "$LIMIT" "${HASH_FLAG[@]}" || {
    echo "[materialize][WARN] $KIND 构建失败"; rc=1; }
done

echo ""
echo "[materialize] done. 跨机同源校验:"
echo "  两机各跑本脚本(KINDS/LIMIT/SRC_* 一致) → 把各自 $OUT_DIR/<kind>_manifest.jsonl 放一处比对:"
echo "  python3 scripts/validation/check_media_parity.py --manifest <kind>.aarch64.jsonl <kind>.x86_64.jsonl"
echo "  rollup 一致=同源;不一致则脚本按 sha256 定位分歧文件。"
exit "$rc"
