#!/usr/bin/env bash
set -uo pipefail
# ============================================================
# promote_media_scale:把 scale 规模的媒体文件从 raw 提升(promote)成**独立 fixture**,
#   使 raw 归档可删。区别于 materialize_media_manifests.sh(那只从 raw 原地重建 manifest、不脱离 raw)。
#
# 按 configs/scale_freeze.json 的冻结口径:
#   image=5000 / audio=1000 / video=min(1000,可用) → copy/hardlink 到
#   $VOLC_DE_BENCH_ROOT/fixtures/media/<kind>/scale/files/,manifest 指向该独立目录。
#
# 做法(每模态):
#   1. 从 SRC_<kind> 确定性选 LIMIT_<kind> 个文件(排序+limit,与 builder 一致);
#   2. hardlink(默认,省空间;跨 FS 自动回退 copy)到 scale/files/<kind>_<idx>__<basename>;
#   3. build_file_manifest_dataset.py 从 scale/files/ 建 manifest(file_path 指 scale,自带 sha256/bytes/basename + rollup);
#   4. WITH_DURATION=1 且有 ffprobe 时,给 audio/video 行补 duration_s;
#   5. 打印 rollup;提示两机 check_media_parity。
#
# 用法(两机各跑,KINDS/LIMIT/SRC_* 一致):
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
#   bash scripts/data/promote_media_scale.sh                      # 冻结默认规模
#   KINDS=video LIMIT_video=800 bash scripts/data/promote_media_scale.sh   # video 按可用数封顶
#   COPY=1 bash scripts/data/promote_media_scale.sh               # 强制 copy(默认 hardlink)
#
# 可覆盖:KINDS / LIMIT_image|audio|video / SRC_image|audio|video / COPY(=1) / WITH_DURATION(=1) / SCALE_BASE
# ============================================================
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DE="${VOLC_DE_BENCH_ROOT:?请先 export VOLC_DE_BENCH_ROOT}"
KINDS="${KINDS:-image audio video}"
LIMIT_image="${LIMIT_image:-5000}"
LIMIT_audio="${LIMIT_audio:-1000}"
LIMIT_video="${LIMIT_video:-1000}"
SRC_image="${SRC_image:-$DE/raw/extracted}"
SRC_audio="${SRC_audio:-$DE/raw/extracted}"
SRC_video="${SRC_video:-$DE/raw/extracted}"
SCALE_BASE="${SCALE_BASE:-$DE/fixtures/media}"
BUILDER="$REPO/scripts/data/build_file_manifest_dataset.py"

echo "[promote] arch=$(uname -m) kinds='$KINDS' base=$SCALE_BASE link=$([[ ${COPY:-0} == 1 ]] && echo copy || echo hardlink)"
rc=0
for KIND in $KINDS; do
  src_var="SRC_${KIND}";   SRC="${!src_var}"
  lim_var="LIMIT_${KIND}"; LIMIT="${!lim_var:-0}"
  SCALE_DIR="$SCALE_BASE/$KIND/scale"
  FILES="$SCALE_DIR/files"
  MAN="$SCALE_DIR/${KIND}_manifest.scale.jsonl"
  if [[ ! -e "$SRC" ]]; then echo "[promote][WARN] $KIND 源不存在: $SRC（SRC_${KIND}=）;跳过"; rc=1; continue; fi
  echo "----- $KIND  src=$SRC  limit=$LIMIT -> $FILES -----"
  rm -rf "$SCALE_DIR"; mkdir -p "$FILES"

  # 选 + link/copy(确定性);返回实际 promote 数
  CNT="$(KIND="$KIND" LIMIT="$LIMIT" SRC="$SRC" FILES="$FILES" COPY="${COPY:-0}" python3 - <<'PY'
import os, shutil, sys
from pathlib import Path
EXTS = {"image":{".jpg",".jpeg",".png",".bmp",".webp"},
        "audio":{".wav",".flac",".mp3",".m4a",".ogg",".opus"},
        "video":{".mp4",".mkv",".mov",".avi",".webm",".m4v"},
        "pdf":{".pdf"}}
kind, limit = os.environ["KIND"], int(os.environ["LIMIT"])
src, files = Path(os.environ["SRC"]), Path(os.environ["FILES"])
force_copy = os.environ.get("COPY") == "1"
exts = EXTS[kind]
# 派生守卫：新版派生统一落 .dj_derived/；新旧两版派生命名({op}__{hash} / {base}__{op})**都带 "__"**，
# 而真实源(LibriSpeech NNN-NNN-NNNN / MSR-VTT videoNNNN / 抽取器 img_NNNNNN)均无 "__"
# → basename 含 "__" 一律视为派生。旧守卫只匹配 __audio_/__video_，漏掉 xxx__resize.mp4 之类
# → 两机垃圾量不同 → sorted+limit 选集不同 → scale rollup 跨机不等。
def is_derived(p): return ".dj_derived" in p.parts or "__" in p.name
cand = ([src] if (src.is_file() and src.suffix.lower() in exts)
        else sorted(p for p in src.rglob("*")
                    if p.is_file() and p.suffix.lower() in exts and not is_derived(p)))
if limit > 0: cand = cand[:limit]
if not cand: sys.exit(f"no {kind} files under {src}")
for idx, p in enumerate(cand):
    dst = files / f"{kind}_{idx:08d}__{p.name}"
    if force_copy:
        shutil.copy2(p, dst)
    else:
        try: os.link(p, dst)          # hardlink:零额外空间,raw 源删了数据仍在
        except OSError: shutil.copy2(p, dst)  # 跨 FS 回退 copy
print(len(cand))
PY
)" || { echo "[promote][WARN] $KIND 选取/link 失败: $CNT"; rc=1; continue; }
  echo "[promote] $KIND promoted $CNT 文件 -> $FILES"

  python3 "$BUILDER" --kind "$KIND" --source "$FILES" --manifest "$MAN" --limit 0 \
    || { echo "[promote][WARN] $KIND manifest 构建失败"; rc=1; continue; }

  # 可选:补 duration_s(audio/video,需 ffprobe)
  if [[ "${WITH_DURATION:-0}" == "1" && ( "$KIND" == "audio" || "$KIND" == "video" ) ]] && command -v ffprobe >/dev/null 2>&1; then
    MAN="$MAN" python3 - <<'PY'
import json, os, subprocess
man = os.environ["MAN"]
def dur(p):
    try:
        out = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration",
                              "-of","default=nw=1:nk=1", p], capture_output=True, text=True, timeout=30)
        return round(float(out.stdout.strip()), 3)
    except Exception:
        return None
rows = [json.loads(l) for l in open(man, encoding="utf-8") if l.strip()]
for r in rows:
    r["duration_s"] = dur(r.get("file_path", ""))
with open(man, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
tot = sum(r["duration_s"] for r in rows if isinstance(r.get("duration_s"), (int, float)))
print(f"[promote] duration 补全: {len(rows)} 行, 总时长 {round(tot,1)}s")
PY
  fi
done

echo ""
echo "[promote] done (rc=$rc). 两机各跑后比对(KINDS/LIMIT 一致):"
for KIND in $KINDS; do
  echo "  python3 scripts/validation/check_media_parity.py --manifest \\"
  echo "    $SCALE_BASE/$KIND/scale/${KIND}_manifest.scale.jsonl  <对端同名文件>"
done
echo "[promote] rollup 一致即两机同源;**parity 全 PASS 后** raw 归档才可删(独立 fixture 已含数据)。"
exit "$rc"
