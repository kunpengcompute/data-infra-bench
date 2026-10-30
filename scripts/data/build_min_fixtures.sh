#!/usr/bin/env bash
set -euo pipefail
# ============================================================
# 最小可验证 fixture — 每模态塞极小文件，让所有 spec pipeline 能跑穿，
# 用来定位"哪些算子不通"，不依赖真实大数据下载。
#
# 产出（$VOLC_DE_BENCH_ROOT/fixtures 下）：
#   text_fineweb_edu_s0.{lance,jsonl,manifest.json}  (TXT-1)
#   text_corpus_s0.{lance,jsonl,manifest.json}       (TXT-2)
#   media/audio_manifest.jsonl  media/image_manifest.jsonl  media/video_manifest.jsonl
#
# 用法（建议使用独立的数据根，不与正式数据根混用）：
#   conda activate xarch
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
#   bash scripts/data/build_min_fixtures.sh
# 然后跑 pipeline 测试循环（见 README/对话）。
# ============================================================
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DE="${VOLC_DE_BENCH_ROOT:?请先 export VOLC_DE_BENCH_ROOT}"
PY="${PYTHON:-python3}"
FIX="$DE/fixtures"; MED="$FIX/media"; RAW="$DE/raw/min_fixtures"
mkdir -p "$MED" "$RAW/audio" "$RAW/image" "$RAW/video" "$RAW/pdf" "$RAW/ad"

# 非破坏性：已存在的 manifest（多为真实数据）不重建为合成，避免覆盖真实输入。
# FORCE_MIN_FIXTURES=1 强制重建（纯 smoke 环境用）。
need() { [[ "${FORCE_MIN_FIXTURES:-0}" == "1" || ! -s "$1" ]]; }

echo "[min] 1/3 生成文本 parquet（含 HTML/链接/Email/短行/俄语/重复行，覆盖各算子分支）"
"$PY" - "$RAW/text_min.parquet" <<'PY'
import sys, pyarrow as pa, pyarrow.parquet as pq
base = [
  "<p>Hello <b>world</b></p> visit http://example.com contact a@b.com now.",
  "A normal clean English sentence about data engineering and benchmarks here.",
  "Another line with a link https://foo.bar/baz and some trailing spaces       ",
  "Машинное обучение и обработка текста на русском языке для языкового фильтра.",
  "short",
  "Duplicate paragraph used for dedup testing across the corpus. " * 3,
  "Duplicate paragraph used for dedup testing across the corpus. " * 3,
  "The quick brown fox jumps over the lazy dog repeatedly to add length. " * 5,
]
rows = base * 4  # ~32 行
pq.write_table(pa.table({"text": rows}), sys.argv[1])
print("  wrote", len(rows), "rows ->", sys.argv[1])
PY

echo "[min] 2/3 文本 parquet -> Lance+JSONL+manifest"
# text_smoke_min：结构/smoke 专用合成 fixture（anti_join/lake/dedup 用），内容已知、
# 与真实基准 fixture 解耦——结构 task 一律指向它，绝不碰真实 *_s0。
"$PY" "$REPO/scripts/data/build_real_text_dataset.py" \
  --source "$RAW/text_min.parquet" --dataset-id text_smoke_min --rows 32 --field text
# text_fineweb_edu_s0 / text_corpus_s0：真实 benchmark 也用这俩 id。这里仅在「缺失」时
# 建 32 行合成占位（供纯 smoke 环境的真实链 task 跑穿）；已存在则**跳过**，避免把已有的
# 上真实数据覆盖成合成（就是 DJ-native 误读 32 行的根因）。FORCE_MIN_FIXTURES=1 可强制重建。
for ds in text_fineweb_edu_s0 text_corpus_s0; do
  if [[ -f "$FIX/$ds.manifest.json" && "${FORCE_MIN_FIXTURES:-0}" != "1" ]]; then
    echo "[min]   skip $ds（fixture 已存在，保护真实数据；FORCE_MIN_FIXTURES=1 强制重建）"
    continue
  fi
  "$PY" "$REPO/scripts/data/build_real_text_dataset.py" \
    --source "$RAW/text_min.parquet" --dataset-id "$ds" --rows 32 --field text
done

echo "[min] 2b/3 生成 anti-join checkpoint(已处理 key 表，含 2 条 base 文本，供 X-1 增量链测试)"
"$PY" - "$FIX/text_checkpoint_keys.lance" <<'PY'
import sys, pyarrow as pa, lance
# 取 text_min.parquet 中 2 条 base 文本作为「已处理样本」；每条在主 fixture 出现 4 次，
# anti-join 后应从 32 行移除 2*4=8 行 → 输出 24 行。用 pylance 直写(解耦 daft write API)。
processed = [
    "A normal clean English sentence about data engineering and benchmarks here.",
    "short",
]
lance.write_dataset(pa.table({"text": processed}), sys.argv[1], mode="overwrite")
print("  wrote checkpoint", len(processed), "keys ->", sys.argv[1])
PY

if need "$MED/audio_manifest.jsonl" || need "$MED/video_manifest.jsonl" || need "$MED/image_manifest.jsonl"; then
echo "[min] 3/3 ffmpeg 生成极小媒体 + 建 manifest"
command -v ffmpeg >/dev/null || { echo "ffmpeg 缺失，先 bootstrap"; exit 1; }
rm -rf "$RAW/audio" "$RAW/image" "$RAW/video"   # 清旧文件，避免累积导致行数不一致
mkdir -p "$RAW/audio" "$RAW/image" "$RAW/video"
for i in 0 1; do
  ffmpeg -y -v error -f lavfi -i "sine=frequency=$((300+i*140)):duration=2" -ar 16000 -ac 1 "$RAW/audio/a$i.wav"
  ffmpeg -y -v error -f lavfi -i "testsrc=duration=2:size=320x240:rate=10" \
         -f lavfi -i "sine=frequency=440:duration=2" -pix_fmt yuv420p -shortest "$RAW/video/v$i.mp4"
done
# 两张「不同」图(testsrc 纹理 vs 纯色) + 一张 i0 的真重复 → image_dedup 应 3→2
ffmpeg -y -v error -f lavfi -i "testsrc=duration=1:size=256x256:rate=1" -frames:v 1 "$RAW/image/i0.jpg"
ffmpeg -y -v error -f lavfi -i "color=c=blue:duration=1:size=256x256:rate=1" -frames:v 1 "$RAW/image/i1.jpg"
cp -f "$RAW/image/i0.jpg" "$RAW/image/i0_dup.jpg"
"$PY" "$REPO/scripts/data/build_file_manifest_dataset.py" --kind audio --source "$RAW/audio" --manifest "$MED/audio_manifest.jsonl"
"$PY" "$REPO/scripts/data/build_file_manifest_dataset.py" --kind image --source "$RAW/image" --manifest "$MED/image_manifest.jsonl"
"$PY" "$REPO/scripts/data/build_file_manifest_dataset.py" --kind video --source "$RAW/video" --manifest "$MED/video_manifest.jsonl"
else
echo "[min] 3/3 skip 媒体合成（audio/video/image manifest 已存在，保护真实数据；FORCE_MIN_FIXTURES=1 强制）"
fi

if need "$MED/pdf_manifest.jsonl" || need "$MED/ad_manifest.jsonl"; then
echo "[min] 3b/3 生成 PDF/AD 最小占位 manifest（用于 stub pipeline 跑通）"
cat > "$RAW/pdf/min_doc.pdf" <<'EOF'
%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Count 1 /Kids [3 0 R] >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>
endobj
4 0 obj
<< /Length 44 >>
stream
BT /F1 12 Tf 20 100 Td (minimal pdf fixture) Tj ET
endstream
endobj
trailer
<< /Root 1 0 R >>
%%EOF
EOF
"$PY" "$REPO/scripts/data/build_file_manifest_dataset.py" --kind pdf --source "$RAW/pdf" --manifest "$MED/pdf_manifest.jsonl"
"$PY" - "$RAW/ad" "$MED/ad_manifest.jsonl" <<'PY'
import json
import sys
from pathlib import Path

raw = Path(sys.argv[1])
manifest = Path(sys.argv[2])
raw.mkdir(parents=True, exist_ok=True)
manifest.parent.mkdir(parents=True, exist_ok=True)
records = []
for i in range(2):
    p = raw / f"sample_{i:04d}.json"
    p.write_text(json.dumps({
        "sample_id": f"ad_{i:04d}",
        "timestamp": i,
        "camera": f"cam_{i}.jpg",
        "lidar": f"lidar_{i}.bin",
    }) + "\n", encoding="utf-8")
    records.append({
        "sample_id": f"ad_{i:08d}",
        "file_path": str(p),
        "nuscenes": [str(p)],
        "source_file": [str(p)],
        "text": "",
    })
with manifest.open("w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(records)} rows -> {manifest}")
PY
else
echo "[min] 3b/3 skip PDF/AD 合成（manifest 已存在，保护真实数据；FORCE_MIN_FIXTURES=1 强制）"
fi

echo "[min] 完成。fixtures -> $FIX"
echo "[min] 现在可跑 pipeline 测试循环验证算子。"
