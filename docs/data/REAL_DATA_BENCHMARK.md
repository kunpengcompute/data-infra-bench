# 构建输入 fixture

七条启用业务的输入按 [PRIMARY7_DATASETS.md](PRIMARY7_DATASETS.md) 准备；本文给出回归夹具的构建命令。数据集来源与许可见 [DATASET_SOURCING.md](DATASET_SOURCING.md)。

## 1. 约定

| 项 | 规定 |
|---|---|
| 数据根 | `$VOLC_DE_BENCH_ROOT`；raw 数据放 `raw/`，fixture 写入 `fixtures/` |
| 解释器 | 以下命令均在 `xarch` 环境执行（`PY="$(bash scripts/env/resolve_py.sh)"`） |
| 同源 | fixture 在一台机器上构建，复制到其他机器；不得在每台机器上各自重建后直接对比 |
| 指纹 | 读 Lance 的 pipeline 由 golden 校验 `input_fingerprint`；构建后执行 `scripts/data/build_input_fingerprint_sidecar.py --input <fixture>` |
| 冻结 | 有冻结记录（`configs/fixture_freeze/*.json`）的 fixture 按 [../ops/EXTENDED_PIPELINES.md](../ops/EXTENDED_PIPELINES.md) §3 冻结与核对 |

```bash
export VOLC_DE_BENCH_ROOT=/path/to/data_root
PY="$(bash scripts/env/resolve_py.sh)"
```

## 2. 文本

| fixture | 使用的 pipeline | 构建 |
|---|---|---|
| `text_fineweb_edu_s0` | `pipeline_text_fineweb_full_min`、`pipeline_text_vectorize_full_min` | §2.1 |
| `text_corpus_s0` | 下列派生 fixture 的源 | §2.2 |
| `text_corpus_dedup_s0` | `text_corpus_minhash_dedup` | §2.3 |
| `text_neardup_s0` | `pipeline_text_fineweb_minhash_lsh` | [../ops/EXTENDED_PIPELINES.md](../ops/EXTENDED_PIPELINES.md) §3 |
| `pipeline_b/documents.parquet` | `pipeline_text_minhash_lsh_dedup` | §2.4 |
| `text_smoke_min` | `text_anti_join_test` 与结构冒烟 | §8 |

### 2.1 FineWeb-Edu

```bash
$PY scripts/data/hf_snapshot_download.py HuggingFaceFW/fineweb-edu --repo-type dataset \
  --include "sample/10BT/000_00000.parquet" --local-dir "$VOLC_DE_BENCH_ROOT/raw/fineweb_edu"
$PY scripts/data/build_real_text_dataset.py --source "$VOLC_DE_BENCH_ROOT/raw/fineweb_edu/sample/10BT" \
  --dataset-id text_fineweb_edu_s0 --rows 1000
$PY scripts/data/build_input_fingerprint_sidecar.py --input "$VOLC_DE_BENCH_ROOT/fixtures/text_fineweb_edu_s0.lance"
```

`--rows` 决定规模；同一次对比中各机器须使用同一份 fixture。

### 2.2 C4 语料

```bash
$PY scripts/data/hf_snapshot_download.py allenai/c4 --repo-type dataset \
  --include "en/c4-train.00000-of-01024.json.gz" --local-dir "$VOLC_DE_BENCH_ROOT/raw/c4"
$PY scripts/data/build_real_text_dataset.py --source "$VOLC_DE_BENCH_ROOT/raw/c4/en" \
  --dataset-id text_corpus_s0 --rows 100000
```

### 2.3 精确重复去重 fixture

从 `text_corpus_s0` 取前 2000 行，并把其中 50 篇真实文档各复制一份，使去重结果确定（保留 1950 行，剔除 50 行）：

```bash
$PY scripts/data/build_dedup_fixture.py --source "$VOLC_DE_BENCH_ROOT/fixtures/text_corpus_s0.lance" \
  --out "$VOLC_DE_BENCH_ROOT/fixtures/text_corpus_dedup_s0.lance"
$PY scripts/data/build_input_fingerprint_sidecar.py --input "$VOLC_DE_BENCH_ROOT/fixtures/text_corpus_dedup_s0.lance"
```

### 2.4 Pipeline B 输入

```bash
$PY scripts/data/build_pipeline_b_fixture.py --source fixtures/text_fineweb_edu_s0.lance --output-dir fixtures/pipeline_b
```

## 3. 图像

1. 从 raw 数据中抽取可解码的真实图像并写出 file manifest。`--raw` 下的子目录可以是 `laion_subset/`、`coco2017/` 或 `laion1m_lance/`，脚本按优先级探测：

   ```bash
   $PY scripts/data/download_datasets.py --only IMG-1
   $PY scripts/data/extract_image_entities.py --raw "$VOLC_DE_BENCH_ROOT/raw" \
     --out-dir "$VOLC_DE_BENCH_ROOT/fixtures/media/images" \
     --manifest "$VOLC_DE_BENCH_ROOT/fixtures/media/image_manifest.jsonl" --limit 200
   ```

2. 由 manifest 构建 canonical Lance 与 DJ mirror：

   ```bash
   $PY scripts/data/build_media_lance.py --kind image \
     --from-manifest "$VOLC_DE_BENCH_ROOT/fixtures/media/image_manifest.jsonl" \
     --fixture-root "$VOLC_DE_BENCH_ROOT" --source-dataset laion_subset \
     --out-dir "$VOLC_DE_BENCH_ROOT/fixtures/canonical" --verify
   ```

产物：`fixtures/canonical/laion_subset_image.{lance,mirror.jsonl,mirror.meta.json}`。加 `--blob` 时图像字节写入 Lance。

## 4. 音频

```bash
$PY scripts/data/download_datasets.py --only AUD-1
tar -xzf "$VOLC_DE_BENCH_ROOT/raw/librispeech/test-clean.tar.gz" -C "$VOLC_DE_BENCH_ROOT/raw/librispeech"
$PY scripts/data/build_media_lance.py --kind audio \
  --source "$VOLC_DE_BENCH_ROOT/raw/librispeech/LibriSpeech/test-clean" \
  --fixture-root "$VOLC_DE_BENCH_ROOT" --source-dataset librispeech \
  --out-dir "$VOLC_DE_BENCH_ROOT/fixtures/canonical" --verify
```

产物：`fixtures/canonical/librispeech_audio.*`。

## 5. 视频

```bash
$PY scripts/data/download_datasets.py --only VID-2
mkdir -p "$VOLC_DE_BENCH_ROOT/raw/msrvtt/videos"
unzip -q "$VOLC_DE_BENCH_ROOT/raw/msrvtt/data/test_videos.zip" -d "$VOLC_DE_BENCH_ROOT/raw/msrvtt/videos"
$PY scripts/data/build_media_lance.py --kind video --source "$VOLC_DE_BENCH_ROOT/raw/msrvtt/videos" \
  --fixture-root "$VOLC_DE_BENCH_ROOT" --source-dataset msrvtt \
  --out-dir "$VOLC_DE_BENCH_ROOT/fixtures/canonical" --verify
```

产物：`fixtures/canonical/msrvtt_video.*`。

### 5.1 file manifest 变体

读 `fixtures/media/*_manifest.jsonl` 的 task（`file_manifest` 输入变体、`*_bench` 算子任务、`pipeline_video_full_min` 等）由下列命令生成带内容指纹的 manifest：

```bash
SRC_image="$VOLC_DE_BENCH_ROOT/fixtures/media/images" \
SRC_audio="$VOLC_DE_BENCH_ROOT/raw/librispeech/LibriSpeech/test-clean" \
SRC_video="$VOLC_DE_BENCH_ROOT/raw/msrvtt/videos" \
KINDS="image audio video" LIMIT=50 bash scripts/data/materialize_media_manifests.sh
```

两台机器的 manifest 是否同源，用 `scripts/validation/check_media_parity.py` 核对。

## 6. PDF

1. 准备真实 PDF 目录与许可映射（`{文件名: 许可}` 的 JSON），登记并判类（文本层 / 扫描件 / 表格）：

   ```bash
   $PY scripts/data/fetch_pdf_fixtures.py --from-dir /path/to/pdfs --license-map /path/to/licenses.json \
     --dest "$VOLC_DE_BENCH_ROOT/fixtures/media/pdf"
   ```

2. 生成 pipeline 读取的 manifest：

   ```bash
   $PY scripts/data/build_file_manifest_dataset.py --kind pdf --source "$VOLC_DE_BENCH_ROOT/fixtures/media/pdf" \
     --manifest "$VOLC_DE_BENCH_ROOT/fixtures/media/pdf_manifest.jsonl"
   ```

OCR 需要 `poppler-utils` 与 `tesseract`；依赖检查：`bash scripts/data/setup_real_pdf.sh`。

## 7. 自动驾驶（nuScenes）

设置 `VOLC_NUSC_ROOT` 后执行（下载与解压见 [DATASET_SOURCING.md](DATASET_SOURCING.md) §3.3）：

| 产物 | 命令 | 使用的 pipeline |
|---|---|---|
| `fixtures/nusc_index.lance` | `$PY scripts/data/build_nusc_index_lance.py --nusc-root "$VOLC_NUSC_ROOT"` | `pipeline_ad_nuscenes_min`、`pipeline_ad_nuscenes_deep` |
| `fixtures/media/ad_manifest.jsonl` | `$PY scripts/data/build_ad_manifest.py --nusc-root "$VOLC_NUSC_ROOT" --n 500` | 同上 |
| `fixtures/nusc_tables/<version>/` | `$PY scripts/data/build_nusc_tables_lance.py --nusc-root "$VOLC_NUSC_ROOT"` | `pipeline_ad_hardcase_nuscenes`、AD 视频两条 pipeline |
| `fixtures/ad_video/<tier>/` | 见 [../ops/EXTENDED_PIPELINES.md](../ops/EXTENDED_PIPELINES.md) §2.2 | AD 视频两条 pipeline |

`build_ad_manifest.py` 产出的每行都须对齐到真实传感器文件（`index_status=indexed`）；未对齐的行表示 nuScenes 文件不完整。

## 8. 冒烟 fixture

`build_min_fixtures.sh` 为每个模态生成极小的输入（含 `text_smoke_min`），仅用于验证链路能运行；已存在的 fixture 不会被覆盖：

```bash
bash scripts/data/build_min_fixtures.sh
```

冒烟 fixture 的运行结果不得用于性能或正确性结论。

## 9. 规模检查

```bash
$PY scripts/pipelines/summarize_raw_inventory.py --format table                          # raw 下载量
$PY scripts/pipelines/summarize_dataset_totals.py --group core_dual_engine --format table # task 实际消费量
```

两者口径不同：性能结论只依据 fixture（实际消费量），不依据 raw 下载量。
