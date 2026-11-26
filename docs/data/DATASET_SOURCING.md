# 数据集来源

七条启用业务的目标数据集见 [PRIMARY7_DATASETS.md](PRIMARY7_DATASETS.md)；本文列出回归夹具的数据来源。

本仓库不分发任何数据集。下表列出各 pipeline 使用的公开数据集与获取方式；使用前须阅读并遵守各数据集发布页的许可条款。

## 1. 数据集与用途

| 数据集 | 获取源 | 构建出的 fixture | 使用的 pipeline |
|---|---|---|---|
| FineWeb-Edu | Hugging Face `HuggingFaceFW/fineweb-edu`（`sample/10BT/*.parquet`） | `fixtures/text_fineweb_edu_s0.*` | `pipeline_text_fineweb_full_min`、`pipeline_text_vectorize_full_min`、`text_fineweb_edu_pipeline` |
| C4 | Hugging Face `allenai/c4`（`en/*.json.gz`） | `fixtures/text_corpus_s0.*`，及派生的 `text_corpus_dedup_s0.*`、`text_neardup_s0.*` | `text_corpus_minhash_dedup`、`pipeline_text_fineweb_minhash_lsh` |
| LAION subset | Hugging Face `Mercity/laion-subset`（parquet，含图像字节） | `fixtures/media/image_manifest.jsonl`、`fixtures/canonical/laion_subset_image.*` | `image_laion_clean_canonical`、`image_coco_audit`、`pipeline_image_full_min` |
| MS COCO 2017 | Hugging Face `phiyodr/coco2017` | 图像实体的备选来源 | 同上 |
| LibriSpeech | OpenSLR 12（`test-clean.tar.gz` 等） | `fixtures/canonical/librispeech_audio.*` | `audio_asr_prep_canonical` |
| MSR-VTT | Hugging Face `AlexZigma/msr-vtt`（`data/*.zip`） | `fixtures/canonical/msrvtt_video.*`、`fixtures/media/video_manifest.jsonl` | `video_clip_etl_canonical`、`video_scene_split_etl`、`video_vectorize_cpu`、`pipeline_video_full_min` |
| PDF 样本 | 自备的真实 PDF，或 `configs/pdf_fixture_sources.json` 中登记的候选源 | `fixtures/media/pdf_manifest.jsonl` | `pipeline_pdf_full_min` |
| nuScenes v1.0（trainval / mini）及官方 map-expansion、lidarseg 扩展包 | nuScenes 官网（需注册） | `fixtures/nusc_index.lance`、`fixtures/media/ad_manifest.jsonl`、`fixtures/nusc_tables/`、`fixtures/ad_video/` | 全部 AD pipeline |

可选数据源（默认不下载）：RedPajama-V2、FinePDFs、WenetSpeech4TTS、InternVid 元数据、`lance-format/laion-1m`。清单与下载参数见 `scripts/data/download_datasets.py`。

## 2. 许可提示

| 数据集 | 许可（以发布页为准） | 说明 |
|---|---|---|
| FineWeb-Edu、C4 | ODC-By 1.0 | — |
| LibriSpeech | CC BY 4.0 | — |
| nuScenes | CC BY-NC-SA 4.0 | 仅限非商业用途 |
| LAION subset、MS COCO、MSR-VTT | 见各发布页 | 图像与视频的版权归原作者 |
| PDF 样本 | 由提供者标注 | `fetch_pdf_fixtures.py` 要求逐文件登记许可，缺失时拒绝登记 |

## 3. 下载

### 3.1 Hugging Face 类

统一使用 `scripts/data/hf_snapshot_download.py`（基于 curl，支持断点续传与大小校验）：

```bash
export HF_ENDPOINT=https://hf-mirror.com          # 可替换为任意 HF 兼容端点
python3 scripts/data/hf_snapshot_download.py HuggingFaceFW/fineweb-edu --repo-type dataset \
  --include "sample/10BT/000_00000.parquet" --local-dir "$VOLC_DE_BENCH_ROOT/raw/fineweb_edu"
```

批量下载各数据集的基础子集：

```bash
python3 scripts/data/download_datasets.py --estimate-only     # 只估算体量
python3 scripts/data/download_datasets.py --only TXT-1,TXT-2,AUD-1,VID-2,IMG-1
```

### 3.2 直链类

LibriSpeech：

```bash
mkdir -p "$VOLC_DE_BENCH_ROOT/raw/librispeech"
curl -fL -C - --retry 5 -o "$VOLC_DE_BENCH_ROOT/raw/librispeech/test-clean.tar.gz" \
  https://www.openslr.org/resources/12/test-clean.tar.gz
sha256sum "$VOLC_DE_BENCH_ROOT/raw/librispeech/test-clean.tar.gz"
```

### 3.3 nuScenes

在官网注册后下载 v1.0-trainval（或 v1.0-mini）与 map-expansion v1.3、lidarseg v1.0，按官方方式解压到同一根目录，并设置：

```bash
export VOLC_NUSC_ROOT=/path/to/nuscenes      # 含 v1.0-trainval/ samples/ sweeps/ maps/
```

## 4. 同源要求

- 跨机器对比时，两台机器须使用同一份 fixture：在一台机器上构建，复制到另一台，并通过指纹或冻结记录校验。
- raw 目录的大小与文件数不作为同源依据；同源只按 fixture 的文件数、字节数、sha256 rollup 与分区规格判定（`scripts/validation/check_input_parity.py`、`scripts/validation/check_media_parity.py`）。
- 带冻结记录的 fixture（`configs/fixture_freeze/*.json`）只能复制，不得在另一台机器重新生成。
