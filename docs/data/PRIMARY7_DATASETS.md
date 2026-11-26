# 七条启用业务的数据集接入手册

> 适用范围：`configs/pipelines/primary_review.json` 登记的七条启用业务。
> 目标数据集与正式规模以 [用例表](../ops/BENCHMARK_CASE_TABLE.md) 3.2 节为准。
> 七条业务的输入按本文准备；[DATASET_SOURCING.md](DATASET_SOURCING.md) 与 [REAL_DATA_BENCHMARK.md](REAL_DATA_BENCHMARK.md) 记录回归夹具的数据来源与构建方法。

## §1 固定合同

七条的输入由一份合同和一个工具固定，不再按人手步骤临时拼装：

| 项 | 位置 | 作用 |
|---|---|---|
| 数据集合同 | `configs/pipelines/primary7_datasets.json` | 规定每条的上游来源、原始目录结构、解包规则、保留与排除的扩展名、样本 ID 规则、固定输出路径和读取它的任务版本 |
| 构建工具 | `scripts/data/primary7_datasets.py`（逻辑在 `runner/primary7_datasets.py`） | `plan`：打印合同；`download`：下载上游文件；`build`：解包并写出固定输入和建表记录；`check`：核对输出与建表记录 |
| 任务版本 | 见 §2 "任务"列 | 读合同规定的固定路径；旧版本保留在 `primary_review.json` 的 `previous_tasks` |

合同中的格式已用五个数据集的真实上游样本核对过。规则如下，**不得**在运行时变更：

1. **原始文件按上游目录结构存放。** 放在 `$VOLC_DE_BENCH_ROOT/<raw_dir>/` 下，目录与文件名与上游发布一致，工具按合同中的通配规则查找。
2. **解包只保留规定扩展名。** 规定排除的扩展名逐类计数；其他扩展名另行计数。解包可重复执行：已解包且大小未变的归档直接复用记录。
3. **样本 ID 取自上游文件名，不按枚举顺序编号。** 新增分片不会改变已有样本的 ID。ID 重复时构建失败；只有 Common Voice 按合同规则去重（§3.3）。
4. **每个输出都有建表记录**（`*.build.json`）。记录归档清单、成员数、保留数、排除数、行数、字节数和 sha256 汇总值；不同主机比对建表记录，一致才算同源。
5. **压缩包由工具解包。** 现有业务代码按文件路径逐个打开媒体文件，不读 tar 包内成员。

## §2 总表

| 用例 | 目标数据集 | 原始目录（相对数据根） | 固定输出 | 任务 | 统一入口 |
|---|---|---|---|---|---|
| BM-TXT-02 | FineWeb-Edu（`HuggingFaceFW/fineweb-edu`） | `raw/fineweb_edu/**/*.parquet` | `fixtures/primary7/text_fineweb_edu.lance` | `tasks/pipeline_text_fineweb_minhash_lsh_v1.json` | `text` |
| BM-IMG-01 | WebVision 2.0 | `raw/webvision2/webvision_train_*.tar` | `fixtures/primary7/webvision2_image.lance` | `tasks/pipeline_image_full_min_v2.json` | `image` |
| BM-AUD-01 | Common Voice 22.0（`fsicoli/common_voice_22_0`） | `raw/common_voice_22_0/audio/<语种>/<子集>/*.tar` | `fixtures/primary7/common_voice_22_0_audio.lance` | `tasks/audio_asr_prep_canonical_v1.json` | `audio` |
| BM-VID-01 | Open-Sora-Plan v1.1.0 `pixabay_v2_tar` | `raw/open_sora_plan/pixabay_v2_tar/folder_*.tar.gz` | `fixtures/primary7/open_sora_plan_pixabay_video.lance` | `tasks/video_scene_split_etl_v1.json` | `video` |
| BM-PDF-01 | `pixparse/pdfa-eng-wds` | `raw/pdfa_eng_wds/pdfa-eng-train-*.tar` | `fixtures/primary7/pdfa_eng_pdf_manifest.jsonl` | `tasks/pipeline_pdf_full_min_v1.json` | `pdf` |
| BM-AD-05 | nuScenes | 按 [扩展链手册](../ops/EXTENDED_PIPELINES.md) | 由父入口构建 | `tasks/pipeline_ad_video.json` | `ads --nusc-root …` |
| BM-VEC-01 | Cohere v3，2 亿 × 1024 | 按 [扩展链手册](../ops/EXTENDED_PIPELINES.md) | 向量检索工作目录 | `tasks/pipeline_lance_vector_search_v1.json` | `vector --work-dir …` |

前五条的统一入口不需要再传输入路径：任务已固定读取上表的输出。`--objects-lance`、`--pdf-manifest` 仍可用于诊断，不用于正式对比。

## §3 操作步骤

### §3.1 公共变量

```bash
export VOLC_DE_BENCH_ROOT=<数据根>            # 须在数据盘上，不得放 tmpfs
export PY=<xarch 环境的 python>
export LD_LIBRARY_PATH=$(dirname $(dirname $PY))/lib
export PATH=$(dirname $PY):$PATH              # 统一入口不激活环境；PDF 的 tesseract、pdftoppm 须在 PATH 中
T="$PY scripts/data/primary7_datasets.py"
$T plan                                        # 打印七条的来源、原始目录与固定输出
```

### §3.2 下载

benchmark 主机无法访问上游时，在可联网的机器上执行下载，再把整个 `raw/<数据集>/` 目录按原结构传到 benchmark 主机的数据盘。

```bash
$T download pdf --list                                   # 只列上游文件
$T download pdf --only pdfa-eng-train-0000.tar           # 下载指定文件；不加 --only 则按合同全部下载
$T download text --only "sample/10BT/000_00000.parquet"
$T download audio --only "audio/ab/*/*.tar" --only "transcript/ab/*.tsv"
$T download video --only "pixabay_v2_tar/folder_01.tar.gz"
$T download image --only webvision_train_00.tar          # WebVision 官方站点直链，须遵守其条款：图片不得再分发
```

HF 下载经 `scripts/data/hf_snapshot_download.py`，WebVision 经 `curl` 断点续传，两者都校验 TLS 证书。

### §3.3 构建与核对

```bash
$T build text                    # 流式读取 parquet，写 text、source_doc_id、fineweb_id
$T build image --workers 16      # 解包 + 并行 sha256 + 写 canonical Lance、DJ 镜像与 sidecar
$T build audio --workers 16
$T build video --workers 16
$T build pdf   --workers 16      # 只解出 .pdf，写深度入口读取的清单
for n in text image audio video pdf; do $T check $n; done
```

`--limit N` 只保留按样本 ID 排序的前 N 条（文本为前 N 行）；`--per-split-limit N` 在每个 split 内各取前 N 条；`--only` 只处理指定的归档或分片。`--scale` 按合同中的正式选取一次性套用这些选取。

各条的固定规则：

| 用例 | 保留 | 排除并计数 | 样本 ID | 其他 |
|---|---|---|---|---|
| TXT-02 | `text`、`id` 两列 | — | `source_doc_id` = 按分片路径排序、文件内行序的 0 起序号；`fineweb_id` 保留上游 `id` | 同时写 DJ 镜像 `text_fineweb_edu.jsonl` 与指纹 sidecar，一次流式读取完成 |
| IMG-01 | `.jpg`、`.jpeg`、`.png` | `.gif`（OpenCV 不能解码） | `webvision2:<包内路径去扩展名>` | split 为 `train` |
| AUD-01 | `.mp3` | — | `common_voice_22_0:<条目文件名去扩展名>` | split 为 `<语种>/<子集>`；只取 `audio/<语种>/<子集>/*.tar`，顶层的 `audio/<语种>.tar` 不计；`validated` 与 train/dev/test 重叠，按 train、dev、test、validated、other、invalidated 的优先级保留一份，重复数写入记录 |
| VID-01 | `.mp4` | — | `open_sora_plan_pixabay:<包内路径去扩展名>` | 本链路不读 `anno_jsons` 字幕标注 |
| PDF-01 | `.pdf` | `.json`、`.ocr`、`.tif`（发布方的 OCR 与图像） | `<分片名>/<WebDataset 键>` | 清单中 `file_path` 相对数据根，`source_id` 与 `sample_id` 相同 |

### §3.4 运行

```bash
$PY scripts/pipelines/run_primary_pipeline.py text  --out-dir <输出>
$PY scripts/pipelines/run_primary_pipeline.py image --out-dir <输出>
$PY scripts/pipelines/run_primary_pipeline.py audio --out-dir <输出>
$PY scripts/pipelines/run_primary_pipeline.py video --out-dir <输出>
$PY scripts/pipelines/run_primary_pipeline.py pdf   --out-dir <输出>
```

TXT-02 v1 读自然语料，没有按 ID 的期望结果。按 ID 的正确性核对，用同一份语料派生近重复夹具后执行：

```bash
$PY scripts/data/build_text_neardup_fixture.py --source "$VOLC_DE_BENCH_ROOT/fixtures/primary7/text_fineweb_edu.lance" \
  --out "$VOLC_DE_BENCH_ROOT/fixtures/primary7/text_neardup_fineweb_edu.lance"
```

## §4 已知限制

| # | 限制 | 处理方向 |
|---|---|---|
| L1 | PDF、音频、视频的对象层与派生层结果在主进程汇总；PDF 入口默认一批处理全部文档 | 正式规模前先做内存实测；PDF 入口有候选参数 `--document-batch-size`，统一入口未接 |
| L2 | `scripts/data/download_user_selected_datasets.sh` 仍按旧选型下载 | 七条一律用 `primary7_datasets.py download` |
| L3 | WebVision 的标签与 Google／Flickr 元数据（`info.tar` 约 2.4 GB 等）不是本链路输入，未纳入合同 | 需要标签时另行扩展合同 |
