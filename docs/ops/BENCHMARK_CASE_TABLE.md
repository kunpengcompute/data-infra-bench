# 当前启用 Pipeline 用例表

当前业务清单只有七条：TXT-02、图像策管、ASR 音频准备、长视频场景切分、PDF 解析向量化、AD 视频处理、Lance 向量检索。选型与功能、正式输入及性能验收是不同状态，不把代码存在写成正式验收通过。

机器可读清单：[primary_review.json](../../configs/pipelines/primary_review.json)。统一启动：[run_primary_pipeline.py](../../scripts/pipelines/run_primary_pipeline.py)。[Excel](BENCHMARK_CASE_TABLE.xlsx)从本文生成，内容不能分开维护。

## 用例总表

结果列不填功能测试耗时；运行者须保留实际版本、输入和资源指纹。

| 典配 | 模态 | 责任人 | 用例 | 配置 | 指标 | 原生测试数据（Arm 基线） | x86 测试数据 | 最终测试数据 | 优化特性 |
|---|---|---|---|---|---|---|---|---|---|
| cross_arch | 文本 | 运行者指定 | BM-TXT-02：文本近重复清洗入湖 | FineWeb-Edu；Daft UDF／官方适配＋原生 MinHash；64 维、8 band；独立 DJ 对照 | 耗时、输入／输出／失败量；按 ID 合同记录差异 | 待运行 | 待运行 | 待运行 | 逐版本登记 |
| cross_arch | 图像 | 运行者指定 | BM-IMG-01：图像策管 | WebVision 2.0；Daft＋Ray；三个模型步骤仍为约定占位 | CPU 范围耗时、图像质量与去重量 | 待运行 | 待运行 | 待运行 | 不冒充真实模型推理 |
| cross_arch | 音频 | 运行者指定 | BM-AUD-01：ASR 音频准备 | Common Voice 22.0；FFmpeg 准备与物理切片，不含 ASR 推理 | 对象准备／切片耗时、片段及失败量 | 待运行 | 待运行 | 待运行 | 逐版本登记 |
| cross_arch | 视频 | 运行者指定 | BM-VID-01：长视频场景切分 | Open-Sora-Plan；预处理、场景切分、细切及代表帧 | 分阶段耗时、片段／帧／失败量 | 待运行 | 待运行 | 待运行 | 逐版本登记 |
| cross_arch | PDF | 运行者指定 | BM-PDF-01：PDF 解析向量化 | pdfa-eng-wds 原始 PDF；解析／OCR／表格／切块／MiniLM-384→六表 | 端到端与阶段耗时、页／块／向量／失败量 | 待运行 | 待运行 | 待运行 | 逐版本登记 |
| cross_arch | AD 视频 | 运行者指定 | BM-AD-05：视频处理（含 rosbag 入湖） | nuScenes 原图＋元数据→H.265／rosbag→入湖→B1／媒体引擎→公共缩放→Ray CPU 张量 | 构建、入湖、视频处理分别计时、分别报告；当前分析只看视频处理（两路各自从冻结请求到 CPU 张量）；逐目标核对 | 待运行 | 待运行 | 待运行 | 引擎实现及 B1 外部接口另行提供 |
| R1／R2／R3 | 向量 | 运行者指定 | BM-VEC-01：Lance 向量检索 | Cohere v3，2 亿×1024 维；V0 或 V0／OPT，不强制 PCA／SVE | 构建耗时、召回、固定／动态时延、QPS、内存与缓存隔离 | 待运行 | 待运行 | 待运行 | 待测 Lance 身份独立登记 |

## 1 典配

以下是可执行资源配置，不是某台机器的采集记录。部署需满足预算，否则拒绝，不能静默降低资源后继续比较。

| 项 | Arm 主机 | x86 主机 | 配置边界 |
|---|---|---|---|
| cross_arch | 168 个独立物理核（每 NUMA 节点 42 个） | 相同预算 | 选择物理核并分布到 NUMA 节点，不等于使用整机全部核 |
| 内存 | 总预算 1344 GiB | 相同预算 | object store 600 GiB，worker 预算 744 GiB；不是单个 worker 的硬内存限制 |
| 通用软件 | Python 3.11（`xarch`、`xdj` 相同）；torch／torchcodec 为 CPU 版；基线环境见部署锁文件 | 相同依赖 | 可替换的媒体引擎与 Lance 优化版本使用独立环境 |
| 内存带宽 | `python -m runner.membw --profile cross_arch --out <文件>` 在同一组核上测本机带宽；核宽比 = GB/s ÷ 核数 | 相同方法 | 计数器单位按平台现场标定，不可用时记为不可用，不阻断运行 |
| 向量专用档 | 建索引 B：16 核／32 GiB；检索 R1：12 核／6 GiB（R2：168 核／1344 GiB、R3：12 核／96 GiB 只作对照，v1 不测量） | 相同档位 | 6 GiB 验收只能使用 R1，冒烟模式不作正式结论 |

## 2 资源与并发

策略来自 [primary_runtime.json](../../configs/pipelines/primary_runtime.json) 和 [ray_profile.json](../../configs/ray_profile.json)。保存 `launch.json`、日志、退出码、运行时资源记录及 `resource_audit.json`。`--dry-run` 只输出配置，不启动执行器。

| 控制项 | 统一入口规则 | 边界 |
|---|---|---|
| 调度 | Daft 主线统一走 Ray；向量原生 job 由 Ray 预留核预算 | Ray 调度不替换 Lance 的原生算法 |
| 分区 | 由 CPU 预算下发并受输入单元数限制，不使用旧单分区建议 | 一个输入对象不能制造多个独立对象任务 |
| actor | 多个 UDF 池共享典配总预算，PDF／视频显式接收并发参数 | actor、进程、内部库线程不是同一个计数 |
| worker 线程 | 单核 worker 的库线程预算显式为 1，通过多个 Ray worker 并行 | 不是整条 pipeline 串行；多线程 worker 需要匹配的 CPU 预留，不能擅自放大 |
| 视频阶段 | 编码任务、入湖分区、取帧分区及两路 UDF 来自同一配置；编码也交给 Ray | 原始元数据转换及汇总仍可能有串行工作 |
| 向量档位 | Ray 预留 job 核预算，实际 NUMA／cpuset／线程／内存按每个原生步骤限制 | 单请求时延和并发 QPS 分开；R1 单节点与 R2 分散布局不能互相限制 |
| 运行时检查 | CPU 数、执行器、亲和范围或线程环境漂移均报错，缺少资源证据也失败 | 配置正确不证明负载已饱和所有核，也不证明正式性能达标 |

旧调用和历史基线继续保留；新资源口径的结果不覆盖旧结果。内部固定串行步骤须如实记录，不能宣称所有算子都自动并行化。

## 3 用例信息

### 3.1 用例与入口

| 用例编号 | 业务名 | Task | 统一启动选择 | 实际入口 | 对比边界 |
|---|---|---|---|---|---|
| BM-TXT-02 | 文本近重复清洗入湖 | tasks/pipeline_text_fineweb_minhash_lsh_v1.json | text | scripts/pipelines/run_pipeline.sh／runner.run_perf_suite | DJ 单独执行；两种 MinHash 哈希族不同 |
| BM-IMG-01 | 图像策管 | tasks/pipeline_image_full_min_v2.json | image | scripts/pipelines/run_pipeline.sh／runner.run_perf_suite | 主要比较同一 Daft 基线优化前后，无完整 DJ 对照 |
| BM-AUD-01 | ASR 音频准备 | tasks/audio_asr_prep_canonical_v1.json | audio | scripts/pipelines/run_two_layer_audio.py | 不把共享准备阶段冒充两个独立引擎全链 |
| BM-VID-01 | 长视频场景切分 | tasks/video_scene_split_etl_v1.json | video | scripts/pipelines/run_two_layer_video_segments.py | Daft／FFmpeg／PyAV，无完整 DJ 对照 |
| BM-PDF-01 | PDF 文档解析向量化 | tasks/pipeline_pdf_full_min_v1.json | pdf | scripts/pipelines/run_two_layer_pdf.py | 六表深度链，无完整 DJ 对照 |
| BM-AD-05 | 视频处理（构建＋入湖＋处理） | tasks/pipeline_ad_video.json | ads | scripts/pipelines/run_ad_video.py --task tasks/pipeline_ad_video.json | 一个父级业务；媒体引擎实现与 B1 接口是外部依赖 |
| BM-VEC-01 | Lance 向量检索 | tasks/pipeline_lance_vector_search_v1.json | vector | scripts/pipelines/run_lance_vector_bench.py | V0 基线，可显式提供 OPT；历史 V1／V2 不作为必选 |

### 3.2 数据集与正式规模

目标数据与实际夹具必须分开登记。下载数据、模型与运行环境不包含在源码中。前五条的输入由 `scripts/data/primary7_datasets.py build <模态>` 按 [primary7_datasets.json](../../configs/pipelines/primary7_datasets.json) 生成；AD 视频与向量检索由各自入口准备输入。

| 用例编号 | 目标数据集与正式规模 | 当前输入／功能范围 | 未验证范围 |
|---|---|---|---|
| BM-TXT-02 | FineWeb-Edu（HuggingFaceFW/fineweb-edu）：`sample/100BT` 按路径排序前 1000 万行（约前 14 个分片） | 真实上游样本建表；冻结夹具 text_neardup_s0 保留回归 | 全语料等价、正式规模性能 |
| BM-IMG-01 | WebVision 2.0：`webvision_train_00`～`15`，800 万张 | 真实图像包建表；Binary／路径和质量指标功能 | 占位模型不算真实推理；正式规模性能 |
| BM-AUD-01 | Common Voice 22.0（fsicoli/common_voice_22_0）：137 个语种 dev 第 0 分片，每语种前 800 条（至多 10.96 万条） | 真实分片建表；FFmpeg 准备与物理切片 | 真实 NMF SNR；astats 只是代理；正式规模性能 |
| BM-VID-01 | Open-Sora-Plan v1.1.0 `pixabay_v2_tar`：`folder_01`～`03` 按样本 ID 前 2400 条 | 真实长视频建表；预处理、场景切分、细切及代表帧 | 正式规模性能 |
| BM-PDF-01 | pdfa-eng-wds（pixparse/pdfa-eng-wds）：分片 `0000`～`0038`，4.68 万份 | 真实分片建表；真实 MiniLM 需下载 | 代表性 OCR、大文档内存、正式规模性能 |
| BM-AD-05 | nuScenes 原始图片及元数据：s100，15000 个采样点 | rosbag／请求／解码／张量接口及小样本测试 | 外部媒体引擎和 B1、采样合同、目标规模；不是无扩展依赖即可运行 |
| BM-VEC-01 | CohereLabs/wikipedia-2023-11-embed-multilingual-v3：2 亿×1024 维；先以 1000 万条 Pilot 冻结分区数 | 小数据构建和查询框架；可读上游 parquet 或首尾相接的 fbin（另配 `_id` 附带文件） | 全规模与跨架构性能 |

### 3.3 判定

没有完整 DJ 对照的 pipeline 不强造 DJ 等价要求。主要比较固定的同一基线优化前后，保留输入、版本、依赖、资源及计时边界；不同实现的输出差异单独报告，不混用正确性结论与更快耗时。

AD 视频当前父级使用 v2 启动配置，内部仍保留新合同未批准的 `formal=false`。媒体引擎导入／构建记录工具属于外部扩展，不随本公开范围提供；使用前须提供经过审核的适配工具、引擎环境与冻结 B1 接口。不能把旧子阶段 golden 当作新父级正式验收。

## 4 单一视频处理入口

一次启动串联原始元数据转换、原图编码 H.265／rosbag、Lance 入湖、冻结六相机×三个时刻的 18 目标、B1／引擎两路、公共缩放与 Ray worker 张量。构建、入湖、视频处理分别计时、分别报告，不相加，不把入湖重复算入每次请求。当前分析范围只看视频处理：两路各自从冻结请求交给 Daft 到本窗口 CPU 张量物化的窗口墙钟（`timing.video_processing`），两路用同一算法统计每批 p50／p90；构建、入湖、请求生成、媒体表与 B1 容器准备照常计时，写入 `timing.other_stages`。整次运行墙钟 `run_wall_s` 包含全部各段，不作为任何一段的耗时。

```bash
python scripts/pipelines/run_primary_pipeline.py text --out-dir output/text --dry-run
python scripts/pipelines/run_primary_pipeline.py image --out-dir output/image
python scripts/pipelines/run_primary_pipeline.py audio --objects-lance "$AUDIO_OBJECTS" --out-dir output/audio
python scripts/pipelines/run_primary_pipeline.py video --objects-lance "$VIDEO_OBJECTS" --out-dir output/video
python scripts/pipelines/run_primary_pipeline.py pdf --pdf-manifest "$PDF_MANIFEST" --out-dir output/pdf

# External media integration and frozen B1 interface must be supplied first.
python scripts/pipelines/run_primary_pipeline.py ads --nusc-root "$NUSC_ROOT" \
  --tier s0 --sample-count 12 --media-python "$PY_ENGINE" \
  --media-fork-root "$ENGINE_SOURCE" --official "$B1_INTERFACE" --out-dir output/ad-video

# Prepare data, filter conditions and truth using the dedicated vector CLI first.
python scripts/pipelines/run_primary_pipeline.py vector --work-dir "$VECTOR_WORK" \
  --machine kunpeng950 --vector-python "V0=$PY_V0" --out-dir output/vector

# Same vector pipeline with a separately identified optimization build.
python scripts/pipelines/run_primary_pipeline.py vector --work-dir "$VECTOR_WORK" \
  --machine kunpeng950 --vector-python "V0=$PY_V0" --vector-python "OPT=$PY_OPT" \
  --opt-build opt.json --out-dir output/vector-opt
```

默认 cross_arch 需要满足典配；冒烟运行显式选择 `--profile smoke --ray-num-cpus 4`。所有输出目录必须新建，不能覆盖旧结果。向量专用 CLI 的 `--baseline-only` 与 `--opt-build` 互斥；不带这两个开关仍保留历史矩阵。

细节见[安装手册](INSTALL_DEPLOY.md)、[执行方式](NATIVE_EXECUTION.md)、[扩展链](EXTENDED_PIPELINES.md)和[候选命令](CORE_CANDIDATES.md)。

## 5 历史组件

| 历史任务／编号 | 当前处理 | 历史代码／结果 |
|---|---|---|
| BM-TXT-01／pipeline_text_fineweb_full_min | 不在当前七条，文本主线是 TXT-02 | 保留，基线不自动迁移 |
| BM-AD-01／pipeline_ad_hardcase_nuscenes | 难例研究，不是当前视频处理主用例 | 保留回归 |
| BM-AD-02／pipeline_ad_video_rosbag_ingest | 并入 BM-AD-05 入湖阶段 | 内部组件与排错保留 |
| BM-AD-03／pipeline_ad_video_gop_dataloader | 并入 BM-AD-05 视频处理阶段 | 内部组件与排错保留 |
| BM-AD-04／pipeline_ad_hardcase_video | 不在当前七条 | 保留历史覆盖 |
| formal_pipelines.json 的旧 4／14 任务组 | 兼容／回归组，不代表当前业务选型 | 不自动修改旧调用 |

## 6 表格维护

本文是 Excel 的内容源，修改后运行 `python scripts/ops/build_benchmark_case_table.py`，用 `--check` 核验逐字节一致。范围还须与 `primary_review.json` 的七个 case ID 一致；不要只改一份表或因代码存在就填写正式性能。
