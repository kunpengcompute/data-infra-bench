# 用户手册

本文说明如何运行 benchmark、如何验收产物、如何读取结果。安装见 [INSTALL_DEPLOY.md](INSTALL_DEPLOY.md)，输入准备见 [../data/REAL_DATA_BENCHMARK.md](../data/REAL_DATA_BENCHMARK.md)，扩展链见 [EXTENDED_PIPELINES.md](EXTENDED_PIPELINES.md)。术语见 [../GLOSSARY.md](../GLOSSARY.md)。

当前只启用[用例表](BENCHMARK_CASE_TABLE.md)中的七条业务，统一从 `scripts/pipelines/run_primary_pipeline.py` 启动。TXT-02 是文本主线；AD 视频是一条包含构建、rosbag 入湖和视频处理的 pipeline；Lance 向量检索也在同一张表中。仅有完整对应实现时才提供 DJ 全链对照，不强造对照关系。

典配默认 cross_arch；小规模检查显式指定 `--profile smoke --ray-num-cpus 4`。保存启动与运行时资源证据，实际 Ray 核数、执行器或线程环境不符就报错。多个单核 worker 并行不是整条单线程；内部串行步骤与未提供的外部扩展不能宣称已经消除。

## 1. 前置条件

```bash
cd <repo>
export VOLC_DE_BENCH_ROOT=/path/to/data_root
test -d "$VOLC_DE_BENCH_ROOT/fixtures" || { echo "missing fixtures"; exit 1; }
python3 scripts/pipelines/summarize_dataset_totals.py --group core_dual_engine --format table
```

所有命令在 ARM 与 x86 上相同。`run_pipeline.sh` 默认使用 conda 环境 `xarch` / `xdj`；使用其他解释器时设置 `DAFT_PY` / `DJ_PY`。

## 2. 运行单条 pipeline

```bash
python scripts/pipelines/run_primary_pipeline.py text --profile smoke --ray-num-cpus 4 --out-dir output/text
# Historical direct-engine comparison remains available where applicable:
TASK=audio_asr_prep_canonical ENGINES="daft_ray datajuicer_native" PROFILE_NAME=smoke ROUNDS=1 \
  bash scripts/pipelines/run_pipeline.sh
```

| 变量 | 含义 | 默认 |
|---|---|---|
| `TASK` | task 名（`tasks/<TASK>.json`） | 必填 |
| `ENGINES` | 空格分隔的引擎列表 | `configs/pipelines/formal_pipelines.json` 中该 task 声明的引擎 |
| `PROFILE_NAME` | 性能锁 profile（`configs/perf_lock/<name>.json`） | `smoke` |
| `ROUNDS` | 计时轮数 | 按 profile |
| `OUT_ROOT` | 结果目录 | `$VOLC_DE_BENCH_ROOT/bench-results` |
| `DAFT_PY` / `DJ_PY` | 两个引擎的解释器 | `xarch` / `xdj` 环境 |
| `FAIR_PROFILE` | 覆盖 cluster profile 的 JSON | 配置默认值 |

## 3. 分组运行

本节旧分组保留作兼容和回归，不代表当前启用的七条业务。专用视频和向量入口不要交给通用算子 runner。

```bash
GROUP=core_dual_engine PROFILE_NAME=smoke ROUNDS=1 bash scripts/pipelines/run_all_pipelines.sh
```

| 分组 | 内容 |
|---|---|
| `core_dual_engine` | 文本、图像、音频、视频四模态的双引擎核心矩阵（4 条） |
| `target_14` | 11 条 core + 1 条 framework parity + 2 条 engine best |
| `dual_engine_candidate` | 有 DJ 对照的其余 core（4 条） |
| `daft_only` | 仅 Daft 路径的 core 与非 core 任务（6 条） |
| `divergent_candidate` | `pipeline_text_fineweb_minhash_lsh` |
| `attribution_only` | 单算子归因任务（8 条 `*_bench`） |
| `legacy_media_file_manifest` | 读 file manifest 的媒体输入变体（3 条） |

分组定义以 `configs/pipelines/formal_pipelines.json` 为准。

## 4. Profile 与性能锁

| profile | 用途 | 可用于 |
|---|---|---|
| `smoke` | 验证可运行 | 功能检查 |
| `fair_e2e` | 两引擎一致的线程、缓存与 Ray 生命周期 | 当前规模下的公平对比 |
| `arch_fair` | 跨架构公平条件 | ARM / x86 对比 |
| `engine_best` | 单引擎调优 | 探索上限，不进入公平对比表 |
| `attribution` | 固定 BLAS 线程的成本归因 | 算子与阶段归因 |
| `scale` | 冻结代表性输入后的正式测量 | 正式性能结论（须满足 `configs/scale_freeze.json` 门禁） |

运行 `fair_e2e` 前：

```bash
source scripts/ops/perf_lock_preflight.sh --threads 4
export RAY_LIFECYCLE=warm CACHE_MODE=warm NUMA_POLICY=whole_machine
TASK=pipeline_text_fineweb_full_min PROFILE_NAME=fair_e2e ROUNDS=3 bash scripts/pipelines/run_pipeline.sh
```

每个结果 JSON 带 `perf_lock.status`（`pass` / `warn` / `fail`）。`fail` 的结果不得用于对比；`warn` 须在报告中说明原因。不得为使 `perf_lock` 通过而修改锁定项。

## 5. 产物正确性验收（golden）

core pipeline 的正确性由 golden 合同（`configs/golden_acceptance.json`）判定：从运行产物回读，校验 schema、行数、向量维度、父子链接、过滤效果与输入指纹。

一次性收集全部 core 的运行事实并执行 golden：

```bash
PROFILE_NAME=smoke ROUNDS=1 bash scripts/pipelines/collect_d4_facts.sh
```

结果写入 `$VOLC_DE_BENCH_ROOT/bench-results/d4_real_run_<arch>_<时间>/`，末尾 summary 列出每条 pipeline 的运行与 golden 结果。golden 失败不会中断收集，但失败的 pipeline 不得给出结论。

单条结果的验收：

```bash
PY="$(bash scripts/env/resolve_py.sh)"
$PY scripts/pipelines/emit_run_manifest.py --task <task> --result-json <结果 JSON> --out manifest.json
$PY scripts/validation/check_golden_acceptance.py --result-json manifest.json
```

扩展链与 divergent candidate 用 `--core-set deep_extension` / `--core-set divergent_candidate`，见 [EXTENDED_PIPELINES.md](EXTENDED_PIPELINES.md)。

## 6. 两层媒体链

媒体 pipeline 按两层表执行：对象层（清洗、转码、过滤）→ fanout（切片或抽帧，真实调用 ffmpeg / PyAV 产出派生文件）→ 派生层。

### 6.1 视频

```bash
$PY scripts/pipelines/run_two_layer_video.py --task tasks/video_clip_etl_canonical.json \
  --objects-lance "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance" \
  --segments-out "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video_frames.lance" \
  --spec '{"strategy":"keyframe"}'
```

比较两引擎的派生计数：

```bash
$PY scripts/pipelines/compare_fanout_engines.py --task tasks/video_clip_etl_canonical.json \
  --objects-lance "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video.lance" \
  --segments-out "$VOLC_DE_BENCH_ROOT/fixtures/canonical/msrvtt_video_frames.lance" \
  --dj-out "$VOLC_DE_BENCH_ROOT/bench-results/dj_fanout_counts.jsonl" \
  --spec '{"strategy":"keyframe"}'
```

| 切分策略 | 比较规则 |
|---|---|
| `keyframe` | 按 `parent_id → derived_count` 比较，允许 ±1：Daft/PyAV 统计 IDR 关键帧，ffmpeg `pict_type=I` 另计 open-GOP 非 IDR I 帧 |
| `fixed_count` / `uniform_fps` / `fixed_interval_ms` / `whole` | 必须完全一致 |

报告须同时给出精确比较结果与容差后的结果。

### 6.2 音频

```bash
$PY scripts/pipelines/run_two_layer_audio.py --task tasks/audio_asr_prep_canonical.json \
  --objects-lance "$VOLC_DE_BENCH_ROOT/fixtures/canonical/librispeech_audio.lance" \
  --spec '{"strategy":"fixed_interval_ms","interval_ms":1000}' \
  --segments-out "$VOLC_DE_BENCH_ROOT/fixtures/canonical/librispeech_audio_segments.lance" \
  --seg-dir "$VOLC_DE_BENCH_ROOT/bench-results/audio_segments" \
  --dj-out "$VOLC_DE_BENCH_ROOT/bench-results/audio_segments_dj.jsonl"
```

| 规定 | 说明 |
|---|---|
| 物理切片 | 两侧均按确定性切分计划真实调用 ffmpeg 产出切片文件，并校验文件存在且非空 |
| 计数 | 必须完全一致 |
| 时长 | 单独做小容差校验，不影响计数判定 |
| `--dry-run-plan` | 只做结构与计数检查，不作为正式业务链路 |
| 坏片 | 对象层逐行隔离，失败对象进入 failures 表，不中断整批 |

## 7. 结果

单次结果目录包含：

| 文件 | 内容 |
|---|---|
| `<task>@<ver>__<engine>__<uuid>.json` | 结果 JSON（schema：`schemas/perf_result.schema.json`） |
| `stdout.log` / `stderr.log` | 运行日志 |
| `perf-stat.txt` / `sampler-summary.json` | 硬件计数器与进程树资源采样（由 `scripts/capture/bench_capture.sh` 采集） |

结果 JSON 的主要字段：

| 字段 | 含义 |
|---|---|
| `status` | `ok` / `failed` |
| `metrics.elapsed_s` | 墙钟总耗时 |
| `metrics.input_rows` / `metrics.output_rows` | 输入 / 输出行数 |
| `metrics.timing_breakdown` / `operator_timings` / `api_timings` | 阶段、算子、框架 API 耗时 |
| `perf_lock.status` | 性能锁结论 |
| `resources.env` / `resources.rusage` | 环境指纹（版本、架构、线程设置）与资源用量 |
| `parallelism_shadow` | 并行度策略推荐值与实际值 |

汇总：

```bash
python3 scripts/capture/compare_engines.py --bench-summary --bench-stats --profile fair_e2e \
  "$VOLC_DE_BENCH_ROOT/bench-results"
```

汇总默认排除 `status != ok`、`perf_lock=fail` 与疑似脏点（`--include-suspicious` 显式纳入）。按声明的配对条件生成任意对比，见 [BENCHMARK_COMPARISON_MATRIX.md](BENCHMARK_COMPARISON_MATRIX.md)。

## 8. 结论边界

| 结论 | 条件 |
|---|---|
| 功能可运行 | `smoke` 通过 |
| 产物正确 | golden 通过 |
| 当前规模下的公平对比 | `fair_e2e` + 输入同源 + `perf_lock` 为 `pass` 或已说明的 `warn` + golden 通过 |
| 正式性能结论 | `scale` profile + `configs/scale_freeze.json` 门禁满足 |
| GPU / NPU / 大模型性能 | 不在 CPU benchmark 范围内 |

## 9. Task 清单

分层见 `configs/pipeline_classification.json`，清单见 [../../README.md](../../README.md)。分层之外的 task：

| 类别 | Task | 用途 |
|---|---|---|
| 单算子归因 | `*_bench`（8 条） | 单个媒体算子的两引擎对照与成本归因 |
| file manifest 变体 | `image_laion_clean`、`audio_asr_prep`、`video_clip_etl` | 对应 canonical core 的 file manifest 输入版本 |
| 规模变体 | `*_scale`（3 条） | scale 档输入 |
| 单算子任务 | `audio_ffmpeg_wrapped`、`video_ffmpeg_wrapped`、`video_resize_resolution`、`video_extract_frames`、`video_split_key_frame`、`video_split_scene` | 单个媒体算子的功能任务 |
| 结构冒烟 | `text_lake_sink_test`、`text_lake_readback_test`、`video_explode_test` | 入湖写入、回读与 explode 结构算子（`scripts/validation/run_structural_ops_validation.sh`） |
| 真实数据入口 | `text_fineweb_edu_pipeline` | FineWeb-Edu 真实数据双引擎 |
| 候选 | `pipeline_text_minhash_lsh_dedup` | Daft 原生 MinHash-LSH，见 [EXTENDED_PIPELINES.md](EXTENDED_PIPELINES.md) §6 |

## 10. 常见问题

| 现象 | 处理 |
|---|---|
| `perf_lock=fail` | 确认已 `source scripts/ops/perf_lock_preflight.sh` 并声明 `RAY_LIFECYCLE` / `CACHE_MODE` |
| DJ 文本算子输出 0 行但 `status=ok` | DJ 离线模型缺失，见 [INSTALL_DEPLOY.md](INSTALL_DEPLOY.md) §5 |
| keyframe 派生计数两引擎差 1 | 允许，见 §6.1；其余切分策略不允许 |
| 两台机器 raw 大小不同 | 不影响结论；同源只按 fixture 判定 |
| 结果里出现别的 Ray 集群 | `resources.env.foreign_ray` 记录了外来 Ray 进程；停止残留集群后重跑 |
| 失败日志 | `find "$VOLC_DE_BENCH_ROOT/bench-results" -name stderr.log \| tail` |
