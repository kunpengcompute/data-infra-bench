# 扩展链运行手册

本文说明 core 之外的扩展链如何准备输入、运行与验收。通用安装与运行方式见 [INSTALL_DEPLOY.md](INSTALL_DEPLOY.md)、[USER_MANUAL.md](USER_MANUAL.md)。

当前业务选型以[七条用例表](BENCHMARK_CASE_TABLE.md)为准。视频处理的当前父入口是 `run_ad_video.py --task tasks/pipeline_ad_video.json`，优先由 `run_primary_pipeline.py ads` 统一分发典配资源；下面入湖和 dataloader 是同一业务的内部阶段／历史排错方式，不是两条主用例。

媒体引擎实现、媒体导入／构建记录工具及冻结 B1 接口属于外部集成，不包含在本公开范围内。完整两路启动前须提供这些经审核的依赖；不能因为本仓库有父级编排代码就宣称无扩展即可运行。旧 B2/E 脚本复跑需要显式 `AD_VIDEO_LEGACY=1`，不替代新父级合同。

| Pipeline | 分层 | 入口 | 本文章节 |
|---|---|---|---|
| `pipeline_ad_video_rosbag_ingest` | deep_extension | `scripts/pipelines/run_ad_video_ingest.py` | §2 |
| `pipeline_ad_video_gop_dataloader` | deep_extension | `scripts/pipelines/run_ad_video_gop_dataloader.py` | §2 |
| `pipeline_text_fineweb_minhash_lsh` | divergent_candidate | `scripts/pipelines/run_pipeline.sh` | §3 |
| `pipeline_ad_hardcase_nuscenes` | deep_extension | `scripts/pipelines/run_ad_hardcase.py` | §4 |
| `pipeline_ad_nuscenes_deep` | deep_extension | `scripts/pipelines/run_two_layer_ad.py` | §5 |
| `pipeline_text_minhash_lsh_dedup` | 未分层（候选） | `scripts/pipelines/run_pipeline.sh` | §6 |

所有命令在 `xarch` 环境执行：

```bash
export VOLC_DE_BENCH_ROOT=/path/to/data_root
export VOLC_NUSC_ROOT=/path/to/nuscenes          # AD pipeline 需要
PY="$(bash scripts/env/resolve_py.sh)"
OUT="$VOLC_DE_BENCH_ROOT/bench-results/extended_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$OUT"
```

## 1. 通用规则

| 规则 | 说明 |
|---|---|
| 正确性先于计时 | golden 通过后，计时结果才可使用 |
| 冻结输入 | 带冻结值的输入在每次运行前按 sha 复核，不符即拒绝运行 |
| 跨机器 | 输入只在一台机器上生成，复制到其他机器；不得在其他机器上重新生成 |
| 失败处理 | golden 失败时不得重跑凑通过；保留结果 JSON 与日志排查 |
| 性能结论 | 正式性能结论受 `configs/scale_freeze.json` 门禁约束 |

## 2. AD 视频取帧

两个任务组成一条链：入湖（A–E）把 rosbag 中的 H.265 码流写成帧索引与码流 catalog；dataloader（F–I）按训练批请求读取、解码并组装 CPU 张量。

### 2.1 依赖

- `xarch` 环境（含 `rosbags`、PyAV）。
- 生成 bag 的机器需要带 `libx265` 的 ffmpeg，以及 nuScenes 相机 sweeps。

### 2.2 输入准备（计时窗口外，一次性）

1. nuScenes 元数据表（与 §4 共用）：

   ```bash
   $PY scripts/data/build_nusc_tables_lance.py --nusc-root "$VOLC_NUSC_ROOT"
   ```

2. 由 nuScenes 相机帧重编码并打包 rosbag：

   ```bash
   $PY scripts/data/build_nusc_h265_rosbag.py --tables-dir "$VOLC_DE_BENCH_ROOT/fixtures/nusc_tables/v1.0-mini" \
     --nusc-root "$VOLC_NUSC_ROOT" --tier s0 --workers 8
   ```

   产物位于 `$VOLC_DE_BENCH_ROOT/fixtures/ad_video/<tier>/`：

   | 文件 | 内容 |
   |---|---|
   | `bags/<scene>.bag` | ROS1 bag，每路相机一个 topic `/<CAM>/h265`，消息类型 `foxglove_msgs/CompressedVideo`，一条消息一帧 |
   | `streams/<scene>/<CAM>.hevc` | 编码器原始输出，入湖门禁用它逐字节核对重组码流 |
   | `bag_manifest.json` | bag 与码流的字节数、sha256、编码参数与工具版本 |

3. 冻结：编码器在不同架构上不保证产出相同字节，bag 须冻结后复制使用。核对现有 bag 并把 rollup 写入 `configs/ad_video_tiers.json`：

   ```bash
   $PY scripts/data/build_nusc_h265_rosbag.py --tables-dir "$VOLC_DE_BENCH_ROOT/fixtures/nusc_tables/v1.0-mini" \
     --tier s0 --freeze-existing
   ```

   复制到其他机器时须复制整个 `<tier>/` 目录，放到相同的相对位置。

| 档 | 范围 | 参考规模 |
|---|---|---|
| s0 | scene-0061，6 路相机 | 1 个 bag，1318 帧 |
| s10 | v1.0-mini 全部 10 个 scene | 10 个 bag，60 条流，14008 帧 |
| s100 / all | 与 `configs/ad_hardcase_scene_tiers.json` 同名分档 | 需要 trainval 相机 sweeps |

### 2.3 入湖

```bash
$PY scripts/pipelines/run_ad_video_ingest.py --tier s0 --use-ray --ray-num-cpus 32 \
  --out-dir "$OUT/ingest_s0" --metrics-json "$OUT/ingest_s0_metrics.json" --result-json "$OUT/ingest_s0_result.json"
$PY scripts/validation/check_golden_acceptance.py --core-set deep_extension \
  --pipeline-id pipeline_ad_video_rosbag_ingest --result-json "$OUT/ingest_s0_result.json"
```

- 不加 `--use-ray` 时使用单机 native runner；两种 runner 的产物逐列一致。
- 入湖门禁任一不通过时退出码为 1，产物保留。
- `formal=true` 的条件：bag rollup 已冻结、按 sha 复核通过、门禁全部通过、零失败帧。
- 产物：`ad_video_frames.lance`（帧索引）、`ad_video_streams.lance`（码流 catalog，`stream_key` 为相对路径，含 sha 与字节数）、`ad_video_failures.lance`。
- 入湖输出目录是 dataloader 的输入，可整体复制到其他机器或其他路径；冻结指纹不含机器路径。
- Lance 7.0 的外部 blob 只接受本机绝对 URI，因此入湖产物不含 blob 列；dataloader 每次运行在计时外按 `stream_root/stream_key` 建本机绑定表。

入湖门禁：

| 门禁 / 报错 | 含义 | 处理 |
|---|---|---|
| `bag 复核失败` | bag 缺失、字节数或 sha 不符 | 重新复制整个 `<tier>/` 目录 |
| `已冻结 bag rollup=…` | 当前 bag 不是冻结的那一批 | 从生成机器复制，不得重新生成 |
| `conservation` | bag 消息数 ≠ 帧数 + 失败数 | 查看 metrics 的 summary 与 failures 表 |
| `stream_bytes_match_encoder` | 重组码流与编码器原始输出不一致 | 确认 `streams/*.hevc` 随 bag 一并复制 |
| `codec_config` | 帧的参数集指纹为空或与流不一致 | 码流中途更换 SPS/PPS 或 NAL 解析出错 |
| `offsets_contiguous` / `gop_structure` | 帧 offset 不连续，或 GOP 不是 1 个 IDR + 4 个 P | 编码参数须为 5 帧封闭 GOP |
| `stream_status_consistent` | 被拒收的流仍在帧表，或正常流不完整 | 查看 failures 表的 `failure_scope` |
| `keyframe_count` | 带 `sample_token` 的帧数 ≠ sample 数 × 相机数 | 元数据表与 bag 的 scene 范围不一致，或有流被拒收 |

失败码：坏帧记 `unmatched_sample_data` / `duplicate_frame` / `bad_nal` / `open_gop` / `missing_param_sets`（scope=frame）；流级问题记 `bad_gop_structure` / `param_set_change`；同一条流中其余正常帧记 `stream_rejected`（scope=stream）。正式验收要求零失败帧。

`clip_id` 与 `camera_id` 须满足 `[A-Za-z0-9_.-]`、以字母或数字开头、不超过 128 字符；不合规时在写出任何文件之前报错。

### 2.4 Dataloader

```bash
INGEST="$OUT/ingest_s10"
# native 基线
$PY scripts/pipelines/run_ad_video_gop_dataloader.py \
  --frames-uri "$INGEST/ad_video_frames.lance" --streams-uri "$INGEST/ad_video_streams.lance" \
  --ingest-result "$OUT/ingest_s10_result.json" \
  --shape r1 --paths b1,b2 --batch-limit 0 --batch-stride 8 --rounds 2 \
  --out-dir "$OUT/dl_s10_native" --metrics-json "$OUT/dl_s10_native_metrics.json" \
  --result-json "$OUT/dl_s10_native_result.json"
# Ray：复用 native 的请求清单，两边逐目标可比
$PY scripts/pipelines/run_ad_video_gop_dataloader.py \
  --frames-uri "$INGEST/ad_video_frames.lance" --streams-uri "$INGEST/ad_video_streams.lance" \
  --ingest-result "$OUT/ingest_s10_result.json" \
  --request-file "$OUT/dl_s10_native/ad_video_requests.jsonl" --rounds 2 \
  --use-ray --ray-num-cpus 16 --partitions 4 --udf-concurrency 4 \
  --out-dir "$OUT/dl_s10_ray" --metrics-json "$OUT/dl_s10_ray_metrics.json" \
  --result-json "$OUT/dl_s10_ray_result.json"
# 独立 oracle 复核 + 两种 runner 逐目标对拍 + golden
$PY scripts/validation/check_ad_video_oracle.py --result-json "$OUT/dl_s10_native_result.json" \
  --compare-result-json "$OUT/dl_s10_ray_result.json" --out-json "$OUT/oracle_s10.json"
$PY scripts/validation/check_golden_acceptance.py --core-set deep_extension \
  --pipeline-id pipeline_ad_video_gop_dataloader --result-json "$OUT/dl_s10_native_result.json"
```

| 要素 | 规定 |
|---|---|
| 输入 | 必须使用同一次入湖的 `--result-json`；运行前在计时外重算 frames/streams 表内容与每个 `stream.bin` 的 sha256，不符即拒绝 |
| 跨机器 | 复制整个入湖目录与入湖 result JSON；`stream.bin` 不在默认位置时用 `--stream-root` 指定 |
| 请求清单 | `--shape r1\|r2s` 在计时外生成，写入 `ad_video_requests.jsonl`；复跑、换 runner 时一律用 `--request-file` |
| B1 | 每个目标一行，单独读取 `[GOP 起点, 目标帧结尾)` 并解码，不去重 |
| B2 | 每个 `(batch_id, stream_id)` 一行；同一 GOP 只解码一次，首尾相接的 GOP 合并为一次读取；不同 batch 不合并 |
| I | driver 进程用 NumPy 按请求顺序组装 uint8 RGB24 张量，形状 `[history, camera, H, W, 3]` |
| 计时边界 | 从冻结请求清单交给 Daft 开始，到本窗口张量全部物化结束；oracle、sha、落盘、golden 均在停表后 |
| oracle | `runner/ad_video_oracle.py` 不复用 dataloader 的读取、规划与解码函数；从第 0 帧顺序解码到结尾，逐目标比对 RGB sha |

执行配置（全部写入 `run_result.exec_config`，跨轮、跨机器比较时须一致）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--use-ray` / `--ray-num-cpus` | native | Ray 以 `address="local"` 启动本机集群 |
| `--partitions` | 1 | Ray 下 B1 目标行 / B2 组行的分区数 |
| `--udf-concurrency` | 1 | 解码 UDF 实例数；Daft 0.7.2 传入 `max_concurrency` 即改用子进程池，因此取 1 时不传 |
| `--udf-use-process` | 关 | 强制进程隔离 |
| `--udf-batch-size` | 64 | 每次 UDF 调用的行数 |
| `--decode-threads` | 1 | libavcodec 线程数；PyAV 默认自动多线程，基线固定为 1 |
| `--batches-per-query` | 1 | 每个计时窗口（一次 Daft 查询）包含的 batch 数 |
| `--rounds` / `--warmup` | 1 / 0 | 正式采集为 1 轮预热 + 5 轮 |

计时口径 `udf_lifecycle=per_query_window_cold`：每个查询窗口重新构造解码 UDF，窗口耗时包含冷启动，记作 `cold_e2e`。常驻 worker 的稳态吞吐是另一口径，两者不得混算或互报加速比。

Dataloader 门禁（golden 要求全部存在且为真）：

| 门禁 | 含义 |
|---|---|
| `input_freeze` | 表内容与每个 `stream.bin` 的 sha 与入湖冻结值一致 |
| `request_integrity` | `(batch_id, slot)` 唯一、slot 连续有序；顺序解码帧数等于 `n_frames` |
| `all_paths_reported` / `targets_match_oracle` | 每条路径每个请求恰好一行、顺序不变，身份、尺寸、状态码、RGB sha 与 oracle 一致 |
| `targets_decoded` | 每条路径至少一个目标成功 |
| `standard_shape_all_ok` | r1 / r2s 要求全部目标成功 |
| `range_plan` | 落盘的读取区间与 oracle 重算一致 |
| `b2_gop_reuse` | B2 解码 GOP 数等于唯一 GOP 数，读取次数等于合并区间数 |
| `rounds_consistent` / `timing_boundary_declared` | 各轮逐目标 sha 相同；计时边界已声明 |
| `execution_placement` | 实际执行解码 UDF 的进程与配置一致 |

## 3. 文本近重复去重（MinHash-LSH）

`pipeline_text_fineweb_minhash_lsh` 在 TXT-1 清洗与过滤之后执行 MinHash-LSH 近重复去重（64 维 MinHash、8 个 band、连通分量取最小 ID）。Daft 侧为原生实现，DJ 侧为 `document_minhash_deduplicator`；两者哈希族不同，因此分层为 divergent_candidate，各自按冻结的按 ID 期望验收。

### 3.1 构建并冻结 fixture（只在一台机器上执行）

输入 `text_neardup_s0` 由真实语料 `text_corpus_s0`（构建见 [../data/REAL_DATA_BENCHMARK.md](../data/REAL_DATA_BENCHMARK.md) §2.2）派生：400 篇原文，其中 100 篇各派生 4 个近重复变体（Jaccard ≥ 0.93），`source_doc_id` 冻结在数据中。期望：保留 400 行，剔除 400 行。

```bash
$PY scripts/data/build_text_neardup_fixture.py --source "$VOLC_DE_BENCH_ROOT/fixtures/text_corpus_s0.lance" \
  --out "$VOLC_DE_BENCH_ROOT/fixtures/text_neardup_s0.lance"
$PY scripts/data/build_input_fingerprint_sidecar.py --input "$VOLC_DE_BENCH_ROOT/fixtures/text_neardup_s0.lance"
$PY scripts/data/freeze_fixture_bundle.py --record configs/fixture_freeze/text_neardup_s0.json --write
$PY scripts/data/freeze_fixture_bundle.py --record configs/fixture_freeze/text_neardup_s0.json --check
```

| 检查 | 预期 |
|---|---|
| 构建日志 | `rows=800 clusters=100 expected_kept=400 expected_dropped=400` |
| `--check` | `bundle matches the freeze record` |
| 源语料不足 | 报 `source has only N qualifying documents` 时须换用更大的语料，不得调低阈值 |

冻结记录 `configs/fixture_freeze/text_neardup_s0.json` 在仓库中的初始状态为 `pending`；正式运行与 golden 拒绝未冻结的 bundle。

### 3.2 复制到其他机器

复制 `fixtures/text_neardup_s0.{lance,jsonl,manifest.json,expected.json,mirror.meta.json}` 与冻结记录，然后执行 `freeze_fixture_bundle.py --check`，`bundle_sha256` 须与生成机器一致。

### 3.3 正确性（smoke + golden）

DJ 须开启结果导出（`include_output_export`），runner 将导出写入本次运行独有的 Lance；未开启时 golden 判失败。

```bash
TASK=pipeline_text_fineweb_minhash_lsh ENGINES="daft_ray datajuicer_native" PROFILE_NAME=smoke ROUNDS=1 \
OUT_ROOT="$OUT/smoke" FAIR_PROFILE='{"materialize_policy":"end","timing_tier":"p0","include_output_export":true}' \
bash scripts/pipelines/run_pipeline.sh

for E in daft_ray datajuicer_native; do
  R=$(find "$OUT/smoke" -name "pipeline_text_fineweb_minhash_lsh@v0__${E}__*.json" | sort | tail -1)
  $PY scripts/pipelines/emit_run_manifest.py --task pipeline_text_fineweb_minhash_lsh --result-json "$R" \
    --out "$OUT/manifest_$E.json"
  $PY scripts/validation/check_golden_acceptance.py --core-set divergent_candidate --result-json "$OUT/manifest_$E.json"
done
```

golden 同时检查：fixture bundle 与冻结记录一致；Lance 产物是本次运行写出的版本；按 `source_doc_id` 逐条核对应保留与应剔除的 ID。

### 3.4 计时（fair_e2e）

```bash
source scripts/ops/perf_lock_preflight.sh --threads 4
TASK=pipeline_text_fineweb_minhash_lsh ENGINES="daft_ray datajuicer_native" PROFILE_NAME=fair_e2e \
OUT_ROOT="$OUT/fair_e2e" bash scripts/pipelines/run_pipeline.sh
```

计时档两引擎均不写 sink、不导出；正确性以同一冻结 bundle 上 §3.3 的 golden 为准。两引擎对比用对比矩阵场景 `text_neardup_minhash_lsh_dual_engine`（见 [BENCHMARK_COMPARISON_MATRIX.md](BENCHMARK_COMPARISON_MATRIX.md)）。

## 4. AD 多传感器危险场景挖掘

`pipeline_ad_hardcase_nuscenes` 在 nuScenes 上执行 A–J 阶段，算子限于 Lance、Daft、Ray 与已登记的业务算子（`registry.OPERATOR_CATALOG`）。

| 阶段 | 内容 | 产出表 |
|---|---|---|
| A 读入 | 读冻结的传感器输入清单 | `_work/a_inputs` |
| B 传感器索引 | sample_data ⋈ 标定 / 传感器 / 位姿 | `hc_sensor_index` |
| C 数据关联 | 输入文件关联索引，计算与 LIDAR_TOP 关键帧的时差 | `hc_sensor_records` |
| D 质量过滤 | 必需字段、时间戳、时差阈值、文件健康、去重 | `hc_sensor_failures` |
| E 几何关联 | 转向与距离、3D 框到 6 路相机投影、框内点数、路口判定 | `hc_sample_context`、`hc_object_frames`、`hc_camera_projections`、`hc_lidar_support`、`hc_failures` |
| F 候选规则 | 行人 / 骑行者、距离 < 8 m、至少一路可见、转弯或路口 | `hc_candidates` |
| G 接近趋势 | 关联前一帧计算是否接近 | `hc_trends`、`hc_events` |
| H 向量化 | 模板描述与 384 维句向量 | `hc_event_descriptions`、`hc_event_embeddings` |
| I 查询与回归集 | 场景统计、回归 clip 清单、向量索引 Top-K | `hc_scene_stats`、`hc_regression_clips`、`hc_query_results` |
| J 相机帧复核 | 关键帧缩略图 | `hc_camera_frames` |

### 4.1 输入准备（一次性）

1. 下载并解压官方扩展包 map-expansion v1.3（路口规则需要）与 lidarseg v1.0 到 `$VOLC_NUSC_ROOT`。lidarseg 会覆盖 `v1.0-trainval/category.json`，之后须重新建表并冻结。
2. 建表、建 oracle 环境、冻结传感器清单：

   ```bash
   $PY scripts/data/build_nusc_tables_lance.py --nusc-root "$VOLC_NUSC_ROOT"
   bash scripts/env/setup_nusc_oracle_venv.sh        # devkit + map API，仅供 oracle 使用
   for T in s10 s100 all; do $PY scripts/data/freeze_ad_hardcase_sensors.py --tier $T --workers 32 || break; done
   ```

| 规定 | 说明 |
|---|---|
| 分档 | scene 分档是已提交清单 `configs/ad_hardcase_scene_tiers.json`：s10 为官方 mini 10 个 scene，s100 为 s10 加其余等距 90 个，all 为 trainval 850 个 |
| 缺文件 | 冻结时缺文件直接失败并列出缺失项；须补齐数据，不得删除 scene。`--allow-missing` 仅用于诊断，结果不被正式 golden 接受 |
| 冻结值 | 冻结输出的 `rollup_sha256` 须写入分档清单后，正式 golden 才能通过 |

### 4.2 运行

```bash
T=s10
# 完整模型增强链（正式 golden 只认此链）
$PY scripts/pipelines/run_ad_hardcase.py --tier $T --use-ray --ray-num-cpus 32 --cache-state warm \
  --out-dir "$OUT/$T" --result-json "$OUT/$T/result.json" --metrics-json "$OUT/$T/metrics.json"
# 无模型基线（跳过 H 与 I 的向量检索，单独报告）
$PY scripts/pipelines/run_ad_hardcase.py --tier $T --use-ray --ray-num-cpus 32 --no-model --cache-state warm \
  --out-dir "$OUT/${T}_baseline" --metrics-json "$OUT/${T}_baseline/metrics.json"
# golden
$PY scripts/validation/check_golden_acceptance.py --core-set deep_extension \
  --pipeline-id pipeline_ad_hardcase_nuscenes --result-json "$OUT/$T/result.json"
# devkit 与 map API 独立重算（8 项须全部 0 偏差）
.venv_nusc_oracle/bin/python scripts/validation/check_ad_hardcase_oracle.py \
  --metrics-json "$OUT/$T/metrics.json" --report-json "$OUT/$T/oracle.json"
```

需要进程树峰值 RSS、CPU 秒与硬件计数器时，用 `scripts/capture/bench_capture.sh -- <命令>` 包裹运行。Rust 侧占比归因用 `scripts/profiling/ad_hardcase_rust_share.sh`（native runner）。

Precision@K / Recall@K 需要人工判定相关性：在 `$OUT/$T/query_labeling_sheet.jsonl` 中逐行填写 `relevant`，然后执行 `$PY scripts/validation/ad_hardcase_precision_at_k.py --labels <文件>`；存在未标注行时直接失败。

### 4.3 结果判读

| 项 | 判读 |
|---|---|
| `metrics.stage_metrics` | 每阶段 `wall_s`、`cpu_s`（含 Ray worker）、`peak_rss_mb`、`rows_processed`、`rows_per_s` |
| `metrics.sensor_manifest.formal` | 为真（零缺失且 rollup 已提交）才是正式证据 |
| `summary.index_status_breakdown` | 应全部为 `indexed`；`sensor_failure_breakdown` 非零表示数据有问题 |
| `summary.funnel` | 合格 VRU → 近距离 → 可见 → 候选 |
| oracle | 8 项全部 `mismatches=0` |
| `run.log` 中出现 `Segmentation fault` / `worker died` | 本次 H 阶段计时作废 |

实现开关（用于与 UDF 路径对照）：`VOLC_HC_NATIVE_OPS=none`、`VOLC_HC_CAMERA_BACKEND=numpy`、`VOLC_HC_WORK_FORMAT=lance` 切回原路径；`VOLC_HC_IMAGE_SCOPE` 取 `keyframes`（默认）/ `all`（另读未冻结的 sweeps，仅诊断）/ `none`（跳过 J）。

## 5. AD 深度扩展

`pipeline_ad_nuscenes_deep` 产出 `media_objects`、`ad_samples`、`ad_sensor_frames`、`ad_sensors`、`ad_calibrations`、`ad_ego_poses`、`ad_failures` 七表与 `ad_index`：

```bash
$PY scripts/pipelines/run_two_layer_ad.py --manifest fixtures/media/ad_manifest.jsonl \
  --out-dir "$OUT/two_layer/ad" --result-json "$OUT/ad_deep_result.json"
$PY scripts/validation/check_golden_acceptance.py --core-set deep_extension \
  --pipeline-id pipeline_ad_nuscenes_deep --result-json "$OUT/ad_deep_result.json"
```

输入 manifest 由 `scripts/data/build_ad_manifest.py` 生成（见 [../data/REAL_DATA_BENCHMARK.md](../data/REAL_DATA_BENCHMARK.md) §7）。

## 6. 候选 Pipeline B

`pipeline_text_minhash_lsh_dedup` 是 Daft 原生关系算子实现的 MinHash-LSH 模糊去重（不使用 Python UDF），只有 Daft 路径，尚未纳入分层：

```bash
$PY scripts/data/build_pipeline_b_fixture.py --source fixtures/text_fineweb_edu_s0.lance --output-dir fixtures/pipeline_b
TASK=pipeline_text_minhash_lsh_dedup ENGINES=daft_ray PROFILE_NAME=smoke ROUNDS=1 bash scripts/pipelines/run_pipeline.sh
```

每次运行在 `outputs/pipeline_b_data/` 下新建一个运行目录。
