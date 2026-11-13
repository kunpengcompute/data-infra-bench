# scripts 目录索引

当前七条业务从 `pipelines/run_primary_pipeline.py` 统一启动，范围见[用例表](../docs/ops/BENCHMARK_CASE_TABLE.md)。视频入湖与 dataloader 是同一父级业务的内部阶段；向量检索也在当前清单中。以下历史分组和组件命令保留作兼容，不代表额外启用的主用例。

## 1. pipeline 运行（`pipelines/`）

| 脚本 | 用途 |
|---|---|
| `run_pipeline.sh` | 运行单条 pipeline：自动选择 Daft / DJ 解释器，经 `capture/bench_capture.sh` 落结果 |
| `run_all_pipelines.sh` | 按 `configs/pipelines/formal_pipelines.json` 的分组批量运行 |
| `collect_d4_facts.sh` | 收集全部 core 的运行事实并执行 golden 全量验收 |
| `emit_run_manifest.py` | 由运行结果生成 golden 可读取的 run manifest |
| `run_two_layer_video.py` / `run_two_layer_video_segments.py` | 视频两层表（抽帧 / 切段） |
| `run_two_layer_audio.py` | 音频两层表（物理切片） |
| `run_two_layer_pdf.py` | PDF 两层表（文档 → 页 → 块 → 分块） |
| `run_two_layer_ad.py` | AD 深度扩展链 |
| `run_ad_hardcase.py` | AD 危险场景挖掘 |
| `run_ad_video_ingest.py` / `run_ad_video_gop_dataloader.py` | AD 视频入湖 / GOP dataloader |
| `compare_fanout_engines.py` | 两引擎 fanout 派生计数对比 |
| `build_vector_index.py` | 离线向量索引的构建、检索与校验 |
| `export_benchmark_spec.py` | 导出可执行 benchmark spec（业务阶段 → 执行算子 → 资源形状） |
| `summarize_raw_inventory.py` / `summarize_dataset_totals.py` | raw 下载量 / task 实际消费量 |

## 2. 数据准备（`data/`）

| 脚本 | 用途 |
|---|---|
| `download_datasets.py` / `download_user_selected_datasets.sh` | 下载数据集（基础子集或全量） |
| `hf_snapshot_download.py` | Hugging Face 数据集与模型下载（curl，断点续传） |
| `build_real_text_dataset.py` | 由 parquet / JSON Lines 文本构建 Lance + JSONL + manifest |
| `build_dedup_fixture.py` / `build_text_neardup_fixture.py` | 精确重复 / 近重复去重 fixture |
| `build_pipeline_b_fixture.py` | Pipeline B 输入 |
| `extract_image_entities.py` | 抽取可解码的真实图像并生成 manifest |
| `build_file_manifest_dataset.py` / `materialize_media_manifests.sh` | 媒体 file manifest（含逐文件 sha256 与 rollup） |
| `build_media_lance.py` | canonical 媒体 Lance + DJ JSONL mirror + 指纹 sidecar |
| `build_two_layer.py` | 由 canonical 对象表构建派生表 |
| `fetch_pdf_fixtures.py` | 登记并判类真实 PDF |
| `build_nusc_index_lance.py` / `build_ad_manifest.py` / `build_nusc_tables_lance.py` | nuScenes 索引表 / AD 输入 manifest / 元数据表 |
| `build_nusc_h265_rosbag.py` | 由 nuScenes 相机帧生成 H.265 rosbag |
| `gen_ad_hardcase_scene_tiers.py` / `freeze_ad_hardcase_sensors.py` | AD scene 分档清单 / 传感器输入冻结 |
| `build_input_fingerprint_sidecar.py` / `freeze_fixture_bundle.py` | 输入指纹 sidecar / fixture bundle 冻结与核对 |
| `media_bundle.py` / `promote_media_scale.sh` / `migrate_manifest_to_portable.py` | 媒体输入跨机打包 / scale 档媒体独立化 / manifest 路径可移植化 |
| `build_min_fixtures.sh` / `build_lance_fixture.py` / `build_media_fixture.py` | 冒烟与合成小 fixture |
| `setup_real_text_models.sh` / `setup_real_pdf.sh` | 文本模型 / PDF 依赖准备 |
| `probe_spec_dataset_mirrors.sh` | 数据源可达性探针 |

## 3. 验证（`validation/`）

| 脚本 | 用途 |
|---|---|
| `check_op_sources.py` | core pipeline 不含 stub 算子 |
| `check_golden_acceptance.py` | golden 合同校验（无结果时为合同自检；给 `--result-json` 时回读产物验收） |
| `run_canonical_media_regression.sh` | canonical 与 file manifest 媒体任务的双引擎冒烟门禁 |
| `run_structural_ops_validation.sh` | 入湖写入、回读与 explode 结构算子验证 |
| `check_input_parity.py` / `check_media_parity.py` / `check_scale_parity.py` | 两引擎输入同源 / 跨机媒体同源 / 跨机 scale 输入同源 |
| `freeze_scale_input.py` / `freeze_core_inputs.py` | scale 输入与 core 输入的冻结 sidecar |
| `preflight_repro.py` | 跨机可复现预检（输入同源、环境一致、代码版本） |
| `check_realdata_readiness.sh` / `readiness_diff.py` | 数据就绪检查与两机差异 |
| `verify_pdf_fixtures.py` | PDF fixture 就绪校验 |
| `check_neardup_expected.py` | 去重产物按 ID 与 fixture 期望核对 |
| `check_ad_hardcase_oracle.py` / `ad_hardcase_precision_at_k.py` | AD 危险场景 devkit 独立重算 / 检索指标 |
| `check_ad_video_oracle.py` | AD 视频 dataloader 独立 oracle 与跨 runner 对拍 |
| `run_dl_test.sh` / `dl_test_mirrors.py` | 镜像端点下载测试 |

## 4. 环境（`env/`）

| 脚本 | 用途 |
|---|---|
| `rebuild_xarch.sh` | 构建 `xarch` |
| `setup_dj_av11_env.sh` | 由 `xarch` 派生 `xdj`（PyAV 11） |
| `patch_dj_audio_torchcodec.py` | 放宽 DJ 音频对 torchcodec 版本的检查（由 `setup_dj_av11_env.sh` 调用） |
| `check_env_pins.py` | 核对实际安装版本与 `deploy/benchmark_env_pins.yml` |
| `resolve_py.sh` | 解析 `xarch` 解释器路径 |
| `setup_nusc_oracle_venv.sh` | AD oracle 独立环境（nuScenes devkit） |
| `setup_dev_venv.sh` | 本地单元测试环境 |

## 5. 运行控制与采集（`ops/`、`capture/`）

| 脚本 | 用途 |
|---|---|
| `ops/perf_lock_preflight.sh` | 设置线程锁并检查运行条件 |
| `ops/perf_lock_check.py` | 按 profile 检查性能锁 |
| `ops/perf_env_fingerprint.py` | 采集与核对环境指纹 |
| `ops/cleanup_bench_artifacts.sh` | 归档旧结果（默认 dry-run，`--apply` 执行） |
| `capture/bench_capture.sh` | 单次运行采集 perf stat、进程树采样与性能锁 |
| `capture/proc_sampler.py` | 进程树 RSS / CPU 采样 |
| `capture/compare_engines.py` | 结果汇总、多轮统计、跨机 digest |
| `capture/compare_matrix.py` | 按声明的配对条件生成对比矩阵 |

## 6. 并行度与归因（`bench/`、`profiling/`）

| 脚本 | 用途 |
|---|---|
| `bench/sweep_cpu_budget.sh` / `bench/sweep_report.py` | CPU 预算 sweep 与报告（最优并行度、跨机合并） |
| `bench/sweep_object_partitions.sh` / `bench/sweep_object_partitions.py` | 对象层分区数 sweep |
| `bench/calibrate_parallelism_policy.py` | 由 sweep 曲线给出并行度策略常数建议 |
| `bench/phase2_axis.py` | `udf_concurrency` 轴适用性判定 |
| `bench/bench_two_layer.py` | 音视频两层表的对比计时 |
| `bench/analyze_model_load.py` | 模型加载耗时归因 |
| `profiling/perf_sample.py` / `profiling/folded_top.py` | 负载采样 / py-spy 折叠栈汇总 |
| `profiling/perf_dso_share.py` / `profiling/ad_hardcase_rust_share.sh` | 按共享库统计 CPU 采样占比 |

## 7. 常用命令

```bash
export VOLC_DE_BENCH_ROOT=/path/to/data_root
python3 scripts/pipelines/summarize_dataset_totals.py --group core_dual_engine --format table
TASK=image_laion_clean_canonical PROFILE_NAME=smoke bash scripts/pipelines/run_pipeline.sh
GROUP=target_14 PROFILE_NAME=smoke bash scripts/pipelines/run_all_pipelines.sh
PROFILE_NAME=smoke ROUNDS=1 bash scripts/pipelines/collect_d4_facts.sh
```

`VOLC_INPUT_ROW_CAP` 用于缩小输入做功能验证；计时与正式结论前须 `unset VOLC_INPUT_ROW_CAP`。
