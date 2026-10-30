# 术语表

## 1. 通用术语

| 术语 | 含义 | 相关位置 |
|---|---|---|
| golden | 产物正确性验收：从运行产物回读，校验 schema、行数、向量维度、父子链接、指纹与按 ID 期望 | `configs/golden_acceptance.json`、`runner/golden_acceptance.py`、`runner/golden_extract.py` |
| fingerprint | 内容指纹，用于证明两次运行或两个引擎的输入同源 | `runner/input_fingerprint.py`、`runner/canonical_contract.py` |
| sidecar | 与主数据并存的元数据文件，例如 JSONL mirror 的指纹 sidecar | `scripts/data/build_input_fingerprint_sidecar.py` |
| parity | 一致性校验：两架构或两引擎输入同源、派生计数可比 | `scripts/validation/check_input_parity.py`、`scripts/pipelines/compare_fanout_engines.py` |
| fanout | 一行对象展开为多行派生对象，例如音频切片、视频抽帧 | `runner/two_layer.py`、`runner/two_layer_audio.py`、`runner/two_layer_video_segments.py` |
| perf_lock | 性能锁：按 profile 检查线程、调频、Ray 生命周期、缓存状态等运行条件，结果为 `pass` / `warn` / `fail` | `configs/perf_lock/*.json`、`scripts/ops/perf_lock_preflight.sh` |
| into_partitions | Daft 数据并行切分数，决定可并行执行的分区数 | `configs/parallelism_policy.json` |

## 2. 本仓库约定

| 术语 | 含义 | 相关位置 |
|---|---|---|
| `VOLC_DE_BENCH_ROOT` | 数据根目录，下含 `raw/`、`fixtures/`、`bench-results/`；`VOLC_` 前缀为兼容保留 | `paths.py` |
| `xarch` | Daft/Ray/Lance 主线环境名，表示 cross-arch，ARM 与 x86 共用 | `deploy/benchmark_env_pins.yml` |
| `xdj` | Data-Juicer baseline 环境名，隔离 PyAV 11 与 DJ 媒体依赖 | `scripts/env/setup_dj_av11_env.sh` |
| canonical Lance | Daft 路径读取的媒体对象表 | `scripts/data/build_media_lance.py` |
| JSONL mirror | 由 canonical Lance 导出的 DJ 输入，与 Lance 同源同指纹 | `scripts/data/build_media_lance.py` |
| two-layer media | 媒体两层表：`media_objects` → `audio_segments` / `video_segments` / `video_frames` | `runner/two_layer*.py` |
| `s0` | fixture 的基础规模档后缀 | `tasks/*.json` |
| fixture bundle | 一组冻结的输入文件（Lance、JSONL、manifest、期望文件、指纹 sidecar）；正式运行与 golden 只接受与冻结记录一致的 bundle | `configs/fixture_freeze/*.json`、`runner/fixture_bundle.py` |

## 3. Pipeline 分层

| 分层 | 含义 |
|---|---|
| `core_business` | 正式业务 pipeline：真实计算、结果写入 Lance、不含 stub 算子 |
| `framework_parity` | 框架机制对齐任务，不产出业务结论 |
| `engine_best` | 单引擎调优任务，含以 mock 运行的 GPU/模型步骤，不进入 CPU 公平对比表 |
| `deep_extension` | core 之外的扩展链，各自有 golden 合同 |
| `divergent_candidate` | 两引擎算法实现不同（例如哈希族不同），各自按冻结的按 ID 期望验收后才比较计时 |

## 4. 易混淆项

| 项 | 区别 |
|---|---|
| `status=ok` / `perf_lock.status` / golden | `status=ok` 只表示运行未崩溃；`perf_lock.status` 判断计时能否用于对应 profile；golden 判断产物是否正确。三者相互独立 |
| `smoke` / `fair_e2e` / `scale` | `smoke` 只验证可运行；`fair_e2e` 在两引擎一致的运行条件下计时；`scale` 是冻结代表性输入后的正式测量档 |
| `ray_num_cpus` / `into_partitions` | `ray_num_cpus` 是 Ray 资源预算；`into_partitions` 是数据切分数 |
| canonical Lance / JSONL mirror | 两者必须来自同一行集合并有相同指纹，否则两引擎输入不同源 |
| raw / fixture | raw 是下载态数据；fixture 是由 raw 构建、可冻结的 benchmark 输入。同源判定只看 fixture |
| keyframe 计数差 | Daft/PyAV 统计 IDR 关键帧，ffmpeg `pict_type=I` 另计 open-GOP 非 IDR I 帧；仅 keyframe 抽帧允许派生计数 ±1，其余切分策略必须完全一致 |
