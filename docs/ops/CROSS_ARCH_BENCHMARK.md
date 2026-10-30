# 跨架构对比指南

本文说明 ARM（aarch64）与 x86_64 主机之间的对比条件与步骤。

## 1. 公平性条件

两台主机之间只允许 CPU 架构不同，其余条件须一致或披露：

| 项 | 要求 |
|---|---|
| 代码 | 两台主机使用同一提交 |
| 环境 | `xarch` / `xdj` 均与锁定版本一致（`scripts/env/check_env_pins.py` 全部符合） |
| 输入 | 同一份 fixture：一台构建、复制到另一台，按指纹或冻结记录核对 |
| 线程 | `source scripts/ops/perf_lock_preflight.sh --threads <N>`，两台主机 N 相同 |
| 并行度 | `ray_num_cpus`、`into_partitions`、`dj_np` 两台主机相同（task 的 `engine_overrides`） |
| profile | 正确性用 `smoke` + golden；计时用 `fair_e2e` 或 `arch_fair`；正式结论用 `scale` |
| 运行环境 | 机器独占运行；记录 `RAY_LIFECYCLE`、`CACHE_MODE`、`NUMA_POLICY` |

raw 下载态允许不同；同源只依据 fixture 的文件数、字节数、sha256 rollup 与分区规格判定（`scripts/validation/check_input_parity.py`、`scripts/validation/check_media_parity.py`）。

## 2. 步骤

### 2.1 环境指纹

两台主机各自执行：

```bash
source scripts/ops/perf_lock_preflight.sh --threads 4
python3 scripts/ops/perf_env_fingerprint.py --out "perf_env_$(uname -m).json"
```

两份指纹复制到同一台主机后核对（除架构外不一致时退出码为 1）：

```bash
python3 scripts/ops/perf_env_fingerprint.py --check perf_env_aarch64.json perf_env_x86_64.json
```

### 2.2 正确性

```bash
PROFILE_NAME=smoke ROUNDS=1 bash scripts/validation/run_canonical_media_regression.sh
PROFILE_NAME=smoke ROUNDS=1 bash scripts/pipelines/collect_d4_facts.sh
```

两台主机的 golden 须全部通过，才进入计时。

### 2.3 计时

```bash
source scripts/ops/perf_lock_preflight.sh --threads 4
export RAY_LIFECYCLE=warm CACHE_MODE=warm NUMA_POLICY=whole_machine
GROUP=core_dual_engine PROFILE_NAME=fair_e2e ROUNDS=3 bash scripts/pipelines/run_all_pipelines.sh
```

### 2.4 汇总

两台主机各自导出 digest：

```bash
python3 scripts/capture/compare_engines.py --bench-digest "$VOLC_DE_BENCH_ROOT/bench-results" \
  > "bench_$(uname -m).digest.jsonl"
```

复制到同一台主机后汇总：

```bash
python3 scripts/capture/compare_engines.py --bench-summary --bench-stats --profile fair_e2e \
  --from-bench-digest bench_aarch64.digest.jsonl bench_x86_64.digest.jsonl
```

按固定配对条件生成跨架构对比（输入身份、代码版本、引擎、变体均须匹配）：

```bash
python3 scripts/capture/compare_matrix.py /path/to/arm-results /path/to/x86-results \
  --config configs/comparison_matrix.json --all
```

见 [BENCHMARK_COMPARISON_MATRIX.md](BENCHMARK_COMPARISON_MATRIX.md)。

## 3. 两层媒体链

| 模态 | 派生表 | 比较规则 |
|---|---|---|
| 视频 | `media_objects → video_frames` / `video_segments` | keyframe 抽帧允许派生计数 ±1；其余切分策略必须一致 |
| 音频 | `media_objects → audio_segments` | `fixed_interval_ms` 切分，两侧真实 ffmpeg 物理切片，计数必须一致；时长单独做小容差校验 |

## 4. 结论边界

| 结论 | 条件 |
|---|---|
| 功能可运行 | `smoke` 通过 |
| 当前规模下的公平对比 | `fair_e2e` + 输入同源 + `perf_lock` 为 `pass` 或已说明的 `warn` + golden 通过 |
| 正式性能结论 | `scale` profile，且 `configs/scale_freeze.json` 门禁满足 |
| raw 下载体积比较 | 不构成性能结论 |
| GPU / NPU / 大模型性能 | 不在 CPU benchmark 范围内 |
