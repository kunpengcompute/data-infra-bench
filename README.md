# data-infra-bench

A CPU-side **multimodal data-engineering benchmark**. It reproduces real
multimodal data-processing pipelines — text, image, audio, video, PDF and
autonomous-driving sensor data — and measures them under a fairness protocol so
that results from different engines, software versions and CPU architectures can
be compared.

多模态数据工程 CPU 侧基准。把真实的多模态数据处理链路（文本、图像、音频、视频、PDF、
自动驾驶传感器）抽象为可重复执行的 benchmark，并在公平性协议下度量，使不同引擎、
软件版本与 CPU 架构（ARM / x86）的结果可以横向比较。

---

## Why

Training data for large models has moved from text to image, audio, video and
sensor data. Processing it exercises operators, scheduling, storage, codecs and
model invocation together — none of which a traditional SQL benchmark such as
TPC-H covers. This benchmark provides a shared, explainable yardstick:

- **Runnable** — real business pipelines, executed end to end. Media pipelines
  perform real `ffmpeg` physical segmentation and produce real derived
  artifacts, not metadata-only placeholders.
- **Comparable** — same-source inputs with fingerprint parity, pinned
  environments and a performance lock, so two runs differ only in what is under
  test.
- **Verifiable** — every formal pipeline has a golden contract; a run counts only
  when its artifacts pass it.
- **Explainable** — end-to-end cost is attributed down to the business stage and
  the individual operator.

## Current implementation updates

- Select available Daft expressions or UDFs with `operator_mode=native/udf`, with optional per-operator overrides. Official-library UDFs can coexist with native expressions.
- Materialize actual output columns before reporting rows. Results include row counts, column statistics and bounded previews; approximate comparisons report differences without requiring identical row counts.
- MinHash component propagation stays on the active Ray runner by default. A local subprocess is an explicit diagnostic option.
- New opt-in candidates cover DJ-aligned text cleaning/chunking, observable audio preparation, source-timeline video splitting, document-batched PDF processing and independently configured Lance optimization builds.

See [execution and comparison](docs/ops/NATIVE_EXECUTION.md) and [candidate commands](docs/ops/CORE_CANDIDATES.md). These are functional implementations; representative target-scale performance is reported only after running the selected workload.

## Engines

| Engine id | What it is |
|---|---|
| `daft_ray` | Daft + Ray + Lance — the target execution path |
| `datajuicer_native` | Data-Juicer `DefaultExecutor` — the comparison baseline |

## Pipeline catalogue

The authoritative tiering is `configs/pipeline_classification.json`; run groups
are in `configs/pipelines/formal_pipelines.json`.

| Tier | Pipeline | Modality | Engines |
|---|---|---|---|
| core | `pipeline_text_fineweb_full_min` | text | Daft, DJ |
| core | `text_corpus_minhash_dedup` | text | Daft, DJ |
| core | `pipeline_text_vectorize_full_min` | text | Daft |
| core | `image_laion_clean_canonical` | image | Daft, DJ |
| core | `image_coco_audit` | image | Daft, DJ |
| core | `audio_asr_prep_canonical` | audio | Daft, DJ |
| core | `video_clip_etl_canonical` | video | Daft, DJ |
| core | `video_scene_split_etl` | video | Daft, DJ |
| core | `video_vectorize_cpu` | video | Daft, DJ |
| core | `pipeline_pdf_full_min` | PDF | Daft |
| core | `pipeline_ad_nuscenes_min` | AD | Daft |
| framework parity | `text_anti_join_test` | text | Daft |
| engine best | `pipeline_image_full_min`, `pipeline_video_full_min` | image, video | Daft |
| deep extension | `pipeline_ad_nuscenes_deep` | AD | Daft |
| deep extension | `pipeline_ad_hardcase_nuscenes` | AD | Daft |
| deep extension | `pipeline_ad_video_rosbag_ingest`, `pipeline_ad_video_gop_dataloader` | AD video | Daft |
| divergent candidate | `pipeline_text_fineweb_minhash_lsh` | text | Daft, DJ |

- **core** — formal business pipelines: real compute, results written to Lance,
  no stub operators.
- **framework parity** — mechanism alignment, not a business result.
- **engine best** — single-engine tuning; contains GPU/model steps that run as
  deterministic mocks, so it is excluded from the CPU fairness table.
- **deep extension** — extended chains beyond the core set; each has its own
  golden contract.
- **divergent candidate** — both engines implement the algorithm differently
  (e.g. different MinHash hash families); each engine is checked against its own
  frozen per-ID expectation before timings are compared.

The remaining task files are operator-level attribution benchmarks (`*_bench`),
file-manifest and scale input variants of the core pipelines, structural smoke
tests and a Daft-only candidate MinHash-LSH pipeline. See
[docs/ops/USER_MANUAL.md](docs/ops/USER_MANUAL.md) §9.

## Repository layout

| Path | Contents |
|---|---|
| `ops/` | Operator implementations: text, image, audio, video, PDF, vector, AD |
| `runner/` | Input loading, Daft/Ray pipeline construction, Data-Juicer bridge, two-layer runners, golden acceptance |
| `tasks/` | Benchmark task definitions (JSON) |
| `configs/` | Pipeline classification, golden contracts, performance locks, parallelism policy, fixture freezes |
| `scripts/` | Dataset preparation, pipeline entry points, validation gates, capture and reporting |
| `schemas/` | Result JSON schema |
| `tests/` | Unit tests |
| `deploy/` | Environment pins and requirements |
| `docs/` | Installation, user manual, cross-architecture guide, data preparation |

## Quick start

1. Install the two environments — [docs/ops/INSTALL_DEPLOY.md](docs/ops/INSTALL_DEPLOY.md).
   `xarch` carries the Daft/Ray/Lance path; `xdj` carries the Data-Juicer
   baseline, isolated because its media operators need a different PyAV version.
2. Prepare the data root — [docs/data/REAL_DATA_BENCHMARK.md](docs/data/REAL_DATA_BENCHMARK.md).
   All data paths resolve from one environment variable:

   ```bash
   export VOLC_DE_BENCH_ROOT=/path/to/data_root     # raw/, fixtures/, bench-results/
   ```

3. Static checks:

   ```bash
   python3 scripts/validation/check_op_sources.py        # no stubs in core pipelines
   python3 scripts/validation/check_golden_acceptance.py # golden contracts are well formed
   python3 -m pytest tests/ -q
   ```

4. Smoke the core matrix and run one pipeline:

   ```bash
   PROFILE_NAME=smoke ROUNDS=1 bash scripts/validation/run_canonical_media_regression.sh
   TASK=pipeline_text_fineweb_full_min PROFILE_NAME=smoke ROUNDS=1 bash scripts/pipelines/run_pipeline.sh
   ```

## Reading a result

| Question | Where the answer lives |
|---|---|
| Did the run finish without crashing? | `status` |
| Are the produced artifacts correct? | the golden acceptance result |
| Are the timings usable? | `perf_lock.status` |

`status=ok` means only that nothing crashed. A run whose artifacts fail golden
is a failed run.

| Profile | Guarantee |
|---|---|
| `smoke` | the pipeline executes; never quoted as a performance result |
| `fair_e2e` | thread, cache and lifecycle discipline on both engines |
| `arch_fair` | cross-architecture discipline |
| `engine_best` | single-engine tuning; not part of the fairness table |
| `attribution` | per-operator / per-stage cost attribution with pinned BLAS threads |
| `scale` | formal measurement; requires the scale-freeze gates in `configs/scale_freeze.json` |

## Scope

- The target is **CPU data engineering**, not the optimisation of one isolated
  operator.
- GPU/NPU and large-model steps are out of scope. Where a pipeline declares
  them they run as deterministic mocks and are excluded from CPU results.
- Datasets are public and are not redistributed here. Their licences apply; see
  [docs/data/DATASET_SOURCING.md](docs/data/DATASET_SOURCING.md).

## Documentation

| Topic | Document |
|---|---|
| Installation and dependencies | [docs/ops/INSTALL_DEPLOY.md](docs/ops/INSTALL_DEPLOY.md) |
| Running the benchmark | [docs/ops/USER_MANUAL.md](docs/ops/USER_MANUAL.md) |
| Extended pipelines (AD, near-duplicate text) | [docs/ops/EXTENDED_PIPELINES.md](docs/ops/EXTENDED_PIPELINES.md) |
| Cross-architecture runs | [docs/ops/CROSS_ARCH_BENCHMARK.md](docs/ops/CROSS_ARCH_BENCHMARK.md) |
| Comparison matrix | [docs/ops/BENCHMARK_COMPARISON_MATRIX.md](docs/ops/BENCHMARK_COMPARISON_MATRIX.md) |
| Dataset sources | [docs/data/DATASET_SOURCING.md](docs/data/DATASET_SOURCING.md) |
| Building fixtures | [docs/data/REAL_DATA_BENCHMARK.md](docs/data/REAL_DATA_BENCHMARK.md) |
| Terminology | [docs/GLOSSARY.md](docs/GLOSSARY.md) |

## License

Apache License 2.0 — see [LICENSE](LICENSE).
