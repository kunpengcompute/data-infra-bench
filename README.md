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

公开入口的文本、图像支持按算子切换 UDF 与 Daft 原生实现。自动驾驶视频可以单独运行 B1，向量检索默认使用开源 Lance V0。依赖、启动命令及结果字段见[社区入口说明](docs/ops/NATIVE_EXECUTION.md#七条用例的社区入口)。

## Run a case

Install the [environment](docs/ops/INSTALL_DEPLOY.md) and prepare the [inputs](docs/data/PRIMARY7_DATASETS.md). The [case table](docs/ops/BENCHMARK_CASE_TABLE.md) lists text deduplication, image curation, ASR audio preparation, video segmentation, PDF vectorization, multi-camera video sampling and vector search. Smoke runs check the pipeline using small inputs. Use the same input and resource profile for performance comparisons.

```bash
python scripts/pipelines/run_primary_pipeline.py --help
```

See the [execution guide](docs/ops/NATIVE_EXECUTION.md) for native/UDF selection, standalone B1 and the public V0 vector workload. The [documentation index](docs/README.md) links the remaining guides.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
