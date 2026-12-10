# 文档索引

本目录只包含安装与使用文档。可执行的口径以配置文件为准，文档与配置不一致时以配置为准。

## 1. 文档

| 文档 | 内容 |
|---|---|
| [ops/BENCHMARK_CASE_TABLE.md](ops/BENCHMARK_CASE_TABLE.md) | 当前七条主用例、典配、统一启动与输入就绪边界 |
| [ops/BENCHMARK_CASE_TABLE.xlsx](ops/BENCHMARK_CASE_TABLE.xlsx) | 从同名 Markdown 生成的六页工作簿 |
| [ops/INSTALL_DEPLOY.md](ops/INSTALL_DEPLOY.md) | 安装：`xarch` / `xdj` 两套环境、系统依赖、版本核对 |
| [ops/USER_MANUAL.md](ops/USER_MANUAL.md) | 使用：运行单条 pipeline 与分组、profile、两层媒体链、结果目录 |
| [ops/NATIVE_EXECUTION.md](ops/NATIVE_EXECUTION.md) | 原生／UDF选择、真实物化、行数与有限数据预览比较 |
| [ops/CORE_CANDIDATES.md](ops/CORE_CANDIDATES.md) | 文本、音频、视频、PDF及通用Lance优化候选命令 |
| [ops/EXTENDED_PIPELINES.md](ops/EXTENDED_PIPELINES.md) | 自动驾驶业务及组件；视频入湖和 dataloader 属于同一业务，外部引擎接口另供 |
| [ops/CROSS_ARCH_BENCHMARK.md](ops/CROSS_ARCH_BENCHMARK.md) | 跨架构（ARM / x86）对比的公平性条件与步骤 |
| [ops/BENCHMARK_COMPARISON_MATRIX.md](ops/BENCHMARK_COMPARISON_MATRIX.md) | 对比矩阵：按声明的配对条件生成任意引擎/变体/架构对比 |
| [data/PRIMARY7_DATASETS.md](data/PRIMARY7_DATASETS.md) | 七条业务的目标数据集：下载、构建、核对与运行 |
| [data/DATASET_SOURCING.md](data/DATASET_SOURCING.md) | 回归夹具的数据集来源与许可 |
| [data/REAL_DATA_BENCHMARK.md](data/REAL_DATA_BENCHMARK.md) | 构建回归夹具 |
| [GLOSSARY.md](GLOSSARY.md) | 术语 |

## 2. 阅读顺序

| 目的 | 入口 |
|---|---|
| 从零部署 | `ops/INSTALL_DEPLOY.md` → `data/REAL_DATA_BENCHMARK.md` |
| 准备七条业务的输入 | `data/PRIMARY7_DATASETS.md` |
| 运行 pipeline | `ops/USER_MANUAL.md` |
| 运行自动驾驶组件 | `ops/EXTENDED_PIPELINES.md` |
| ARM / x86 对比 | `ops/CROSS_ARCH_BENCHMARK.md` |
| 术语查询 | `GLOSSARY.md` |

## 3. 用例清单

七条业务的任务路径及统一入口登记在 [primary_review.json](../configs/pipelines/primary_review.json)。
