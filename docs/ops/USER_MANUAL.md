# 运行七条业务用例

先按[安装手册](INSTALL_DEPLOY.md)建立环境，再按[数据准备](../data/PRIMARY7_DATASETS.md)生成当前任务声明的输入。在仓库根设置数据目录和单独的结果目录。

```bash
export VOLC_DE_BENCH_ROOT=/path/to/data
python scripts/pipelines/run_primary_pipeline.py text --profile smoke --ray-num-cpus 4 --operator-mode udf --out-dir run/text-udf
```

[用例表](BENCHMARK_CASE_TABLE.md)列出了七条业务的输入、专用参数和计时范围。[运行说明](NATIVE_EXECUTION.md#七条用例的社区入口)提供文本与图像的实现选择、自动驾驶 B1 源码获取命令及向量 V0 的完整冒烟流程。先检查退出码和每条业务的产物，再比较相同输入、资源档和计时范围的结果。
