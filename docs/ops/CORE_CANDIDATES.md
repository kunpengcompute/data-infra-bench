# 可选实现

| 业务 | 选择方式 | 结果核对 |
|---|---|---|
| 文本与图像 | 统一入口接受 `--operator-mode udf` 或 `--operator-mode native` | 在相同输入上比较输出行数和内容，逐算子查看 `operator_execution` 及回退原因 |
| 自动驾驶视频 | 默认走 Lance Blob 与 PyAV 的 B1；准备配套的媒体宿主和工具后可额外运行引擎路线 | 对齐相机、采样时间和输出张量，比较视频处理窗口墙钟 |
| 向量检索 | 默认 V0；用单独的 Python 环境和 `--opt-build` 登记候选版本 | 对齐查询、真值和资源档，核对召回及并发 QPS |

可直接运行的命令见[执行说明](NATIVE_EXECUTION.md)。
