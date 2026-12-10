# 自动驾驶视频的两个组件

统一入口通过 BM-AD-05 执行 nuScenes 视频业务。准备阶段按场景与相机将原图编码为 H.265，写入 rosbag。入湖组件解析消息，关联帧、时间和码流位置。视频处理组件接收冻结请求，返回经过公共缩放与组装的 CPU 张量。

| 组件 | 任务文件 | 用途 |
|---|---|---|
| rosbag 入湖 | `tasks/pipeline_ad_video_rosbag_ingest.json` | 用已准备的 bag 生成读取所需的数据 |
| GOP 取帧 | `tasks/pipeline_ad_video_gop_dataloader.json` | 检查已有输入上的取帧、解码和张量结果 |

两个组件同属一个业务用例。使用 B1 时只需公开依赖及固定版本的 B1 文件。引擎对照另行指定配套的宿主和准备工具。[B1 获取和运行](NATIVE_EXECUTION.md#七条用例的社区入口)
