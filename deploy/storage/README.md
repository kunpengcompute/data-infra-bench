# Storage Deployment Profiles

本目录是 OBS/MinIO + SSD cache 目标态的版本化部署合同。它服务于机房、平台和软件联调；不是现有 runner 已自动加载的运行配置。

使用规则：

1. 复制对应 profile，填入真实节点、endpoint、设备和指标来源；凭证只填 secret reference，不提交明文。
2. 硬件/平台完成 D0-D3 后，由软件侧将 profile 摘要写入 result metadata。
3. `freeze_id` 只描述输入 identity；cache、fabric、worker placement 等写入 `execution_plan_id`。
4. `minimal_local` 可用于当前两机基线；`ethernet_multinode` 与 `lingqu_superpod` 只在对应机房条件具备后启用。

| 文件 | 用途 | 可否进入 ARM/x86 主表 |
|---|---|---|
| `profiles/minimal_local.yaml` | 两台计算节点、L1 本地 NVMe、同 ToR、外部 OBS 或隔离 MinIO | 可以，但 backend 必须相同；MinIO 标 simulation |
| `profiles/ethernet_multinode.yaml` | 多节点 Ray、L1 + 可选 L2 shared cache | 仅节点/网络/cache policy 对称时可以 |
| `profiles/lingqu_superpod.yaml` | 同构灵衢超节点扩展实验 | 不可以；单列超节点结论 |
