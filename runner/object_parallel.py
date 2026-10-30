"""对象层分区并行的共享工具：参数校验 + requested/actual 指标 + 按语义分区。

三条两层媒体 runner(keyframe/scene/audio)的对象层分区逻辑同口径，收敛到此，避免三处
各写一份校验/取数/分区。分区本身只在 RayRunner 下真并行(NativeRunner 是 no-op，不发无效
警告)，这里只管三件事：
  1. 负值 loud-fail(不静默夹到 1，避免掩盖调用方 bug)；
  2. N>=2 才 into_partitions，N=1/None 原样(串行基线)；
  3. requested/actual 两个诚实指标(actual=真实 num_partitions，读不到给 None)。
不碰 ffprobe/ffmpeg spawn 与转码逻辑(那是后续单独步，设计裁定 2026-07-25 口径)。
"""
from __future__ import annotations

from typing import Any


def validate_object_partitions(object_partitions: int | None) -> None:
    """object_partitions 语义门禁：None/省略=不分区(串行基线)；1=显式串行(不分区)；
    >=2=分区并行；<1(0/负)=非法 → loud-fail。放在 read_lance 之前，坏参数早炸。"""
    if object_partitions is not None and object_partitions < 1:
        raise ValueError(f"object_partitions 须 >=1(1=串行,不分区): {object_partitions}")


def object_parallel_info(obj_df: Any, requested: int | None) -> dict[str, Any]:
    """对象层并行 requested/actual 指标(actual=真实 num_partitions，读不到给 None)。"""
    try:
        actual = obj_df.num_partitions()
    except Exception:
        actual = None
    return {"object_partitions_requested": requested, "object_partitions_actual": actual}


def apply_object_partitions(obj_df: Any, object_partitions: int | None):
    """按语义分区并返回 (df, info)：N>=2 才 into_partitions；N=1/None 原样(串行)。
    校验须由 validate_object_partitions 前置(调用方在 read 前 loud-fail)。"""
    if object_partitions and object_partitions > 1:
        obj_df = obj_df.into_partitions(object_partitions)
    return obj_df, object_parallel_info(obj_df, object_partitions)


def detect_cpu_budget() -> int:
    """当前核预算：Ray 已初始化取 cluster CPU(strict 模式=ray_num_cpus,与标定口径一致),
    否则 os.cpu_count()。ray 惰性导入,不引入硬依赖(纯 helper 测试不触及此函数)。"""
    try:
        import ray
        if ray.is_initialized():
            n = int(ray.cluster_resources().get("CPU", 0) or 0)
            if n >= 1:
                return n
    except Exception:
        pass
    import os
    return os.cpu_count() or 8


def resolve_object_partitions(object_partitions: int | None, count: int, arch: str | None = None) -> int | None:
    """对象层分区数决议：显式(caller 传入非 None)恒优先;否则 apply 授权时用标定规则
    (object_partitions_media_v1,N=min(对象数,cpu));apply 关或未授权 → None(串行基线)。永不抛。"""
    if object_partitions is not None:
        return object_partitions
    try:
        from runner.parallelism_apply import resolve_object_partitions_default
        return resolve_object_partitions_default(count, cpu=detect_cpu_budget(), arch=arch)
    except Exception:  # noqa: BLE001 — apply 坏了不能坏跑数
        return None
