"""P2-apply 门控:并行度策略推荐**接管缺省并行度**。**默认开**(active 标定规则的 derived 推荐生效)。

口径:只有 **active 且结构匹配**的规则给出 derived 推荐才接管;未标定结构(generic_row/keyframe draft)→ system_default,不接管。
**显式 task/sweep 参数恒优先、可回退**。env `VOLC_PARALLELISM_APPLY`:未设/空/"all"=开;"off"/"none"/"0"/"false"/"no"=显式关;逗号列表=只对这些 rule_id 开。

纯逻辑 + 一处 env 读取;永不抛(apply 坏了不能坏跑数)。与 shadow(观测)分开:shadow 只记录,apply 才改 profile。
"""
from __future__ import annotations

import os
from typing import Any, Mapping

# 轴 → cluster_profile 键;udf_concurrency 走 env(VOLC_UDF_CONCURRENCY),非 profile 键 → 不由本层接管
_AXIS_KEY: dict[str, str | None] = {
    "into_partitions": "into_partitions",
    "fanout_partitions": "fanout_partitions",
    "udf_concurrency": None,
}


def apply_enabled_rules(env: str | None = None) -> frozenset[str] | str:
    """解析 apply 授权。**默认开**(所有 active 规则的 derived 推荐接管缺省并行度)。

    `VOLC_PARALLELISM_APPLY`:未设/"all"→"all"(默认开);"off"/"none"/"0"/"false"/"no"→frozenset()(显式关);
    否则逗号分隔 rule_id 集合(只对这些规则开)。显式 task/sweep 参数恒优先、可回退,故默认开是安全的。
    """
    raw = (env if env is not None else os.environ.get("VOLC_PARALLELISM_APPLY", "")).strip()
    if raw.lower() in ("off", "none", "0", "false", "no"):
        return frozenset()
    if not raw or raw.lower() == "all":
        return "all"
    return frozenset(x.strip() for x in raw.split(",") if x.strip())


def apply_parallelism(
    cluster_profile: Mapping[str, Any] | None,
    recommended: Mapping[str, Any] | None,
    *,
    enabled: "frozenset[str] | str | None" = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按授权决定是否用策略推荐接管默认值。返回 (new_profile, decision)。永不抛。

    优先级:显式已设 > 授权规则的 derived 推荐 > 不动(observe/fallback)。
    ``recommended`` = shadow 的 ``recommended`` dict(axis/value/source/rule_id)。
    """
    prof = dict(cluster_profile or {})
    rec = dict(recommended or {})
    axis, val, src, rule = rec.get("axis"), rec.get("value"), rec.get("source"), rec.get("rule_id")
    key = _AXIS_KEY.get(axis) if axis is not None else None
    en = enabled if enabled is not None else apply_enabled_rules()

    def _dec(mode: str, note: str) -> dict[str, Any]:
        return {"axis": axis, "profile_key": key, "rule_id": rule, "recommended_value": val,
                "applied_value": prof.get(key) if key else None, "mode": mode, "note": note}

    if key is None:
        return prof, _dec("skip", f"轴 {axis} 非 cluster_profile 键(如 udf 走 env)→ apply 不接管")
    if prof.get(key) is not None:
        return prof, _dec("explicit_kept", "显式 task/sweep 参数已设 → 恒优先,不接管")
    authorized = (en == "all") or (isinstance(en, (set, frozenset)) and rule in en)
    if not authorized:
        return prof, _dec("observe_only", f"规则 {rule} 未授权 apply(shadow 观测,未接管)")
    if src != "derived" or not isinstance(val, int) or val < 1:
        return prof, _dec("observe_only", f"推荐非 derived 有效值(source={src},value={val})→ 不接管")
    prof[key] = val
    return prof, _dec("applied", f"策略接管默认 {key}={val}(rule={rule};显式参数缺省时生效)")


def resolve_fanout_default(unit: str, count: int, cpu: int | None = None,
                           arch: str | None = None, workload_kind: str | None = None) -> int | None:
    """两层 media fanout 缺省:apply 授权且**该结构有 active 标定规则** → 返回 derived 值,否则 None。

    调用方必须声明 `workload_kind`(keyframe_frames / physical_segments)——resolver 按结构匹配:
    - audio/scene-split=physical_segments → media_fanout_audio_v1 / media_fanout_video_segments_v1;
    - keyframe 抽帧=keyframe_frames → media_fanout_video_v1(当前 draft,无 keyframe 证据 → 返回 None,调用方回落启发式,不臆造常数)。
    显式 `--fanout-partitions` 仍在调用方优先。永不抛。
    """
    try:
        en = apply_enabled_rules()
        if not en:
            return None
        from runner.parallelism_policy import (DataSize, PipelineSpec, Source, Unit, WorkloadKind,
                                               load_parallelism_policy, resolve_parallelism)
        kind = WorkloadKind(workload_kind) if workload_kind else None
        dec = resolve_parallelism(
            PipelineSpec((), is_two_layer=True),
            DataSize(Unit(unit), int(count), Source.MANIFEST),
            int(cpu or os.cpu_count() or 8), load_parallelism_policy(), arch=arch, workload_kind=kind)
        authorized = (en == "all") or (isinstance(en, (set, frozenset)) and dec.rule_id in en)
        if authorized and dec.source.value == "derived" and isinstance(dec.value, int) and dec.value >= 1:
            return dec.value
    except Exception:  # noqa: BLE001 — apply 坏了不能坏跑数
        pass
    return None


def resolve_object_partitions_default(count: int, cpu: int | None = None,
                                      arch: str | None = None) -> int | None:
    """两层 media **对象层** into_partitions 缺省:apply 授权且 object_partitions_media_v1 active
    → 返回 derived N(标定 N=min(对象数,cpu));否则 None(调用方保持串行基线或回落启发式)。

    对象层是 into_partitions 轴在两层对象阶段的实例(非 fanout);resolver 用 two_layer_stage='object'
    路由到 into_partitions + workload_kind=media_object。显式 `--object-partitions` 仍在调用方优先。永不抛。
    """
    try:
        en = apply_enabled_rules()
        if not en:
            return None
        from runner.parallelism_policy import (DataSize, PipelineSpec, Source, Unit, WorkloadKind,
                                               load_parallelism_policy, resolve_parallelism)
        dec = resolve_parallelism(
            PipelineSpec((), is_two_layer=True, two_layer_stage="object"),
            DataSize(Unit.OBJECTS, int(count), Source.MANIFEST),
            int(cpu or os.cpu_count() or 8), load_parallelism_policy(), arch=arch,
            workload_kind=WorkloadKind.MEDIA_OBJECT)
        authorized = (en == "all") or (isinstance(en, (set, frozenset)) and dec.rule_id in en)
        if authorized and dec.source.value == "derived" and isinstance(dec.value, int) and dec.value >= 1:
            return dec.value
    except Exception:  # noqa: BLE001 — apply 坏了不能坏跑数
        pass
    return None
