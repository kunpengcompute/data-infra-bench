"""并行度策略:离线画像标定 → 运行前静态推导(非模态常数表、非运行时闭环)。

设计口径(设计裁定 2026-07-22 review 通过,三层边界):
- **语义不变式(invariants,不可违反)**:轴必须适用、value>=1、actor 总数 ≤ cpu_budget。
  override 违反 → 报错,绝不静默 clamp。
- **性能建议(recommendations,可被显式 sweep override 超过)**:barrier 推荐 N=1、USL N* 上限。
  推导命中 → source=derived;sweep 超过 → source=override + exceeds_structural_recommendation=True + warning。
- **标定证据+作用域(scope)**:每条推导规则的常数来自 P-1 画像,带 engine/arch/cpu_budget_range;
  跨 scope → 保守回退 + warning(防 peak_n_cap 变隐藏死常数)。

主轴由 **pipeline 结构 + 算子 resource_shape** 决定;模态只贡献标定常数(单位/每分区工作量)。
本模块**纯逻辑**:load/schema 校验在外层(load_parallelism_policy),resolve_parallelism 无 IO/无全局态,
只吃归一化后的 PipelineSpec + 注入的 ParallelismPolicy → 可稳定单测(.venv)。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping


# ─────────────────────────── 枚举 ───────────────────────────
class Axis(str, Enum):
    INTO_PARTITIONS = "into_partitions"
    UDF_CONCURRENCY = "udf_concurrency"
    FANOUT_PARTITIONS = "fanout_partitions"
    NONE = "none"


class WorkloadKind(str, Enum):
    """结构化负载类型:规则按 kind 匹配,避免把一条曲线的常数套给不同结构(设计裁定 2026-07-25)。"""
    KEYFRAME_FRAMES = "keyframe_frames"      # 视频 keyframe 抽帧(PyAV 解码)
    PHYSICAL_SEGMENTS = "physical_segments"  # ffmpeg 物理切片(audio 段 / scene-split 场景)
    VECTOR_EMIT = "vector_emit"              # 纯向量/模型发射(如 vectorize),无域专属重算子
    BARRIER = "barrier"                      # 全局 shuffle/去重结构
    GENERIC_ROW = "generic_row"              # 通用逐行 mapper/filter(未标定 → 保守回退)
    MEDIA_OBJECT = "media_object"            # 两层媒体**对象层**(转码/探测等媒体子进程,消 object_stage 串行地板)


class Engine(str, Enum):
    DAFT_RAY = "daft_ray"
    DATAJUICER_NATIVE = "datajuicer_native"


class Unit(str, Enum):
    ROWS = "rows"
    OBJECTS = "objects"
    FRAMES = "frames"
    SEGMENTS = "segments"
    WORK_UNITS = "work_units"


class Source(str, Enum):
    MANIFEST = "manifest"
    ESTIMATED = "estimated"
    UNKNOWN = "unknown"


class DecisionSource(str, Enum):
    HARD_INVARIANT = "hard_invariant"
    OVERRIDE = "override"
    DERIVED = "derived"
    SYSTEM_DEFAULT = "system_default"


class RuleStatus(str, Enum):
    ACTIVE = "active"
    DRAFT = "draft"


class StageKind(str, Enum):
    SINGLE_LAYER = "single_layer"
    TWO_LAYER_FANOUT = "two_layer_fanout"
    TWO_LAYER_OBJECT = "two_layer_object"  # 两层媒体的对象层(fanout 之前,into_partitions 轴)


# ─────────────────────────── 归一化输入类型 ───────────────────────────
@dataclass(frozen=True)
class ResourceShape:
    tags: tuple[str, ...] = ()  # 如 ("cpu","io") / ("model",) / ("gpu",)

    def has(self, tag: str) -> bool:
        return tag in self.tags


@dataclass(frozen=True)
class OperatorSpec:
    dj_ops: str
    category: str  # mapper|filter|deduplicator|join|structural|sink
    resource_shape: ResourceShape = ResourceShape()
    is_vector_emit: bool = False


@dataclass(frozen=True)
class PipelineSpec:
    """归一化后的 pipeline(resolver 只吃它,不解析裸 dict)。is_two_layer 由外层按模态/结构定。

    two_layer_stage:两层管线有两个并行决策点——对象层(object,into_partitions 轴)与
    fanout 层(fanout,fanout_partitions 轴)。caller 声明跑的是哪一段;None/未声明=fanout(既有行为,
    保持向后兼容)。单层此字段无意义。"""
    ops: tuple[OperatorSpec, ...]
    is_two_layer: bool = False
    two_layer_stage: str | None = None


@dataclass(frozen=True)
class DataSize:
    unit: Unit
    value: int | None
    source: Source

    def __post_init__(self) -> None:
        if self.value is not None and self.value < 0:
            raise ValueError(f"DataSize.value 须 >=0 或 None: {self.value}")
        if self.source is Source.UNKNOWN and self.value is not None:
            raise ValueError("source=unknown 时 value 必须为 None")
        if self.source is not Source.UNKNOWN and self.value is None:
            raise ValueError(f"source={self.source} 时 value 不可为 None")


@dataclass(frozen=True)
class ParallelismOverride:
    axis: Axis
    value: int
    purpose: str = "sweep"

    def __post_init__(self) -> None:
        if self.value < 1:
            raise ValueError(f"override.value 须 >=1: {self.value}")


@dataclass(frozen=True)
class ParallelismDecision:
    axis: Axis
    value: int | None            # axis=none 时允许 None(system default 语义完整)
    source: DecisionSource
    rule_id: str
    stage_kind: StageKind
    inputs: Mapping[str, Any]
    constraints: Mapping[str, Any]
    reason: str
    guards_applied: tuple[str, ...] = ()
    recommendations_applied: tuple[str, ...] = ()
    exceeds_structural_recommendation: bool = False
    warnings: tuple[str, ...] = ()


# ─────────────────────────── 策略(标定证据)类型 ───────────────────────────
@dataclass(frozen=True)
class Scope:
    engine: str | None = None
    arch: str | None = None
    cpu_budget_range: tuple[int, int] | None = None

    def matches(self, engine: str, arch: str | None, cpu_budget: int) -> bool:
        if self.engine is not None and self.engine != engine:
            return False
        # arch 收严:规则限定了 arch,但 caller arch 未知/不同 → 不命中(不能拿 arm64 标定套未知机)。
        if self.arch is not None and self.arch != arch:
            return False
        if self.cpu_budget_range is not None:
            lo, hi = self.cpu_budget_range
            if not (lo <= cpu_budget <= hi):
                return False
        return True


@dataclass(frozen=True)
class DerivationRule:
    rule_id: str
    axis: Axis
    input_unit: Unit
    units_per_partition: int | None
    cpu_cap: bool
    min_value: int
    peak_n_cap: int | None
    status: RuleStatus
    scope: Scope
    workload_kind: "WorkloadKind | None" = None  # None=不限结构(旧规则兼容);设了则只匹配该结构
    evidence: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Recommendation:
    rule_id: str
    kind: str            # "barrier_n1" | "usl_peak_cap"
    forces_value: int | None
    peak_cap: int | None
    status: RuleStatus
    scope: Scope
    evidence: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Invariants:
    min_value: int = 1
    enforce_actor_total_cap: bool = True   # mapper_pools * udf_concurrency <= cpu_budget


@dataclass(frozen=True)
class ParallelismPolicy:
    version: str
    invariants: Invariants
    recommendations: tuple[Recommendation, ...]
    rules: tuple[DerivationRule, ...]
    unknown_size_default: int
    unknown_size_default_kind: str = "conservative_bootstrap"


# ─────────────────────────── 轴分类器(结构 → 轴) ───────────────────────────
# barrier:全局 shuffle/去重类(结构性性能边界)。ad_index_lookup_join 是查表 join,非 barrier。
_BARRIER_OPS = frozenset({
    "anti_join", "document_deduplicator", "document_minhash_deduplicator", "image_deduplicator",
})
_BARRIER_CATEGORIES = frozenset({"deduplicator"})


def _is_barrier(op: OperatorSpec) -> bool:
    return op.category in _BARRIER_CATEGORIES or op.dj_ops in _BARRIER_OPS


def _is_concurrable_mapper(op: OperatorSpec) -> bool:
    # 与 phase2_axis 同口径:mapper ∧ 非 vector-emit ∧ resource_shape 无 model
    return op.category == "mapper" and not op.is_vector_emit and not op.resource_shape.has("model")


# 域专属重算子:标记非"通用可扩展"结构(PDF 解析/OCR、媒体解码、AD 传感对齐等)。
# 其扩展行为与 vectorize 标定不同 → 不归 vector_emit,不套用 vectorize 的 into 常数(设计裁定 2026-07-25)。
_DOMAIN_HEAVY_MARKERS = ("pdf_", "ocr", "table_extract", "video_", "audio_", "ffmpeg",
                         "sensor", "nusc", "extract_frames", "decode", "keyframe", "ad_index")


def _single_layer_workload_kind(spec: PipelineSpec) -> "WorkloadKind":
    """单层结构 → workload_kind(barrier > vector_emit > generic_row)。两层由 caller 声明。"""
    if any(_is_barrier(o) for o in spec.ops):
        return WorkloadKind.BARRIER
    has_vec = any(o.is_vector_emit or o.resource_shape.has("model") for o in spec.ops)
    domain_heavy = any(any(m in o.dj_ops for m in _DOMAIN_HEAVY_MARKERS) for o in spec.ops)
    if has_vec and not domain_heavy:
        return WorkloadKind.VECTOR_EMIT   # 纯向量(vectorize):无 pdf/媒体/AD 域专属重算子
    return WorkloadKind.GENERIC_ROW       # pdf/ad/laion 等:未按此结构标定 → resolver 保守回退


@dataclass(frozen=True)
class AxisClassification:
    axis: Axis                       # primary(默认推导用的主轴)
    applicable_axes: tuple[Axis, ...]  # 该 pipeline 结构上适用的全部轴(override 须落在此集内)
    stage_kind: StageKind
    flags: tuple[str, ...]
    ambiguous: bool
    concurrable_mapper_pools: int
    reason: str
    workload_kind: "WorkloadKind | None" = None  # 结构化负载类型(两层由 caller 声明 keyframe/segments)


def classify_axis(spec: PipelineSpec, engine: Engine) -> AxisClassification:
    """纯结构分类:pipeline 结构/resource_shape → (primary 主轴, applicable 适用集)。模态不参与。

    v1 主轴口径(defensible,不靠成本 profiling):
    - two-layer → fanout_partitions(支配阶段唯一)。
    - 单层 → **into_partitions 为默认主轴**(通用数据并行轴,永远适用);udf_concurrency 是需
      profiling 确认 GIL-bound 的**优化轴**,不在结构分类里自动选主(避免给 vectorize 这类
      CPU-bound 误选),但若含可并发 mapper 则进 applicable_axes,允许 sweep override / 标定规则启用。
    - barrier 只打 flag(不改轴),由推导阶段的 barrier 建议把 N 卡到 1。
    """
    if spec.is_two_layer:
        # 两层有两个决策点:对象层(object,into_partitions)与 fanout 层(fanout,fanout_partitions)。
        # workload_kind 由 caller 声明(空 spec 无法结构判定);resolver 用 caller 传入的 override。
        if spec.two_layer_stage == "object":
            return AxisClassification(
                Axis.INTO_PARTITIONS, (Axis.INTO_PARTITIONS,), StageKind.TWO_LAYER_OBJECT,
                ("two_layer", "object_stage"), False, 0,
                "two-layer 对象层数据并行(into_partitions,消 object_stage 串行地板)", workload_kind=None)
        return AxisClassification(
            Axis.FANOUT_PARTITIONS, (Axis.FANOUT_PARTITIONS,), StageKind.TWO_LAYER_FANOUT,
            ("two_layer",), False, 0, "two-layer 媒体 fanout 阶段为支配旋钮", workload_kind=None)

    flags: list[str] = []
    barrier = any(_is_barrier(o) for o in spec.ops)
    if barrier:
        flags.append("barrier_present")
    pools = sum(1 for o in spec.ops if _is_concurrable_mapper(o))
    applicable = [Axis.INTO_PARTITIONS]
    if pools > 0 and engine is Engine.DAFT_RAY:
        flags.append("has_concurrable_mappers")
        applicable.append(Axis.UDF_CONCURRENCY)
    kind = _single_layer_workload_kind(spec)
    reason = f"单层默认数据并行主轴=into_partitions(结构={kind.value})" \
        + ("；含 barrier→推导阶段卡 N=1" if barrier else "") \
        + (f"；{pools} 可并发 mapper→udf_concurrency 为适用优化轴(待标定/可 override)" if pools else "")
    return AxisClassification(
        Axis.INTO_PARTITIONS, tuple(applicable), StageKind.SINGLE_LAYER,
        tuple(flags), False, pools, reason, workload_kind=kind)


# ─────────────────────────── 纯 resolver ───────────────────────────
def _clamp(n: int, lo: int, hi: int | None) -> int:
    n = max(n, lo)
    if hi is not None:
        n = min(n, hi)
    return n


def _active_rules(policy: ParallelismPolicy, axis: Axis, engine: str, arch: str | None,
                  cpu_budget: int, kind: "WorkloadKind | None") -> list[DerivationRule]:
    # 按 axis + scope + **workload_kind** 收候选:规则限定了 kind 而 pipeline 结构不同 → 不命中
    # (避免把 vectorize 曲线常数套给 pdf/ad;keyframe 常数套给 scene-split)。
    return [r for r in policy.rules
            if r.axis == axis and r.status is RuleStatus.ACTIVE
            and r.scope.matches(engine, arch, cpu_budget)
            and (r.workload_kind is None or kind is None or r.workload_kind == kind)]


def _barrier_recommendation(policy: ParallelismPolicy, engine: str, arch: str | None,
                            cpu_budget: int) -> Recommendation | None:
    for rec in policy.recommendations:
        if rec.kind == "barrier_n1" and rec.status is RuleStatus.ACTIVE \
                and rec.scope.matches(engine, arch, cpu_budget):
            return rec
    return None


def resolve_parallelism(
    pipeline: PipelineSpec,
    data_size: DataSize,
    cpu_budget: int,
    policy: ParallelismPolicy,
    *,
    engine: Engine = Engine.DAFT_RAY,
    arch: str | None = None,
    override: ParallelismOverride | None = None,
    workload_kind: "WorkloadKind | None" = None,
) -> ParallelismDecision:
    """静态推导单个支配阶段的并行度决策(v1 只返回一个 Decision,带 stage_kind)。

    workload_kind:两层 fanout 由 caller 声明(keyframe_frames/physical_segments);单层由 classify 定。
    """
    if cpu_budget < 1:
        raise ValueError(f"cpu_budget 须 >=1: {cpu_budget}")
    cls = classify_axis(pipeline, engine)
    axis, stage = cls.axis, cls.stage_kind
    kind = workload_kind or cls.workload_kind   # caller 声明优先(两层);否则用结构分类(单层)
    inputs: dict[str, Any] = {"cpu_budget": cpu_budget, "data_unit": data_size.unit.value,
                              "data_value": data_size.value, "engine": engine.value, "arch": arch,
                              "workload_kind": kind.value if kind else None}
    eng = engine.value

    def _sys_default(reason: str, warns: tuple[str, ...]) -> ParallelismDecision:
        return ParallelismDecision(axis, None, DecisionSource.SYSTEM_DEFAULT, "system_default",
                                   stage, inputs, {}, reason, warnings=warns)

    if cls.ambiguous:
        return _sys_default("多候选轴无法唯一判定 → 交系统默认(不静默按顺序选)",
                            ("ambiguous_axis",))
    if axis is Axis.NONE:
        return ParallelismDecision(axis, None, DecisionSource.SYSTEM_DEFAULT, "no_axis",
                                   stage, inputs, {}, "无适用并行轴")

    barrier = "barrier_present" in cls.flags
    barrier_rec = _barrier_recommendation(policy, eng, arch, cpu_budget) if barrier else None

    # ── 1) 显式 override(sweep):须落在 applicable_axes;查不变式违反即报错;合法则取,超建议打标 ──
    if override is not None:
        if override.axis not in cls.applicable_axes:
            raise ValueError(
                f"override.axis={override.axis.value} 不在适用轴集 "
                f"{[a.value for a in cls.applicable_axes]}(非法 override)")
        if override.value < policy.invariants.min_value:
            raise ValueError(f"override.value {override.value} < 不变式 min {policy.invariants.min_value}")
        if override.axis is Axis.UDF_CONCURRENCY and policy.invariants.enforce_actor_total_cap:
            total = cls.concurrable_mapper_pools * override.value
            if total > cpu_budget:
                raise ValueError(
                    f"override 违反 actor 总数不变式:pools({cls.concurrable_mapper_pools})×conc"
                    f"({override.value})={total} > cpu_budget({cpu_budget})(会挤爆集群,拒绝)")
        exceeds = bool(barrier_rec and override.value > (barrier_rec.forces_value or 1))
        warns = ("override_exceeds_barrier_recommendation",) if exceeds else ()
        return ParallelismDecision(
            override.axis, override.value, DecisionSource.OVERRIDE, "explicit_override", stage,
            {**inputs, "primary_axis": axis.value, "applicable_axes": [a.value for a in cls.applicable_axes]},
            {"invariant_min": policy.invariants.min_value}, f"显式 override(purpose={override.purpose})",
            recommendations_applied=(barrier_rec.rule_id,) if barrier_rec else (),
            exceeds_structural_recommendation=exceeds, warnings=warns)

    # ── 2) barrier 建议(性能,非不变式):推导命中 → 强制 N=1,source=derived ──
    if barrier_rec is not None:
        v = _clamp(barrier_rec.forces_value or 1, policy.invariants.min_value, cpu_budget)
        return ParallelismDecision(
            axis, v, DecisionSource.DERIVED, barrier_rec.rule_id, stage, inputs,
            {"forces_value": barrier_rec.forces_value}, "支配性全局 barrier → 推荐 N=1(可被 sweep override 超过)",
            recommendations_applied=(barrier_rec.rule_id,))

    # ── 3) 静态推导默认(active 规则 + scope + input_unit 消歧 + 数据量) ──
    cands = _active_rules(policy, axis, eng, arch, cpu_budget, kind)
    if not cands:
        return _sys_default(
            f"轴 {axis.value} 无 active 且 scope/结构({kind.value if kind else '?'})匹配的规则"
            f"(未标定/跨 scope)→ 系统默认", ("no_active_rule",))
    # 同轴同 scope 可并存多条不同 input_unit 的 active 规则(audio=segments / video=objects)→ 按数据单位消歧
    unit_cands = [r for r in cands if r.input_unit == data_size.unit]
    if not unit_cands:
        return _sys_default(
            f"数据单位 {data_size.unit.value} 无匹配 input_unit 的 active 规则"
            f"(现有 {[r.input_unit.value for r in cands]})→ 系统默认", ("unit_mismatch",))
    if len(unit_cands) > 1:
        # v1 不做隐式优先级:同 input_unit 多条 active 规则同时命中 = 配置歧义 → 系统默认(不静默取第一条)
        return _sys_default(
            f"轴 {axis.value} 有 {len(unit_cands)} 条同 input_unit={data_size.unit.value} 的 active 规则命中 scope("
            f"{[r.rule_id for r in unit_cands]})→ 歧义,拒绝隐式优先,交系统默认",
            ("ambiguous_active_rules",))
    rule = unit_cands[0]
    if data_size.source is Source.UNKNOWN:
        v = _clamp(policy.unknown_size_default, policy.invariants.min_value, cpu_budget)
        return ParallelismDecision(
            axis, v, DecisionSource.DERIVED, rule.rule_id, stage, inputs,
            {"unknown_size_default": policy.unknown_size_default,
             "kind": policy.unknown_size_default_kind, "cpu_cap": cpu_budget},
            f"缺数据统计量 → 保守默认 {policy.unknown_size_default}(cpu 封顶)",
            warnings=("unknown_data_size",))

    upp = rule.units_per_partition
    if not upp or upp < 1:
        return _sys_default(f"规则 {rule.rule_id} 无有效 units_per_partition → 系统默认", ("uncalibrated_rule",))
    raw = math.ceil((data_size.value or 0) / upp)
    hi = cpu_budget if rule.cpu_cap else None
    if rule.peak_n_cap is not None:
        hi = rule.peak_n_cap if hi is None else min(hi, rule.peak_n_cap)
    v = _clamp(raw, rule.min_value, hi)
    return ParallelismDecision(
        axis, v, DecisionSource.DERIVED, rule.rule_id, stage, inputs,
        {"units_per_partition": upp, "input_unit": rule.input_unit.value,
         "cpu_cap": cpu_budget if rule.cpu_cap else None, "peak_n_cap": rule.peak_n_cap,
         "min": rule.min_value},
        f"ceil({data_size.value}/{upp})={raw}"
        + (f", cap→{v}" if v != raw else "") + f"(单位={rule.input_unit.value})",
        recommendations_applied=())


# ─────────────────────────── 外层:load(IO+schema 校验)/ 归一化(registry→PipelineSpec) ───────────────────────────
_DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "configs" / "parallelism_policy.json"


def _scope_from(d: Mapping[str, Any]) -> Scope:
    rng = d.get("cpu_budget_range")
    return Scope(engine=d.get("engine"), arch=d.get("arch"),
                 cpu_budget_range=(int(rng[0]), int(rng[1])) if rng else None)


def load_parallelism_policy(path: str | Path | None = None) -> ParallelismPolicy:
    """读 + schema 校验 parallelism_policy.json → 强类型 ParallelismPolicy(外层,有 IO)。

    校验失败(缺字段/非法枚举/非法值)即 raise —— resolver 只吃校验过的 policy。
    """
    p = Path(path) if path else _DEFAULT_POLICY_PATH
    doc = json.loads(p.read_text(encoding="utf-8"))
    # 真 schema 校验(不只顶层):有 jsonschema 就按 schema 文件全量校验;缺则 loud 提示装。
    schema_path = p.parent / "parallelism_policy.schema.json"
    if schema_path.exists():
        try:
            import jsonschema
        except ImportError as exc:  # 不静默降级成"只查顶层"
            raise RuntimeError(
                "校验 parallelism_policy 需 jsonschema(pip install jsonschema);"
                "不接受只查顶层字段的伪校验") from exc
        jsonschema.validate(doc, json.loads(schema_path.read_text(encoding="utf-8")))
    for k in ("version", "invariants", "unknown_size_default", "recommendations", "rules"):
        if k not in doc:
            raise ValueError(f"parallelism_policy 缺字段: {k}")

    def _require_active_provenance(entries: list, label: str) -> None:
        # active 规则/建议必须带 evidence.run + evidence.sha(provenance 强制;draft 豁免)。
        for e in entries:
            if e.get("status") == "active":
                ev = e.get("evidence") or {}
                miss = [k for k in ("run", "sha") if not ev.get(k)]
                if miss:
                    raise ValueError(f"active {label} {e.get('rule_id')!r} 缺 evidence.{'/'.join(miss)}(标定证据强制)")
    _require_active_provenance(doc["rules"], "rule")
    _require_active_provenance(doc["recommendations"], "recommendation")
    inv = doc["invariants"]
    invariants = Invariants(min_value=int(inv.get("min_value", 1)),
                            enforce_actor_total_cap=bool(inv.get("enforce_actor_total_cap", True)))
    if invariants.min_value < 1:
        raise ValueError("invariants.min_value 须 >=1")
    usd = doc["unknown_size_default"]
    recs = tuple(
        Recommendation(
            rule_id=r["rule_id"], kind=r["kind"],
            forces_value=r.get("forces_value"), peak_cap=r.get("peak_cap"),
            status=RuleStatus(r.get("status", "draft")), scope=_scope_from(r.get("scope") or {}),
            evidence=r.get("evidence") or {})
        for r in doc["recommendations"])
    rules = tuple(
        DerivationRule(
            rule_id=r["rule_id"], axis=Axis(r["axis"]), input_unit=Unit(r["input_unit"]),
            units_per_partition=r.get("units_per_partition"), cpu_cap=bool(r.get("cpu_cap", True)),
            min_value=int(r.get("min_value", 1)), peak_n_cap=r.get("peak_n_cap"),
            status=RuleStatus(r.get("status", "draft")), scope=_scope_from(r.get("scope") or {}),
            workload_kind=WorkloadKind(r["workload_kind"]) if r.get("workload_kind") else None,
            evidence=r.get("evidence") or {})
        for r in doc["rules"])
    return ParallelismPolicy(
        version=str(doc["version"]), invariants=invariants, recommendations=recs, rules=rules,
        unknown_size_default=int(usd["value"]),
        unknown_size_default_kind=str(usd.get("kind", "conservative_bootstrap")))


def pipeline_spec_from_steps(steps, *, is_two_layer: bool = False, catalog=None) -> PipelineSpec:
    """把 task pipeline 的 dict 步骤归一化为 PipelineSpec(外层:读 registry/catalog + vector-emit 集合)。

    is_two_layer 由调用方按 task 模态/runner 决定(不在此瞎猜)。resolver 只吃归一化结果。
    """
    from registry import OPERATOR_CATALOG, step_dj_ops
    from ops.vectorize_ops import VECTOR_EMIT_OPS
    cat = catalog if catalog is not None else OPERATOR_CATALOG
    ops: list[OperatorSpec] = []
    for s in (steps or []):
        dj = step_dj_ops(s)
        if not dj:
            continue
        meta = cat.get(dj)
        cate = getattr(meta, "category", s.get("category", "unknown")) if meta else s.get("category", "unknown")
        rshape = tuple(getattr(meta, "resource_shape", ()) or ()) if meta else ()
        ops.append(OperatorSpec(dj_ops=dj, category=cate, resource_shape=ResourceShape(tuple(rshape)),
                                is_vector_emit=dj in VECTOR_EMIT_OPS))
    return PipelineSpec(ops=tuple(ops), is_two_layer=is_two_layer)
