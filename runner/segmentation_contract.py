"""
Segmentation spec + 派生层 parity 契约（L1 / Q7 三把硬锁）。

**纯 stdlib，不依赖 daft/lance/ffmpeg**，锁定 audio/video 两层表
（media_objects → media_segments / video_frames）的跨引擎、跨架构可比性：

- 硬锁 1（spec 共享）：抽帧/切片策略是**固定声明的 spec**，两引擎两机必须用同一份；
  `spec_fingerprint` 进同源证明，展开倍率不锁则对比作废。
- 硬锁 2（锚点分层）：同源锚在**对象层**（`canonical_contract.checksum_rollup`，见 media_objects）；
  派生层锚在**「对象 + spec 计算出的切分计划」**（`segment_plan_fingerprint`），
  **不锚帧字节**——ffmpeg/decoder 在 ARM/x86 抽帧字节不保证逐字节一致。
- 硬锁 3（语义比对）：派生特征（检测框数、embedding、SNR、时长…）跨引擎/跨架构
  只做**语义比对**（计数/标量容差/向量余弦），`compare_derived_semantic` 强制此口径，
  杜绝 byte-exact 假阴性。

可 plan 的策略（仅凭 duration_ms + spec 即确定，跨引擎跨架构一致）：
  uniform_fps / fixed_count / fixed_interval_ms / whole。
不可 plan 的策略：keyframe（依赖解码后的 GOP，无法从 duration 预先计算）——
  它只能记录 spec 指纹 + 派生层走语义比对，不能用切分计划做同源判定。

契约定义见 configs/ 下的验收配置。

配套：runner/canonical_contract.py（对象层同源）。
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Mapping

_FS = "\x1f"
_RS = b"\x1e"

# 可从 duration+spec 确定性计算切分计划的策略
_PLANNABLE = {"uniform_fps", "fixed_count", "fixed_interval_ms", "whole"}
# 依赖解码流、无法预先 plan 的策略
_NON_PLANNABLE = {"keyframe"}
_KNOWN_STRATEGIES = _PLANNABLE | _NON_PLANNABLE


def normalize_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """规范化 spec（校验 strategy + 数值类型），供稳定指纹与 plan 使用。"""
    strat = spec.get("strategy")
    if strat not in _KNOWN_STRATEGIES:
        raise ValueError(f"unknown segmentation strategy: {strat!r} (known={sorted(_KNOWN_STRATEGIES)})")
    out: dict[str, Any] = {"strategy": strat}
    if strat == "uniform_fps":
        fps = float(spec["fps"])
        if fps <= 0:
            raise ValueError("uniform_fps requires fps > 0")
        out["fps"] = fps
    elif strat == "fixed_count":
        n = int(spec["count"])
        if n <= 0:
            raise ValueError("fixed_count requires count > 0")
        out["count"] = n
    elif strat == "fixed_interval_ms":
        iv = int(spec["interval_ms"])
        if iv <= 0:
            raise ValueError("fixed_interval_ms requires interval_ms > 0")
        out["interval_ms"] = iv
    # whole / keyframe 无额外参数
    return out


def spec_fingerprint(spec: Mapping[str, Any]) -> str:
    """spec 指纹（硬锁 1）：规范化后 sha256(canonical json)。两机两引擎同 spec → 同指纹。"""
    canon = json.dumps(normalize_spec(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def is_plannable(spec: Mapping[str, Any]) -> bool:
    """该 spec 能否仅凭 duration 确定性计算切分计划（keyframe 不能）。"""
    return normalize_spec(spec)["strategy"] in _PLANNABLE


def plan_segments(duration_ms: int | float, spec: Mapping[str, Any]) -> list[dict[str, int]]:
    """由 duration_ms + spec 确定性计算切分/抽帧计划（硬锁 2 的基础）。

    返回 [{segment_index, start_ms, end_ms}, ...]，与解码器/引擎/架构无关。
    - uniform_fps：帧在 i/fps 秒处（瞬时，start==end），n = floor(dur_s * fps)。
    - fixed_count：N 帧，中点采样 start = round((i+0.5)*dur/N)（瞬时）。
    - fixed_interval_ms：按区间切片 [k*iv, min((k+1)*iv, dur))，n = ceil(dur/iv)。
    - whole：整段一片 [0, dur)。
    非 plannable（keyframe）抛错。
    """
    s = normalize_spec(spec)
    dur = int(duration_ms)
    if dur < 0:
        raise ValueError(f"duration_ms must be >= 0, got {dur}")
    strat = s["strategy"]
    if strat not in _PLANNABLE:
        raise ValueError(f"strategy {strat!r} is not plannable (decoder-dependent); use semantic parity instead")

    segs: list[dict[str, int]] = []
    if strat == "whole":
        segs.append({"segment_index": 0, "start_ms": 0, "end_ms": dur})
    elif strat == "uniform_fps":
        fps = s["fps"]
        n = int((dur / 1000.0) * fps)  # floor
        for i in range(n):
            ts = round(i * 1000.0 / fps)
            segs.append({"segment_index": i, "start_ms": ts, "end_ms": ts})
    elif strat == "fixed_count":
        n = s["count"]
        for i in range(n):
            ts = round((i + 0.5) * dur / n)
            segs.append({"segment_index": i, "start_ms": ts, "end_ms": ts})
    elif strat == "fixed_interval_ms":
        iv = s["interval_ms"]
        n = math.ceil(dur / iv) if dur > 0 else 0
        for k in range(n):
            start = k * iv
            end = min((k + 1) * iv, dur)
            segs.append({"segment_index": k, "start_ms": start, "end_ms": end})
    return segs


def _obj_id(row: Mapping[str, Any]) -> str:
    return str(row.get("object_id") or row.get("sample_id"))


def resolve_duration_ms(row: Mapping[str, Any], *, duration_key: str | None = None) -> int:
    """统一时长口径 → **毫秒**（单一真相，避免 duration_s 当 ms 用的单位错）。

    单位按 key 名推断：`*_s`/`*_sec`/`*_seconds` 视为秒（×1000），其余视为毫秒。
    解析顺序：显式 duration_key（若给）→ `duration_ms` → `duration_s`。全缺 loud fail。
    """
    candidates: list[tuple[str, float]] = []
    if duration_key:
        scale = 1000.0 if duration_key.endswith(("_s", "_sec", "_seconds")) else 1.0
        candidates.append((duration_key, scale))
    candidates += [("duration_ms", 1.0), ("duration_s", 1000.0)]
    for key, scale in candidates:
        v = row.get(key)
        if v is not None:
            return int(round(float(v) * scale))
    raise KeyError(
        f"object {_obj_id(row)} 缺时长（试过 {[c[0] for c in candidates]}）；"
        "两层表 plannable 展开必须有时长（ffprobe/metadata 补全，缺则 loud fail）"
    )


def segment_plan_fingerprint(
    object_rows: Iterable[Mapping[str, Any]],
    spec: Mapping[str, Any],
    *,
    duration_key: str | None = None,
) -> str:
    """派生层同源锚（硬锁 2）：对「每个对象按 spec 算出的切分计划」取指纹。

    指纹 = sha256( spec_fingerprint ‖ 按 object_id 排序的
    (object_id|segment_index|start_ms|end_ms) )。**只反映切分计划，与帧字节无关** →
    两引擎/两机只要对象集合同源(见 checksum_rollup)且用同一 spec，此指纹必然相等。
    时长经 resolve_duration_ms 统一到 ms（支持 duration_ms / duration_s）。
    要求 spec 可 plan；keyframe 请勿调用（无法预先 plan）。
    """
    if not is_plannable(spec):
        raise ValueError("segment_plan_fingerprint requires a plannable spec (not keyframe)")
    h = hashlib.sha256()
    h.update(spec_fingerprint(spec).encode("ascii"))
    h.update(_RS)
    rows = sorted(object_rows, key=_obj_id)
    for r in rows:
        oid = _obj_id(r)
        for seg in plan_segments(resolve_duration_ms(r, duration_key=duration_key), spec):
            rec = _FS.join((oid, str(seg["segment_index"]), str(seg["start_ms"]), str(seg["end_ms"])))
            h.update(rec.encode("utf-8"))
            h.update(_RS)
    return h.hexdigest()


def _cosine_distance(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 1.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - dot / (na * nb)


def compare_derived_semantic(
    rows_a: Iterable[Mapping[str, Any]],
    rows_b: Iterable[Mapping[str, Any]],
    *,
    key: str,
    kind: str = "count",
    tol: float = 0.0,
    id_key: str = "object_id",
) -> list[str]:
    """派生特征跨引擎/跨架构**语义比对**（硬锁 3），不做 byte-exact。

    按 id_key 对齐两侧，逐对象比较 `key`：
    - kind="count"  ：整数计数逐对象必须相等（如检测框数、片段数）。
    - kind="scalar" ：数值差 |a-b| <= tol（如 SNR、时长、质量分）。
    - kind="embedding"：余弦距离 <= tol（向量特征）。
    返回分歧列表（空=通过）。仅接受 tol 内差异，杜绝对帧/字节做精确比较。
    """
    a = {str(r.get(id_key)): r for r in rows_a}
    b = {str(r.get(id_key)): r for r in rows_b}
    errors: list[str] = []
    if a.keys() != b.keys():
        only_a = sorted(a.keys() - b.keys())[:5]
        only_b = sorted(b.keys() - a.keys())[:5]
        errors.append(f"id set mismatch: only_a={only_a} only_b={only_b}")
    for oid in sorted(a.keys() & b.keys()):
        va, vb = a[oid].get(key), b[oid].get(key)
        if kind == "count":
            if int(va) != int(vb):
                errors.append(f"{oid}.{key} count mismatch: {va} != {vb}")
        elif kind == "scalar":
            if abs(float(va) - float(vb)) > tol:
                errors.append(f"{oid}.{key} scalar diff {abs(float(va)-float(vb)):.6g} > tol {tol}")
        elif kind == "embedding":
            d = _cosine_distance(list(va), list(vb))
            if d > tol:
                errors.append(f"{oid}.{key} cosine distance {d:.6g} > tol {tol}")
        else:
            raise ValueError(f"unknown kind: {kind!r}")
    return errors
