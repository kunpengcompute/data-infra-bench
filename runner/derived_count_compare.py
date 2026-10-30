"""⑤ 派生计数跨引擎比对：按 parent_id 比 Daft fanout vs DJ fanout 的派生行数（设计 0703 ⑤）。

规则（不得放宽的硬口径）：
- **plannable spec**（fixed_count / uniform_fps / fixed_interval_ms / whole）：必须 exact，
  tolerance 强制为 0——传入 tolerance>0 直接 loud fail。计划由 duration+spec 决定、与 decoder 无关，
  任何 per-parent 不一致都是 spec/parent_id 链路 bug，不许容差掩盖。
- **keyframe spec**：默认也 exact；只有当 profile **显式声明** tolerance(+reason) 才允许 ±tol 通过。
  报告分别显示 exact 失败数 / tolerance 通过数（PyAV vs ffmpeg 的 GOP 边界差异必须显式，不静默放宽）。
- 粒度：parent_id -> derived_count，**不按全局总帧数比**（总数相等可能掩盖单视频错配）。

纯函数，不依赖 daft/ffmpeg，可本地单测。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from runner.segmentation_contract import is_plannable, normalize_spec, spec_fingerprint

# ---------------------------------------------------------------------------
# keyframe 专用容差 profile（设计裁定 2026-07-03 ratify）
# ---------------------------------------------------------------------------
# **严格限定**：只对 segmentation spec = keyframe 的 Daft(PyAV) vs DJ(ffmpeg) fanout 生效。
# 原因：Daft read_video_frames 数 IDR/packet keyframe；DJ/ffmpeg pict_type==I 还把 open-GOP
# 的非 IDR I-frame 计入——两个 native 栈对「关键帧」定义不同（非输入不同源、非 pipeline bug）。
# plannable（fixed_count/uniform_fps/fixed_interval_ms/whole）**强制 exact**，其它模态不继承。
KEYFRAME_TOLERANCE = 1
KEYFRAME_TOLERANCE_REASON = (
    "decoder keyframe boundary: Daft read_video_frames counts IDR/packet-key frames; "
    "DJ/ffmpeg pict_type==I also counts open-GOP non-IDR I-frames. Native stacks define "
    "keyframe differently (not input divergence, not pipeline bug)."
)


def resolve_compare_tolerance(spec: Mapping[str, Any]) -> tuple[int, str | None]:
    """按 spec 解析该 compare 允许的容差（profile 默认口径）。

    keyframe → (1, reason)；plannable → (0, None)。其它 spec/模态不继承 keyframe 容差。
    CLI 未显式传 --tolerance 时用本函数取默认。
    """
    if normalize_spec(spec)["strategy"] == "keyframe":
        return KEYFRAME_TOLERANCE, KEYFRAME_TOLERANCE_REASON
    return 0, None


@dataclass(frozen=True)
class ParentCompare:
    parent_id: str
    daft_count: int | None
    dj_count: int | None
    diff: int | None            # daft - dj（缺一侧为 None）
    pass_exact: bool
    pass_tolerance: bool


def compare_derived_counts(
    daft_counts: Mapping[str, int],
    dj_counts: Mapping[str, int],
    spec: Mapping[str, Any],
    *,
    tolerance: int = 0,
    tolerance_reason: str | None = None,
) -> dict[str, Any]:
    """按 parent_id 比较两引擎派生计数，返回带 count_compare_status 的比对报告。

    status：
      - "exact"     ：id 集合一致且逐 parent 计数相等（默认唯一合格态）。
      - "tolerance" ：非全 exact，但逐 parent |diff|<=tolerance 且 tolerance>0 且已声明 reason
                      （仅 keyframe 允许，且必须显式声明）。
      - "fail"      ：id 集合不一致，或有 parent 超出容差。
    """
    plannable = is_plannable(spec)
    if plannable and tolerance != 0:
        raise ValueError(
            "plannable spec 必须 exact；不得声明 derived_count_tolerance>0"
            "（计划由 duration+spec 定，与 decoder 无关）"
        )
    if tolerance < 0:
        raise ValueError(f"tolerance 必须 >= 0，got {tolerance}")
    if tolerance > 0 and not tolerance_reason:
        raise ValueError("声明 tolerance>0 必须给 tolerance_reason（不得静默放宽 keyframe 边界差异）")

    id_set_mismatch = set(daft_counts) != set(dj_counts)
    all_ids = sorted(set(daft_counts) | set(dj_counts))
    rows: list[ParentCompare] = []
    for pid in all_ids:
        dc = daft_counts.get(pid)
        jc = dj_counts.get(pid)
        present = dc is not None and jc is not None
        diff = (dc - jc) if present else None
        pass_exact = present and dc == jc
        pass_tolerance = present and abs(diff) <= tolerance  # type: ignore[arg-type]
        rows.append(ParentCompare(pid, dc, jc, diff, pass_exact, bool(pass_tolerance)))

    exact_fail_count = sum(1 for r in rows if not r.pass_exact)
    exact_pass_count = sum(1 for r in rows if r.pass_exact)
    tolerance_pass_count = sum(1 for r in rows if r.pass_tolerance)
    all_exact = (exact_fail_count == 0) and not id_set_mismatch
    all_within_tol = all(r.pass_tolerance for r in rows) and not id_set_mismatch

    if all_exact:
        status = "exact"
    elif all_within_tol and tolerance > 0:
        status = "tolerance"
    else:
        status = "fail"

    # diff_samples：所有非 exact 的 parent（设计要求即便 tolerance 通过也暴露 exact mismatch）
    diff_samples = [
        {"parent_id": r.parent_id, "daft_count": r.daft_count,
         "dj_count": r.dj_count, "diff": r.diff}
        for r in rows if not r.pass_exact
    ]

    return {
        "count_compare_status": status,
        "spec_fingerprint": spec_fingerprint(spec),
        "plannable": plannable,
        "tolerance": tolerance,
        "tolerance_reason": tolerance_reason,
        "id_set_mismatch": id_set_mismatch,
        "n_parents": len(rows),
        "exact_pass_count": exact_pass_count,
        "exact_fail_count": exact_fail_count,
        "tolerance_pass_count": tolerance_pass_count,
        "daft_frames": sum(v for v in daft_counts.values()),
        "dj_frames": sum(v for v in dj_counts.values()),
        "diff_samples": diff_samples,
        "per_parent": [asdict(r) for r in rows],
    }
