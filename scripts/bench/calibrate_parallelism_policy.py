#!/usr/bin/env python3
"""并行度策略标定器:读 P-1 sweep / fanout 曲线 → **建议**标定常数(不自动改配置)。

口径(设计裁定 2026-07-22):
- **只产建议、不写 policy**:输出 suggestions(proposed | insufficient_evidence | confirmed),
  人工 review 后手动 ratify 进 configs/parallelism_policy.json 并把 status 转 active。
- **证据不足 → insufficient_evidence**:平曲线/固定开销主导/USL 不可信/点太少/无匹配报告,
  一律不建议常数(20 对象视频平曲线**不能**激活 video 规则)。
- 每条建议带 provenance(run/sha/pipelines/best_N/speedup/r2),供 active 规则的 evidence.run+sha。

纯计算(读 JSON,无 daft),.venv 可跑;CLI 汇总。
用法:
  python scripts/bench/calibrate_parallelism_policy.py \
      --sweep-reports sweep_x86.json sweep_arm.json \
      [--fanout-curves video_fanout_curve.json] \
      [--policy configs/parallelism_policy.json] [--out suggestions.json]
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[2]

# 判据阈值(标定器自身的常数,非策略常数)
_MIN_SCALING_SPEEDUP = 1.15   # best/base 加速比低于此 → 视为平/固定开销主导,不标定扩展轴
_MIN_FIT_R2 = 0.9             # USL R² 阈值(取 peak_n_cap 需可信拟合)
_KNEE_IMPROVE = 0.05         # fanout 曲线:再加倍收益 <5% 视为到膝
_FANOUT_MIN_IMPROVE = 0.15   # fanout 总改善须 >15% 才算真信号(小 fixture 噪声带 ~5-8%,防噪声假膝)
_MONO_TOL = 0.02            # 单调判定容差:后点不得比前点高出 2% 以上(否则视为抖动/噪声)
# into_partitions 的 CPU-bound 标定源 pipeline(标定器自知,不依赖 policy 里的 draft rule ID)
_INTO_PARTITIONS_PIPELINES = ("pipeline_text_vectorize_full_min",)


@dataclass
class CalibrationSuggestion:
    rule_id: str
    status: str                       # proposed | insufficient_evidence | confirmed
    proposed: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    reason: str = ""


_ARCH_TAG = {"x86_64": "x86", "aarch64": "arm"}


def calibrate_into_partitions(series: dict) -> CalibrationSuggestion:
    """从单层 per_series 标定 rows_per_partition + peak_n_cap。rule_id 按 arch 命名(不绑死单一 draft ID)。"""
    arch = series.get("arch")
    rid = f"into_partitions_cpu_bound_{_ARCH_TAG.get(arch, arch or 'unknown')}_v1"
    speedup = series.get("speedup_best_vs_base")
    best_n = series.get("best_N")
    rows = series.get("input_rows")
    usl = series.get("usl") or {}
    import os as _os
    ev = {"pipeline": series.get("task"), "arch": arch,
          "observed_best_n": best_n, "speedup_best_vs_base": speedup,
          "usl_peak_n": (round(usl["peak_N_predicted"]) if usl.get("fit_trustworthy")
                         and isinstance(usl.get("peak_N_predicted"), (int, float)) else None),
          "usl_r2": usl.get("r2_on_speedup"), "sha": (series.get("provenance") or {}).get("git_sha"),
          "run": series.get("out_dir"),
          "input_row_cap": _os.environ.get("VOLC_INPUT_ROW_CAP") or "(unset;须核对 run 时口径)",
          "recalibrate_note": "rows_per_partition 在 VOLC_INPUT_ROW_CAP 下标定;正式 scale(unset cap)前须复标"}
    if not (isinstance(speedup, (int, float)) and speedup >= _MIN_SCALING_SPEEDUP):
        return CalibrationSuggestion(rid, "insufficient_evidence", {}, ev,
                                     f"加速比 {speedup} < {_MIN_SCALING_SPEEDUP}:平/固定开销主导,into_partitions 非该负载扩展轴")
    if not best_n or not rows:
        return CalibrationSuggestion(rid, "insufficient_evidence", {}, ev, "缺 best_N 或 input_rows")
    rows_per_partition = max(1, round(rows / best_n))
    peak = ev["usl_peak_n"]
    if peak is None:
        ev["peak_note"] = f"USL R²={usl.get('r2_on_speedup')} 不可信 → peak_n_cap 不建议(留 null)"
    # 记录该数据/cap 下 resolver 最终会解析出的 N(observed_best 与 usl_peak 可能不同,别只写 best_N)
    if rows:
        raw = math.ceil(rows / rows_per_partition)
        ev["resolved_n_at_cap_rows"] = min(raw, peak) if peak else raw
    return CalibrationSuggestion(
        rid, "proposed", {"rows_per_partition": rows_per_partition, "peak_n_cap": peak}, ev,
        f"rows_per_partition={rows_per_partition}(observed_best_n={best_n});peak_n_cap={peak}"
        f";resolved_N@{rows}rows={ev.get('resolved_n_at_cap_rows')}")


def calibrate_fanout(rule_id: str, unit: str, curve: list[dict]) -> CalibrationSuggestion:
    """从 fanout F 曲线(每点 {F, fanout_stage_s, units})标定 units_per_partition。

    curve 需 ≥3 点且随 F 有明确下降到膝;平曲线(20 对象那种)→ insufficient_evidence。
    """
    pts = sorted((p for p in curve if p.get("fanout_stage_s") and p.get("F")), key=lambda p: p["F"])
    ev = {"points": [(p["F"], round(p["fanout_stage_s"], 2)) for p in pts], "unit": unit}
    if len(pts) < 3:
        return CalibrationSuggestion(rule_id, "insufficient_evidence", {}, ev, "曲线点 < 3")
    times = [p["fanout_stage_s"] for p in pts]
    t0 = times[0]
    argmin = min(range(len(times)), key=lambda i: times[i])
    tmin = times[argmin]
    # robust 判据(防噪声假膝):① 最低点不在 F=1(否则无并行收益)
    if argmin == 0:
        return CalibrationSuggestion(rule_id, "insufficient_evidence", {}, ev,
                                     "最低点在 F=1:无并行收益(平/负扩展),不标定")
    # ② 到最低点须(近)单调下降;任一点比前点高出 >2% = 抖动 → 判噪声,不标定
    for i in range(1, argmin + 1):
        if times[i] > times[i - 1] * (1 + _MONO_TOL):
            return CalibrationSuggestion(rule_id, "insufficient_evidence", {}, ev,
                                         f"非单调(F={pts[i]['F']} 较前反弹 >{_MONO_TOL:.0%}):噪声/固定开销主导,units_per_partition 不可标定")
    # ③ 总改善须超噪声带(小 fixture 抬到 15%)
    improve = (t0 - tmin) / t0 if t0 > 0 else 0.0
    if improve < _FANOUT_MIN_IMPROVE:
        return CalibrationSuggestion(rule_id, "insufficient_evidence", {}, ev,
                                     f"总改善 {improve:.1%} < {_FANOUT_MIN_IMPROVE:.0%}(噪声带内):无可信扩展信号,不标定(需更大 scale fixture)")
    # 真最优只有两种可辨识方式,否则=测量边界,不能把"测到哪"当常数:
    #   (a) 膝走平:到最优前某次翻倍收益已 <KNEE(曲线拐平),取该点;
    #   (b) 内部极小:argmin 严格在测点内部(后面有更高点回证真最优)。
    knee, basis = None, ""
    for i in range(1, argmin + 1):
        if times[i - 1] > 0 and (times[i - 1] - times[i]) / times[i - 1] < _KNEE_IMPROVE:
            knee, basis = pts[i - 1], f"膝(收益首次<{_KNEE_IMPROVE:.0%})"
            break
    if knee is None:
        if argmin == len(times) - 1:   # 全程仍在猛降且最低点落在末点 → 曲线未拐,可能还降
            return CalibrationSuggestion(rule_id, "insufficient_evidence", {}, ev,
                f"最优点落在测量边界 F={pts[argmin]['F']}(全程收益>{_KNEE_IMPROVE:.0%}、未走平也未见回升):"
                f"无法区分真最优与边界,须向上补点(加大 F)再标定")
        knee, basis = pts[argmin], f"内部最优(全程收益>{_KNEE_IMPROVE:.0%},F={pts[argmin]['F']} 后回升)"
    units = knee.get("units")
    if not units:
        return CalibrationSuggestion(rule_id, "insufficient_evidence", {}, ev, "膝点缺 units 计数")
    upp = max(1, round(units / knee["F"]))
    peak = pts[argmin]["F"]   # 实测最优 F = fanout 上限;防大 units 把 N 推过实测最优(设计裁定 2026-07-24)
    ev["knee_F"], ev["basis"], ev["argmin_F"] = knee["F"], basis, peak
    return CalibrationSuggestion(rule_id, "proposed",
                                 {"units_per_partition": upp, "peak_n_cap": peak}, ev,
                                 f"{basis} F={knee['F']},units={units} → units_per_partition≈{upp},peak_n_cap={peak}")


def _load_series_by_arch(sweep_reports: list[str]) -> dict[tuple, dict]:
    """汇总多份 sweep report 的 per_series,按 **(task, arch)** 分组(不吞掉任一架构)。"""
    out: dict[tuple, dict] = {}
    for r in sweep_reports:
        doc = json.loads(Path(r).read_text())
        for s in doc.get("per_series", []):
            out.setdefault((s.get("task", "?"), s.get("arch")), s)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="并行度策略标定器(只产建议,不改配置)")
    ap.add_argument("--sweep-reports", nargs="*", default=[])
    ap.add_argument("--fanout-curves", nargs="*", default=[],
                    help="视频/音频 fanout F 曲线 JSON:{rule_id,unit,curve:[{F,fanout_stage_s,units}]}")
    ap.add_argument("--policy", default=str(_REPO / "configs" / "parallelism_policy.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    policy = json.loads(Path(args.policy).read_text())
    series_by_arch = _load_series_by_arch(args.sweep_reports)
    suggestions: list[CalibrationSuggestion] = []

    # into_partitions:对每个 (vectorize 单层曲线, arch) 各出一条 arch-scoped 建议
    # (标定器自知 vectorize 是 into_partitions 的 CPU-bound 标定源,**不依赖** policy 里某个固定 draft ID,
    #  否则该 draft 转 active 后 calibrator 将来不再产复标建议)。
    ip_hits = sorted((s for (task, arch), s in series_by_arch.items()
                      if any(p in task for p in _INTO_PARTITIONS_PIPELINES)),
                     key=lambda s: str(s.get("arch")))
    if ip_hits:
        suggestions += [calibrate_into_partitions(s) for s in ip_hits]
    else:
        suggestions.append(CalibrationSuggestion("into_partitions_cpu_bound", "insufficient_evidence",
                                                 reason="无 vectorize 单层曲线报告"))

    # fanout:每份 curve 一条建议;无 curve → insufficient
    for c in args.fanout_curves:
        doc = json.loads(Path(c).read_text())
        suggestions.append(calibrate_fanout(doc.get("rule_id", "media_fanout_video_v1"),
                                            doc.get("unit", "objects"), doc.get("curve") or []))
    if not args.fanout_curves:
        suggestions.append(CalibrationSuggestion("media_fanout_video_v1", "insufficient_evidence",
                                                 reason="无 fanout 曲线(20 对象平曲线不足;需大 scale fixture)"))

    payload = {"tool": "calibrate_parallelism_policy", "policy_version": policy.get("version"),
               "suggestions": [asdict(s) for s in suggestions],
               "note": "只产建议;人工 review 后手动 ratify 进 policy 并转 status=active(补 evidence.run+sha)"}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    for s in suggestions:
        print(f"[calib] {s.rule_id:<32} {s.status:<22} {s.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
