"""向量检索验收报告：读 results.jsonl，按档位分表输出构建、达标、同参数对比、同召回对比与失败项。"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

BUILD_ORDER = {"V0": 0, "V1": 1, "V2": 2, "OPT": 3}


def load(results: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in results.read_text(encoding="utf-8").splitlines() if l.strip()]


def _ms(v: float | None) -> str:
    return "—" if v is None else f"{v * 1000:.2f}"


def _gib(v: int | None) -> str:
    return "—" if v is None else f"{v / 1024 ** 3:.2f}"


def _pct(new: float, base: float) -> str:
    return "—" if not base else f"{(new - base) / base * 100:+.1f}%"


def execution_reasons(rec: dict[str, Any]) -> list[str]:
    """The same resource gate applies to build, query and cleanup steps."""
    res = rec["resource"]
    pc = (res.get("page_cache") or {}).get("isolated")
    exec_reasons = []
    if rec["result"].get("status") != "ok" or res.get("status") != "ok":
        exec_reasons.append("步骤失败")
    if res.get("limit") != "cgroup":
        exec_reasons.append("无资源限制")
    if pc is not True:
        exec_reasons.append("缓存未隔离" if pc is False else "缓存隔离未确认")
    if rec.get("dev_mode"):
        exec_reasons.append("开发模式")
    return exec_reasons


MODE_TITLE = {"fixed": "固定 nprobes", "dynamic": "动态 nprobes（search_effort）"}
MODE_ORDER = {"fixed": 0, "dynamic": 1}


def _mode(sw: dict[str, Any]) -> str:
    return sw.get("probe_mode", "fixed")


def _param(p: dict[str, Any]) -> Any:
    return p.get("param", p.get("nprobes"))


def _short_is_failure(p: dict[str, Any]) -> bool:
    return p.get("probe_mode", "fixed") == "dynamic" or bool(p.get("all_partitions"))


def judge_target(rec: dict[str, Any], sweep: dict[str, Any]) -> dict[str, Any]:
    """执行、正确性与召回判定；报告与编排器共用，开发模式不得判作正式达标。

    正确性：违反过滤一律失败；结果不足在动态模式下一律失败（Lance 保证扩探），在固定模式下只有已探测
    全部分区仍不足才失败——部分分区下的不足是 ANN 覆盖不够，已扣在召回里，只记录不判失败。
    最终测量超时延上限（中途中止，或测完后检索 / 端到端平均时延超限）时不判正确性失败，召回判为未达。
    达标只看最终测量（全部查询）；扫描子集只用于选参数，子集未达不否决全量达标。
    """
    from runner.vector_bench_run import latency_exceeded

    pc = (rec["resource"].get("page_cache") or {}).get("isolated")
    f = sweep["final"]
    exec_reasons = execution_reasons(rec)
    correct_reasons = []
    if f.get("rows_violating_filter", 0):
        correct_reasons.append(f"违反过滤 {f['rows_violating_filter']} 行")
    if _short_is_failure(f):
        if f.get("queries_short_result", 0):
            correct_reasons.append(f"结果不足 {f['queries_short_result']} 次")
        if f.get("end_to_end_queries_short_result", 0):
            correct_reasons.append(f"端到端结果不足 {f['end_to_end_queries_short_result']} 次")
    exec_ok, correct = not exec_reasons, not correct_reasons
    return {"exec_ok": exec_ok, "exec_reasons": exec_reasons, "correct": correct,
            "correct_reasons": correct_reasons, "page_cache_isolated": pc, "aborted": f.get("aborted"),
            "over_latency_cap": latency_exceeded(f),
            "reached": exec_ok and correct and not latency_exceeded(f) and bool(sweep["final_reached_target"])}


def _parts(p: dict[str, Any]) -> dict[str, Any]:
    ps = p.get("partitions_searched")
    if not ps:
        return {"parts_p50": None, "parts_p95": None, "parts_exact": None}
    return {"parts_p50": ps.get("p50"), "parts_p95": ps.get("p95"), "parts_exact": ps.get("exact")}


def summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
    builds, failures, points, targets = [], [], [], []
    for r in recs:
        res, st = r["result"], r["result"].get("status")
        if (st not in ("ok", "unsupported") or r["resource"].get("status") not in ("ok",)
                or (r["op"] == "query" and st == "unsupported")):
            failures.append({"config": r["config"], "op": r["op"], "build": r["build"], "tier": r["tier"],
                             "repeat": r.get("build_repeat_id", 0),
                             "status": st, "resource_status": r["resource"].get("status"),
                             "error": res.get("error") or res.get("reason")})
        if r["op"] == "build":
            builds.append({"config": r["config"], "build": r["build"], "tier": r["tier"], "status": st,
                           "repeat": r.get("build_repeat_id", 0), "planned": r.get("build_repeats_planned", 1),
                           "fingerprint": (res.get("index_fingerprint") or {}).get("combined_sha256"),
                           "exec_ok": not execution_reasons(r), "exec_reasons": execution_reasons(r),
                           "reason": res.get("reason"), "build_s": res.get("build_s"),
                           "index_bytes": res.get("index_bytes"),
                           "memory_peak_bytes": r["resource"].get("memory_peak_bytes"),
                           "limit": r["resource"].get("limit"), "lance": (res.get("env") or {}).get("lance_version")})
        if r["op"] == "query" and st == "ok":
            for sw in res["sweeps"]:
                key = {"tier": r["tier"], "build": r["build"], "index_built_by": r.get("index_built_by"),
                       "repeat": r.get("build_repeat_id", 0), "planned": r.get("build_repeats_planned", 1),
                       "index_uuid": r.get("index_uuid"),
                       "config": r["config"], "num_bits": r["index"]["num_bits"],
                       "pca": r["index"]["pca_dimension"], "probe_mode": _mode(sw), "k": sw["k"],
                       "condition": sw["condition"]}
                for p in sw["points"]:
                    points.append({**key, "param": _param(p), "recall_mean": p["recall_mean"],
                                   "recall_below_target_frac": p["recall_below_target_frac"],
                                   "queries": p["queries"], "queries_done": p.get("queries_done", p["queries"]),
                                   "aborted": p.get("aborted"),
                                   "search_p50": p["search_latency_s"].get("p50"),
                                   "search_p95": p["search_latency_s"].get("p95"),
                                   "search_p99": p["search_latency_s"].get("p99"),
                                   "qps_single": p["qps_single"], "short": p["queries_short_result"],
                                   "short_is_failure": _short_is_failure(p), **_parts(p)})
                f = sw["final"]
                e2e = f.get("end_to_end_latency_s") or {}
                targets.append({**key, **judge_target(r, sw),
                                "sweep_reached": sw["reached_target"], "sweep_queries": sw.get("sweep_queries"),
                                "param": _param(f), "queries": f["queries"],
                                "queries_done": f.get("queries_done", f["queries"]),
                                "recall_mean": f["recall_mean"], "recall_p5": f["recall"].get("p5"),
                                "recall_below_target_frac": f["recall_below_target_frac"],
                                "search_p50": f["search_latency_s"].get("p50"),
                                "search_p99": f["search_latency_s"].get("p99"),
                                "e2e_p50": e2e.get("p50"),
                                "concurrent_qps": (f.get("concurrent") or {}).get("qps"),
                                "violations": f.get("rows_violating_filter", 0),
                                "short": f["queries_short_result"], "short_is_failure": _short_is_failure(f),
                                "queries_without_ann_index": f.get("queries_without_ann_index"),
                                "queries_with_unranked_rows": f.get("queries_with_unranked_rows", 0),
                                "stop_reason": sw["stop_reason"], **_parts(f)})
    return {"builds": builds, "points": points, "targets": targets, "failures": failures,
            "repeat_groups": repeat_groups(targets), "build_groups": build_groups(builds)}


def _span(vals: list[float]) -> dict[str, Any]:
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"median": None, "min": None, "max": None}
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}


def repeat_verdict(planned: int, completed: int, accepted: int) -> str:
    """多次独立构建的保守判定：计划的每次构建都完成且都达标才算稳定达标；缺测或部分达标都不算。"""
    if completed < planned:
        return f"缺 {planned - completed} 次构建"
    if accepted == planned:
        return "稳定达标"
    return "未达" if accepted == 0 else "不稳定"


def repeat_groups(targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一 (档位, 模式, 配置, 版本, k, 条件) 在各次独立构建上的结果汇总：中位数、范围与达标次数；不挑最佳索引。"""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for t in targets:
        groups[(t["tier"], t["probe_mode"], t["config"], t["build"], t["k"], t["condition"])].append(t)
    out = []
    for (tier, mode, config, build, k, cond), g in sorted(groups.items(), key=lambda kv: (
            kv[0][0], MODE_ORDER.get(kv[0][1], 9), kv[0][2], BUILD_ORDER.get(kv[0][3], 9), kv[0][4], kv[0][5])):
        planned = max(t["planned"] for t in g)
        completed = len({t["repeat"] for t in g})
        accepted = sum(1 for t in g if t["reached"])
        out.append({"tier": tier, "probe_mode": mode, "config": config, "build": build, "k": k, "condition": cond,
                    "planned": planned, "completed": completed, "accepted": accepted,
                    "verdict": repeat_verdict(planned, completed, accepted),
                    "recall": _span([t["recall_mean"] for t in g]), "search_p50": _span([t["search_p50"] for t in g]),
                    "param": [t["param"] for t in sorted(g, key=lambda t: t["repeat"])]})
    return out


def build_groups(builds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for b in builds:
        groups[(b["tier"], b["config"], b["build"])].append(b)
    out = []
    for (tier, config, build), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1],
                                                                           BUILD_ORDER.get(kv[0][2], 9))):
        ok = [b for b in g if b["status"] == "ok"]
        out.append({"tier": tier, "config": config, "build": build, "planned": max(b["planned"] for b in g),
                    "ok": len({b["repeat"] for b in ok}), "build_s": _span([b["build_s"] for b in ok]),
                    "index_bytes": _span([b["index_bytes"] for b in ok]),
                    "memory_peak_max": max((b["memory_peak_bytes"] or 0 for b in ok), default=None),
                    "distinct_fingerprints": len({b["fingerprint"] for b in ok if b["fingerprint"]})})
    return out


def _num(v: Any, fmt: str = "{:.1f}") -> str:
    return "—" if v is None else fmt.format(v)


def _parts_cell(t: dict[str, Any]) -> str:
    if t["parts_p50"] is None:
        return "不可观测"
    s = f"{t['parts_p50']:.0f} / {t['parts_p95']:.0f}"
    return s if t["parts_exact"] else s + "（近似）"


def _param_cell(mode: str, v: Any) -> str:
    return str(v) if mode == "fixed" else f"{v:g}"


def render(summary: dict[str, Any], target: float = 0.9) -> str:
    out = ["# Lance 向量检索验收结果", "",
           "不同档位、不同探测模式不得混表；只有 R1 参与验收判定。时延单位 ms。", "",
           "- 固定 nprobes：Lance 只探测 nprobes 个分区，不自适应、不扩探。部分分区下结果不足记为\"覆盖不足\"，"
           "已扣在召回里，不判正确性失败；探测全部分区（仍是 RQ 量化距离，不是原始向量精确检索）后仍不足才判失败。",
           "- 动态 nprobes：Lance 按 search_effort 自适应选初始分区数（0.5 即 Lance 默认），过滤后不足 k 条时逐条扩探；"
           "任何结果不足都判正确性失败。",
           "- 探测分区数取自 Lance analyze_plan 的 partitions_searched（p50 / p95），取不到记为不可观测。", ""]
    out += ["- 每个配置按计划做多次独立构建（构建次 0、1、…），各次结果都保留；汇总表给中位数、范围与达标次数，"
            "计划的每次构建都完成且都达标才判\"稳定达标\"，部分达标判\"不稳定\"，不挑最佳索引。"
            "同一次构建的索引由建索引版本与显式配置复用它的版本共同读取；独立候选默认各自构建，查询重复不算构建重复。"
            "建索引的 IVF k-means 与 RQ 随机旋转没有可控种子，重建不能逐位复现（见 results.jsonl 的 randomness）。", ""]
    out += ["## 构建", "", "| 配置 | 版本 | 档位 | 构建次 | 状态 | 资源判定 | 构建 s | 索引 GiB | 峰值内存 GiB | 资源限制 | Lance |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in sorted(summary["builds"], key=lambda b: (b["tier"], b["config"], BUILD_ORDER.get(b["build"], 9),
                                                       b.get("repeat", 0))):
        status = b["status"] + ("：" + b["reason"] if b["reason"] else "")
        build_s = "—" if b["build_s"] is None else f"{b['build_s']:.2f}"
        gate = "通过" if b["exec_ok"] else "、".join(b["exec_reasons"])
        out.append(f"| {b['config']} | {b['build']} | {b['tier']} | {b.get('repeat', 0)} | {status} | {gate} | {build_s} | "
                   f"{_gib(b['index_bytes'])} | "
                   f"{_gib(b['memory_peak_bytes'])} | {b['limit']} | {b['lance']} |")
    out += ["", "### 构建重复汇总", "", "| 配置 | 版本 | 档位 | 计划 / 成功 | 构建 s 中位数 | 构建 s 范围 | 索引 GiB 中位数 | "
            "峰值内存 GiB 最大 | 不同产物指纹数 |", "|---|---|---|---|---|---|---|---|---|"]
    for g in summary.get("build_groups", []):
        bs = g["build_s"]
        rng = "—" if bs["min"] is None else f"{bs['min']:.2f} – {bs['max']:.2f}"
        out.append(f"| {g['config']} | {g['build']} | {g['tier']} | {g['planned']} / {g['ok']} | {_num(bs['median'], '{:.2f}')} | "
                   f"{rng} | {_gib(g['index_bytes']['median'])} | {_gib(g['memory_peak_max'])} | {g['distinct_fingerprints']} |")
    rgroups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for g in summary.get("repeat_groups", []):
        rgroups[(g["tier"], g["probe_mode"])].append(g)
    groups_tm: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for t in summary["targets"]:
        groups_tm[(t["tier"], t["probe_mode"])].append(t)
    for (tier, mode), rows in sorted(groups_tm.items(), key=lambda kv: (kv[0][0], MODE_ORDER.get(kv[0][1], 9))):
        pname = "nprobes" if mode == "fixed" else "search_effort"
        out += ["", f"## 构建重复汇总（{tier}，{MODE_TITLE.get(mode, mode)}，目标平均召回 ≥ {target:.0%}）", "",
                f"| 配置 | 版本 | k | 条件 | 计划 / 完成 | 达标次数 | 判定 | 召回中位数 | 召回范围 | 检索 p50 中位数 | "
                f"检索 p50 范围 | 各次 {pname} |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in rgroups.get((tier, mode), []):
            rc, lat = g["recall"], g["search_p50"]
            out.append(f"| {g['config']} | {g['build']} | {g['k']} | {g['condition']} | {g['planned']} / {g['completed']} | "
                       f"{g['accepted']} | {g['verdict']} | {rc['median']:.4f} | {rc['min']:.4f} – {rc['max']:.4f} | "
                       f"{_ms(lat['median'])} | {_ms(lat['min'])} – {_ms(lat['max'])} | "
                       f"{', '.join(_param_cell(mode, v) for v in g['param'])} |")
        out += ["", f"## 达标（{tier}，{MODE_TITLE.get(mode, mode)}，目标平均召回 ≥ {target:.0%}）", "",
                f"{pname} 由分层扫描子集找出（子集未达时取子集召回最高点），再在该点用全部查询测一次；"
                f"是否达标只看这次全量测量，达标表示该点为已验证达标点，不代表它是全量查询的最小 {pname}。"
                "端到端为返回业务列的查询，与检索遍分开执行。", "",
                f"| 配置 | 版本 | 构建次 | k | 条件 | 执行 | 正确性 | 召回达标 | {pname} | 探测分区 p50 / p95 | 结果不足 | "
                "召回均值 | 召回 P5 | <目标占比 | 检索 p50 | 检索 p99 | 端到端 p50 | 并发 QPS |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in sorted(rows, key=lambda t: (t["config"], t["k"], t["condition"], BUILD_ORDER.get(t["build"], 9),
                                             t["repeat"])):
            exec_s = "通过" if t["exec_ok"] else "、".join(t["exec_reasons"])
            corr = "通过" if t["correct"] else "、".join(t["correct_reasons"])
            if t["reached"]:
                hit = "已验证达标" if t["sweep_reached"] else "已验证达标（扫描子集未达）"
            elif not (t["exec_ok"] and t["correct"]):
                hit = "不判定"
            elif t["over_latency_cap"]:
                hit = f"未达（最终测量 {t['aborted'] or 'latency_cap'}）"
            elif t["sweep_reached"]:
                hit = "子集达标、全量未达"
            else:
                hit = f"未达（{t['stop_reason']}）"
            short = "0" if not t["short"] else (f"{t['short']}" if t["short_is_failure"] else f"{t['short']}（覆盖不足）")
            out.append(f"| {t['config']} | {t['build']} | {t['repeat']} | {t['k']} | {t['condition']} | {exec_s} | {corr} | {hit} | "
                       f"{_param_cell(mode, t['param'])} | {_parts_cell(t)} | {short} | {t['recall_mean']:.4f} | "
                       f"{t['recall_p5']:.4f} | {t['recall_below_target_frac']:.2%} | {_ms(t['search_p50'])} | "
                       f"{_ms(t['search_p99'])} | {_ms(t['e2e_p50'])} | {_num(t['concurrent_qps'])} |")
        out += ["", f"### 同召回对比（{tier}，{MODE_TITLE.get(mode, mode)}）", "",
                "同一构建次内比较；是否共用索引以 index_uuid / index_built_by 记录为准。",  "",
                f"| num_bits | k | 条件 | 构建次 | 版本 / PCA | {pname} | 探测分区 p50 | 检索 p50 | 相对首行 |",
                "|---|---|---|---|---|---|---|---|---|"]
        groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for t in rows:
            if t["reached"]:
                groups[(t["num_bits"], t["k"], t["condition"], t["repeat"])].append(t)
        for key, g in sorted(groups.items()):
            g.sort(key=lambda t: (t["pca"] or 0, BUILD_ORDER.get(t["build"], 9)))
            base = g[0]["search_p50"]
            for t in g:
                out.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {t['build']} / {t['pca'] or '—'} | "
                           f"{_param_cell(mode, t['param'])} | {_num(t['parts_p50'], '{:.0f}')} | "
                           f"{_ms(t['search_p50'])} | {_pct(t['search_p50'], base)} |")
    # 同参数对比：同档位 / 模式 / 配置 / k / 条件 / 参数，在多个版本上都有的点
    out += ["", "## 同参数对比", "", "同一构建次内比较。", "",
            "| 档位 | 模式 | 配置 | 构建次 | k | 条件 | 参数 | 版本 | 召回 | 探测分区 p50 | 检索 p50 | 相对首个版本 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    same: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for p in summary["points"]:
        if not p["aborted"]:
            same[(p["tier"], MODE_ORDER.get(p["probe_mode"], 9), p["probe_mode"], p["config"], p["repeat"], p["k"],
                  p["condition"], p["param"])].append(p)
    for key, g in sorted(same.items()):
        if len(g) < 2:
            continue
        g.sort(key=lambda p: BUILD_ORDER.get(p["build"], 9))
        for p in g:
            out.append(f"| {key[0]} | {key[2]} | {key[3]} | {key[4]} | {key[5]} | {key[6]} | {_param_cell(key[2], key[7])} | "
                       f"{p['build']} | {p['recall_mean']:.4f} | {_num(p['parts_p50'], '{:.0f}')} | "
                       f"{_ms(p['search_p50'])} | {_pct(p['search_p50'], g[0]['search_p50'])} |")
    viol = [t for t in summary["targets"] if not t["correct"]]
    cover = sum(1 for p in summary["points"] if p["short"] and not p["short_is_failure"])
    unobs = sum(1 for t in summary["targets"] if t["parts_p50"] is None)
    out += ["", "## 结果完整性", "",
            f"- 最终点中正确性不通过（违反过滤，或按上述规则判为失败的结果不足）：{len(viol)} 个"
            + ("" if not viol else "（见 summary.json targets 的 violations / short）") + "。",
            f"- 固定模式扫描点中，部分分区下出现结果不足（覆盖不足，只记录）的：{cover} 个。",
            f"- 最终点中探测分区数不可观测的：{unobs} 个。",
            f"- 最终点中有查询返回未排序行（过滤命中不超过 k 行时 Lance 直接返回命中行，_distance 为无穷大）的："
            f"{sum(1 for t in summary['targets'] if t['queries_with_unranked_rows'])} 个；集合召回不受影响，只记录。"]
    out += ["", "## 失败项", ""]
    if not summary["failures"]:
        out.append("无。")
    else:
        out += ["| 配置 | 操作 | 版本 | 档位 | 构建次 | 状态 | 资源状态 | 说明 |", "|---|---|---|---|---|---|---|---|"]
        for f in summary["failures"]:
            out.append(f"| {f['config']} | {f['op']} | {f['build']} | {f['tier']} | {f.get('repeat', 0)} | {f['status']} | "
                       f"{f['resource_status']} | {(f['error'] or '')[:160]} |")
    return "\n".join(out) + "\n"


def write_report(results: Path, out_dir: Path, target: float = 0.9) -> Path:
    summary = summarize(load(results))
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str) + "\n")
    md = out_dir / "report.md"
    md.write_text(render(summary, target), encoding="utf-8")
    return md
