#!/usr/bin/env python3
"""双引擎对比：扫 run_perf_suite 结果 JSON，按 task×架构把 daft_ray 与 datajuicer_native
的墙钟/行数并列，算 daft/dj 比值。也是相7 跨架构报告的复用件。

用法：
    python3 scripts/capture/compare_engines.py <out_dir> [<out_dir2> ...]
    # 例：对比两机两引擎所有结果
    python3 scripts/capture/compare_engines.py \
        $ROOT/outputs/dual_engine_aarch64 $ROOT/outputs/dual_engine_x86_64

口径提示：性能锁（相5）未就位前，绝对墙钟为**初步**值（核/线程/频率/缓存未固定），
只看量级与趋势，不作最终结论。每 (task,arch,engine) 多轮取**最快 ok**（去冷启动毛刺）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FORMAL_PIPELINES = REPO_ROOT / "configs" / "pipelines" / "formal_pipelines.json"

# DJ-native 不适用的算子（Daft 专属）：结构/入湖/anti-join/向量化——对比表里 dj 列为 — 属正常。
_DAFT_ONLY_HINT = ("anti_join", "lake_sink", "lake_readback", "explode", "vectorize", "image_", "video_", "audio_", "pdf", "ad_")

# 方案 A：实现分歧、不作引擎公平并列的 task（墙钟仍显示，但 daft/dj 比值标 ⚠，避免误读）。
# 见双引擎对齐审计：daft 为简化 stand-in，DJ 为原生算子，算法/参数/实现均不同。
_IMPL_DIVERGENT: dict[str, str] = {
    "text_corpus_minhash_dedup": "minhash: daft 单 band 16-perm Python UDF ↔ DJ 原生多 band 256-perm LSH(算法+参数+实现均不同)",
}


def _task_base(task: str | None) -> str:
    return (task or "").split("@", 1)[0]


@lru_cache(maxsize=1)
def _formal_pipeline_meta() -> dict[str, dict]:
    try:
        doc = json.loads(FORMAL_PIPELINES.read_text(encoding="utf-8"))
    except Exception:
        return {}
    meta_by_key = {}
    for name, meta in doc.get("pipelines", {}).items():
        meta_by_key[name] = meta
        if meta.get("task_id"):
            meta_by_key[meta["task_id"]] = meta
    return meta_by_key


def _pipeline_meta(task: str | None) -> dict:
    entries = _formal_pipeline_meta()
    return entries.get(task, entries.get(_task_base(task), {}))


def _pipeline_status(task: str | None) -> str:
    return str(_pipeline_meta(task).get("status") or "unlisted")


def _fair_scope(task: str | None) -> str:
    status = _pipeline_status(task)
    if status in {"frozen_core", "canonical_media_core"}:
        return "fair_candidate"
    if status == "implementation_divergent":
        return "implementation_divergent"
    if status == "legacy_file_manifest_smoke":
        return "legacy_smoke"
    if status == "daft_only":
        return "daft_only"
    if "dj_not_in_scope" in status:
        return "dj_not_in_scope"
    return status


def _fair_note(task: str | None) -> str:
    return str(_pipeline_meta(task).get("matrix_note") or "—")


def _is_impl_divergent(task: str | None) -> bool:
    return _pipeline_status(task) == "implementation_divergent" or _divergent_reason(task or "") is not None


def _divergent_reason(task: str) -> str | None:
    meta_note = _fair_note(task)
    if _pipeline_status(task) == "implementation_divergent" and meta_note != "—":
        return meta_note
    for k, v in _IMPL_DIVERGENT.items():
        if k in task:
            return v
    return None


def _out_div(d: dict | None, j: dict | None) -> str:
    """daft↔dj 输出行数差异%(各自跑通、不对齐;差距如实列出)。base=max,无数据→—。"""
    if not (d and j):
        return "—"
    do, jo = d.get("out"), j.get("out")
    if not isinstance(do, (int, float)) or not isinstance(jo, (int, float)):
        return "—"
    base = max(do, jo)
    if base <= 0:
        return "0%"
    pct = abs(do - jo) / base * 100
    return f"{pct:.1f}%" + (" ⚠" if pct >= 10 else "")


def _norm_arch(s: str) -> str:
    """把 aarch64/arm64/ARM → ARM, x86_64/amd64/x86 → x86(幂等,兼容 raw 与已规范化)。"""
    p = (s or "").lower()
    if p in ("arm", "arm64", "aarch64") or "aarch64" in p or "arm64" in p:
        return "ARM"
    if p in ("x86", "x86_64", "amd64") or "x86" in p or "amd" in p:
        return "x86"
    return s or "?"


def _arch(path: str) -> str:
    p = path.lower()
    if "aarch64" in p or "arm64" in p or "_arm" in p:
        return "ARM"
    if "x86_64" in p or "x86" in p or "amd" in p:
        return "x86"
    return "?"


def _engine_short(e: str) -> str:
    if "daft" in e and "juicer" not in e:
        return "daft"
    if "datajuicer_native" in e or "dj_native" in e:
        return "dj"
    return e


def collect(dirs: list[str]) -> list[dict]:
    recs: list[dict] = []
    for d in dirs:
        for jf in glob.glob(os.path.join(d, "**", "*.json"), recursive=True):
            try:
                doc = json.load(open(jf, encoding="utf-8"))
            except Exception:
                continue
            if "engine_id" not in doc or "task_id" not in doc:
                continue
            m = doc.get("metrics") or {}
            # 逐算子(相6):rounds JSON 顶层 operator_timings_median(中位数) 优先,
            # 否则单跑 JSON 的 metrics.operator_timings。压成 {op,s,order}。
            raw_ops = doc.get("operator_timings_median") or m.get("operator_timings") or []
            ops = [
                {"op": o.get("dj_ops"), "s": o.get("median_s", o.get("elapsed_s")), "order": o.get("order")}
                for o in raw_ops if isinstance(o, dict)
            ]
            recs.append({
                "task": doc.get("task_id"),
                "engine": _engine_short(doc.get("engine_id", "")),
                "arch": (doc.get("resources") or {}).get("arch") or _arch(jf),
                "status": doc.get("status"),
                "in": m.get("input_rows"),
                "out": m.get("output_rows"),
                "elapsed": m.get("elapsed_s"),
                "ops": ops,
                "perf_lock": doc.get("perf_lock"),
            })
    return recs


def _fastest_ok(recs: list[dict], task: str, arch: str, engine: str,
                include_invalid: bool = False) -> dict | None:
    # 公平主表默认排除 perf_lock 判 fail 的结果；warn 表示披露但不阻断。
    cands = [
        r for r in recs
        if r["task"] == task and r["arch"] == arch and r["engine"] == engine
        and r["status"] == "ok" and isinstance(r["elapsed"], (int, float))
        and (include_invalid or not _lock_invalid(r))
    ]
    return min(cands, key=lambda r: r["elapsed"]) if cands else None


def render(recs: list[dict], include_suspicious: bool = False) -> str:
    tasks = sorted({r["task"] for r in recs})
    arches = sorted({r["arch"] for r in recs})
    lines: list[str] = []
    lines.append("# 双引擎对比 (Daft+Ray vs DataJuicer-native)")
    lines.append("")
    lines.append("> 数据须在 perflock(--check 绿)+ numactl 绑单节点下、用 run_perf_rounds 多轮采集方有效。")
    lines.append("> 每 (task,arch,engine) 取最快 ok(rounds JSON 的 elapsed_s=中位数)。daft/dj = daft_s ÷ dj_s(>1 → DJ 更快)。")
    if not include_suspicious:
        lines.append("> 默认排除 perf_lock 判 fail 的结果(fair_e2e pass/warn 可进主表;--include-suspicious 看全部)。")
    lines.append("")
    lines.append("| Task | Scope | Arch | in | out daft/dj | Δout | daft_s | dj_s | daft/dj |")
    lines.append("|---|---|---|--:|--:|--:|--:|--:|--:|")
    for task in tasks:
        for arch in arches:
            d = _fastest_ok(recs, task, arch, "daft", include_invalid=include_suspicious)
            j = _fastest_ok(recs, task, arch, "dj", include_invalid=include_suspicious)
            if not d and not j:
                continue
            ds = f"{d['elapsed']:.2f}" if d else "—"
            js = f"{j['elapsed']:.2f}" if j else "—"
            if _is_impl_divergent(task):
                ratio = "⚠分歧"  # 实现分歧,不作公平并列(方案 A)
            elif d and j and j["elapsed"]:
                ratio = f"{d['elapsed'] / j['elapsed']:.2f}×"
            else:
                ratio = "—"
            outs = f"{d['out'] if d else '—'}/{j['out'] if j else '—'}"
            inrows = (d or j)["in"]
            lines.append(
                f"| {task} | {_fair_scope(task)} | {arch} | {inrows} | {outs} | "
                f"{_out_div(d, j)} | {ds} | {js} | {ratio} |"
            )

    # 跨架构(同引擎 ARM÷x86),便于看架构差距
    lines.append("")
    lines.append("## 跨架构(同引擎 ARM_s ÷ x86_s)")
    lines.append("")
    lines.append("| Task | Engine | ARM_s | x86_s | ARM/x86 |")
    lines.append("|---|---|--:|--:|--:|")
    for task in tasks:
        for engine in ("daft", "dj"):
            a = _fastest_ok(recs, task, "ARM", engine, include_invalid=include_suspicious)
            x = _fastest_ok(recs, task, "x86", engine, include_invalid=include_suspicious)
            if not (a and x):
                continue
            r = f"{a['elapsed'] / x['elapsed']:.2f}×" if x["elapsed"] else "—"
            lines.append(f"| {task} | {engine} | {a['elapsed']:.2f} | {x['elapsed']:.2f} | {r} |")

    # 引擎输出差异(相2 决策:不对齐阈值、各自跑通、差距如实列出 → 后续大数据再评估)。
    # 差异源于语义'高度近似'的算子(daft stand-in ↔ DJ 原生),非输入不对等;
    # 输入同源由 scripts/validation/check_input_parity.py 单独保证(in 一致见下方对等门)。
    div_rows = []
    for task in tasks:
        for arch in arches:
            d = _fastest_ok(recs, task, arch, "daft", include_invalid=include_suspicious)
            j = _fastest_ok(recs, task, arch, "dj", include_invalid=include_suspicious)
            if (d and j and isinstance(d.get("out"), (int, float))
                    and isinstance(j.get("out"), (int, float)) and d["out"] != j["out"]):
                base = max(d["out"], j["out"]) or 1
                div_rows.append((task, arch, d["out"], j["out"], abs(d["out"] - j["out"]) / base * 100))
    if div_rows:
        lines.append("")
        lines.append("## 引擎输出差异(各自跑通,差距如实列出;非输入不对等)")
        lines.append("> 差异来自语义'高度近似'算子(daft stand-in ↔ DJ 原生);输入同源由 check_input_parity 保证。")
        lines.append("> 当前不对齐阈值,差距作为 benchmark 结果记录。Δout≥10%(⚠)者后续算子处理量已不同,")
        lines.append("> pipeline 级墙钟仅供参考,严格引擎并列看算子级(同输入量)。")
        lines.append("")
        lines.append("| Task | Arch | out daft | out dj | Δout |")
        lines.append("|---|---|--:|--:|--:|")
        for task, arch, do, jo, pct in sorted(div_rows, key=lambda r: -r[4]):
            flag = " ⚠" if pct >= 10 else ""
            lines.append(f"| {task} | {arch} | {do} | {jo} | {pct:.1f}%{flag} |")

    # 输入对等门:同一 task 的 input_rows 在各 arch/engine 间必须一致,否则跨架构/引擎对比无效。
    parity_bad = []
    for task in tasks:
        ins = {r["in"] for r in recs if r["task"] == task and r["status"] == "ok" and r["in"] is not None}
        if len(ins) > 1:
            detail = ", ".join(
                f"{r['engine']}/{r['arch']}={r['in']}"
                for r in recs if r["task"] == task and r["status"] == "ok" and r["in"] is not None
            )
            parity_bad.append((task, sorted(ins), detail))
    if parity_bad:
        lines.append("")
        lines.append("## ❌ 输入不对等(N 不一致 → 该行跨架构/引擎对比无效,先对齐输入)")
        for task, ins, detail in parity_bad:
            lines.append(f"- `{task}`: in={ins} → {detail}")

    divergent_seen = sorted({
        task for task in tasks if _is_impl_divergent(task)
        and any(r["task"] == task for r in recs)
    })
    if divergent_seen:
        lines.append("")
        lines.append("## 实现分歧(方案A:不作引擎公平并列,墙钟仅供参考)")
        for task in divergent_seen:
            lines.append(f"- `{task}`: {_divergent_reason(task)}")
        lines.append("> 跨架构(ARM÷x86 同引擎)仍有效;仅 daft↔dj 并列墙钟不可作结论。")

    scope_seen = sorted({(_fair_scope(task), task) for task in tasks})
    if scope_seen:
        lines.append("")
        lines.append("## Pipeline 语义 / 公平范围标注")
        lines.append("")
        lines.append("| Task | Scope | status | note |")
        lines.append("|---|---|---|---|")
        for scope, task in scope_seen:
            lines.append(f"| {task} | {scope} | {_pipeline_status(task)} | {_fair_note(task)} |")

    # 🔒 性能锁状态:公平主表的闭环依据。只有 profile=fair_e2e 且 status=pass 才有资格进上面主表。
    locked = [r for r in recs if _lock(r)]
    lines.append("")
    lines.append("## 🔒 性能锁状态(perf_lock)")
    if not locked:
        lines.append("> 本批 result JSON 未含 perf_lock(旧数据或未设 PERF_LOCK_PROFILE)。"
                     "公平主表口径只能靠人工保证;建议跑时设 PERF_LOCK_PROFILE=fair_e2e 启用闭环门禁。")
    else:
        lines.append("> 公平主表认 profile=fair_e2e 且 status ∈ {pass, warn}(warn=合规但有非阻塞提醒,如 swap_present);"
                     "status=fail 才排除。其余 profile 为归因/单引擎桶,不进公平 E2E 结论。")
        lines.append("")
        lines.append("| Task | Engine | Arch | profile | status | 进公平主表 | 违规码 | 警告码 |")
        lines.append("|---|---|---|---|:--:|:--:|---|---|")
        badge = {"pass": "🟢 pass", "warn": "🟡 warn", "fail": "🔴 fail"}
        for r in sorted(locked, key=lambda x: (x.get("task", ""), x.get("engine", ""), x.get("arch", ""))):
            pl = _lock(r)
            vio = "; ".join(v.get("code", "") for v in (pl.get("violations") or [])) or "—"
            wrn = "; ".join(w.get("code", "") for w in (pl.get("warnings") or [])) or "—"
            fair = "✅" if _lock_fair_eligible(r) else "—"
            lines.append(
                f"| {r.get('task')} | {r.get('engine')} | {r.get('arch')} | {pl.get('profile')} | "
                f"{badge.get(pl.get('status'), pl.get('status') or '—')} | {fair} | {vio} | {wrn} |"
            )
        invalid = [r for r in recs if _lock_invalid(r)]
        if invalid and not include_suspicious:
            lines.append("")
            lines.append("### 🔴 perf_lock 判 fail(已排除默认主表)")
            for r in sorted(invalid, key=lambda x: (x.get("task", ""), x.get("arch", ""))):
                pl = _lock(r)
                vio = "; ".join(v.get("code", "") for v in (pl.get("violations") or [])) or "—"
                lines.append(f"- `{r.get('task')}` [{r.get('engine')}/{r.get('arch')}] {pl.get('profile')}: {vio}")

    failed = [r for r in recs if r["status"] != "ok"]
    if failed:
        lines.append("")
        lines.append(f"## 失败 {len(failed)}")
        for r in failed:
            lines.append(f"- {r['task']} [{r['engine']}/{r['arch']}] status={r['status']}")
    return "\n".join(lines)


def _f(v) -> str:
    return f"{v:.2f}" if isinstance(v, (int, float)) else "—"


def _fmt_int(v) -> str:
    return f"{int(v):,}" if isinstance(v, (int, float)) else "—"


def _fmt_pct(v) -> str:
    return f"{v:.2f}%" if isinstance(v, (int, float)) else "—"


def _num_from_perf(s: str) -> int | float | None:
    tok = (s or "").strip().split()[0] if (s or "").strip() else ""
    if not tok or tok.startswith("<"):
        return None
    tok = tok.replace(",", "")
    try:
        return int(tok)
    except ValueError:
        try:
            return float(tok)
        except ValueError:
            return None


def parse_perf_stat_text(text: str | None) -> dict:
    """Parse generic perf stat output into stable counters.

    Different PMUs expose different events. Missing or '<not supported>' events are
    intentionally returned as None so cross-arch tables can render them as '—'.
    """
    counters: dict[str, int | float | None] = {}
    if not text:
        return counters
    event_map = {
        "task-clock": "task_clock_ms",
        "cycles": "cycles",
        "instructions": "instructions",
        "context-switches": "context_switches",
        "page-faults": "page_faults",
        "cache-references": "cache_references",
        "cache-misses": "cache_misses",
        "branches": "branches",
        "branch-misses": "branch_misses",
        "L1-dcache-loads": "l1d_loads",
        "L1-dcache-load-misses": "l1d_load_misses",
        "LLC-loads": "llc_loads",
        "LLC-load-misses": "llc_load_misses",
    }
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for event, key in event_map.items():
            if re.search(rf"(^|\s){re.escape(event)}(\s|$)", stripped):
                counters[key] = _num_from_perf(stripped)
                break
    cyc, inst = counters.get("cycles"), counters.get("instructions")
    if isinstance(cyc, (int, float)) and cyc:
        counters["ipc"] = (inst / cyc) if isinstance(inst, (int, float)) else None
    def pct(num_key: str, den_key: str, out_key: str) -> None:
        n, d = counters.get(num_key), counters.get(den_key)
        counters[out_key] = (n / d * 100) if isinstance(n, (int, float)) and isinstance(d, (int, float)) and d else None
    pct("cache_misses", "cache_references", "cache_miss_pct")
    pct("l1d_load_misses", "l1d_loads", "l1d_miss_pct")
    pct("llc_load_misses", "llc_loads", "llc_miss_pct")
    pct("branch_misses", "branches", "branch_miss_pct")
    return counters


def _bench_summary_files(paths: list[str]) -> list[str]:
    files: list[str] = []
    for p in paths:
        if os.path.isfile(p) and os.path.basename(p) == "summary.json":
            files.append(p)
        elif os.path.isdir(p):
            files.extend(glob.glob(os.path.join(p, "**", "summary.json"), recursive=True))
    return sorted(set(files))


def collect_bench_summaries(paths: list[str]) -> list[dict]:
    recs: list[dict] = []
    for fn in _bench_summary_files(paths):
        try:
            doc = json.load(open(fn, encoding="utf-8"))
        except Exception:
            continue
        if "case" not in doc or "engine" not in doc:
            continue
        art_dir = os.path.dirname(fn)
        perf_text = None
        perf_path = os.path.join(art_dir, "perf-stat.txt")
        if os.path.exists(perf_path):
            try:
                perf_text = open(perf_path, encoding="utf-8", errors="replace").read()
            except Exception:
                perf_text = None
        if not perf_text:
            perf_text = ((doc.get("diagnostics") or {}).get("perf_stat_tail"))
        bounds = doc.get("op_boundaries") or []
        op_names = [b.get("dj_ops") for b in bounds if isinstance(b, dict) and b.get("dj_ops")]
        recs.append({
            "case": doc.get("case"),
            "engine": _engine_short(doc.get("engine", "")),
            "arch": _norm_arch(doc.get("arch", "")),
            "status": doc.get("status"),
            "returncode": doc.get("returncode"),
            "perf_lock": doc.get("perf_lock"),
            "elapsed": doc.get("elapsed_s"),
            "in": doc.get("input_rows"),
            "out": doc.get("output_rows"),
            "peak_rss": doc.get("peak_tree_rss_mb"),
            "tree_cpu_total": ((doc.get("tree_cpu_time_s") or {}).get("total")),
            "op_boundaries": bounds,
            "ops": op_names,
            "artifact": art_dir,
            "perf": parse_perf_stat_text(perf_text),
        })
    return recs


# IPC 物理上限守卫:这些核上持续 IPC ≥ 6 不可能,几乎必是 perf 事件多路复用按覆盖率缩放的脏读
# (见 -d -d -d 致 x86 video_resize 报 9.47)。默认从对比表剔除并单列 suspicious,
# 避免 fastest-ok 误选到修复前的脏跑——无需手动清 bench-results 也能出干净表。
_SUSPICIOUS_IPC = 6.0


def _bench_ipc(r: dict):
    return (r.get("perf") or {}).get("ipc")


def _is_suspicious_ipc(r: dict) -> bool:
    ipc = _bench_ipc(r)
    return isinstance(ipc, (int, float)) and ipc >= _SUSPICIOUS_IPC


def _lock(r: dict) -> dict:
    return r.get("perf_lock") or {}


def _lock_status(r: dict) -> str | None:
    """perf_lock 评估状态:pass/warn/fail;无锁块返回 None。"""
    pl = _lock(r)
    return pl.get("status") if pl else None


def _lock_fair_eligible(r: dict) -> bool:
    """是否有资格进公平主表:profile=fair_e2e 且 status=pass/warn。"""
    pl = _lock(r)
    return bool(pl) and pl.get("profile") == "fair_e2e" and pl.get("status") in {"pass", "warn"}


def _lock_invalid(r: dict) -> bool:
    """perf_lock 判定 fail = 公平主表无效(默认与 suspicious 一并排除)。"""
    return _lock_status(r) == "fail"


def _profile_of(r: dict) -> str | None:
    """该记录的 perf_lock profile(fair_e2e/scale/smoke/attribution/engine_best);无锁块返回 None。"""
    return _lock(r).get("profile")


def _best_bench(recs: list[dict], case: str, engine: str, arch: str,
                include_suspicious: bool = False, profile: str | None = None) -> dict | None:
    cands = [
        r for r in recs
        if r.get("case") == case and r.get("engine") == engine and r.get("arch") == arch
        and r.get("status") == "ok" and isinstance(r.get("elapsed"), (int, float))
        and (include_suspicious or not _is_suspicious_ipc(r))
        and (include_suspicious or not _lock_invalid(r))
        and (profile is None or _profile_of(r) == profile)
    ]
    return min(cands, key=lambda r: r["elapsed"]) if cands else None


def render_bench_summaries(recs: list[dict], include_suspicious: bool = False,
                           profile: str | None = None) -> str:
    lines = ["# Bench Capture 跨架构硬件/RSS 对比"]
    lines.append("")
    lines.append("> 读取 bench-results/*/<arch>/<engine>/<case>/summary.json；每 case/engine/arch 取最快 ok。")
    lines.append("> perf 事件按 generic PMU 解析；架构不支持的事件显示为 —。单算子 bench 的 case 可视作算子级硬件证据。")
    if profile:
        lines.append(f"> **仅 profile={profile}** 的记录(--profile 过滤;混档时用它得到纯净表)。")
    if not include_suspicious:
        lines.append("> 默认排除 IPC 疑似脏点与 perf_lock 判定 fail 的记录(用 --include-suspicious 显示全部)。")
    lines.append("")
    lines.append("| Case | Engine | Ops | ARM_s | x86_s | ARM/x86 | ARM IPC | x86 IPC | ARM L1D miss | x86 L1D miss | ARM LLC miss | x86 LLC miss | ARM RSS MB | x86 RSS MB | ARM CPU_s | x86 CPU_s |")
    lines.append("|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    cases = sorted({r["case"] for r in recs})
    engines = sorted({r["engine"] for r in recs})
    emitted = False
    for case in cases:
        for engine in engines:
            a = _best_bench(recs, case, engine, "ARM", include_suspicious=include_suspicious, profile=profile)
            x = _best_bench(recs, case, engine, "x86", include_suspicious=include_suspicious, profile=profile)
            if not (a or x):
                continue
            emitted = True
            ops = ", ".join((a or x).get("ops") or []) or "—"
            ratio = f"{a['elapsed'] / x['elapsed']:.2f}×" if (a and x and x["elapsed"]) else "—"
            ap, xp = (a or {}).get("perf", {}), (x or {}).get("perf", {})
            lines.append(
                f"| {case} | {engine} | {ops} | {_f((a or {}).get('elapsed'))} | {_f((x or {}).get('elapsed'))} | {ratio} | "
                f"{_f(ap.get('ipc'))} | {_f(xp.get('ipc'))} | "
                f"{_fmt_pct(ap.get('l1d_miss_pct'))} | {_fmt_pct(xp.get('l1d_miss_pct'))} | "
                f"{_fmt_pct(ap.get('llc_miss_pct'))} | {_fmt_pct(xp.get('llc_miss_pct'))} | "
                f"{_f((a or {}).get('peak_rss'))} | {_f((x or {}).get('peak_rss'))} | "
                f"{_f((a or {}).get('tree_cpu_total'))} | {_f((x or {}).get('tree_cpu_total'))} |"
            )
    if not emitted:
        lines.append("| — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |")

    lines.append("")
    lines.append("## Raw Counters")
    lines.append("")
    lines.append("| Case | Engine | Arch | cycles | instructions | task-clock ms | ctx switches | page faults | artifact |")
    lines.append("|---|---|---|--:|--:|--:|--:|--:|---|")
    for r in sorted(recs, key=lambda x: (x.get("case", ""), x.get("engine", ""), x.get("arch", ""))):
        p = r.get("perf") or {}
        lines.append(
            f"| {r.get('case')} | {r.get('engine')} | {r.get('arch')} | "
            f"{_fmt_int(p.get('cycles'))} | {_fmt_int(p.get('instructions'))} | {_f(p.get('task_clock_ms'))} | "
            f"{_fmt_int(p.get('context_switches'))} | {_fmt_int(p.get('page_faults'))} | {r.get('artifact')} |"
        )

    suspicious = [r for r in recs if _is_suspicious_ipc(r)]
    if suspicious:
        lines.append("")
        lines.append(f"## ⚠️ 疑似多路复用脏点(IPC≥{_SUSPICIOUS_IPC:.0f},已排除默认表)")
        lines.append("> perf 事件超 PMU 计数器被复用缩放致 cycles/instructions 失真(如旧 -d -d -d 跑)。")
        lines.append("> 重采用显式小事件集即可修;此处仅列出供清理/排查,不参与上面对比。")
        for r in sorted(suspicious, key=lambda x: (x.get("case", ""), x.get("arch", ""))):
            lines.append(f"- `{r.get('case')}` [{r.get('engine')}/{r.get('arch')}] "
                         f"ipc={_bench_ipc(r):.2f} elapsed={r.get('elapsed')} artifact={r.get('artifact')}")

    # 🔒 性能锁状态:闭环判定的可视化——每条记录的 lock profile/status,
    # 公平主表只认 profile=fair_e2e 且 status=pass;attribution/engine_best 为归因/单引擎桶。
    locked = [r for r in recs if _lock(r)]
    lines.append("")
    lines.append("## 🔒 性能锁状态(perf_lock)")
    if not locked:
        lines.append("> 本批结果未含 perf_lock 块(旧数据或未启用)。跑 bench 时设 PERF_LOCK_PROFILE 即写入闭环门禁状态。")
    else:
        lines.append("> 公平主表读取 profile=fair_e2e 且 status ∈ {pass, warn}(warn=合规但有非阻塞提醒,如 swap_present);"
                     "status=fail 才排除。attribution/engine_best 仅作归因/单引擎桶,不进公平 E2E 结论。")
        lines.append("")
        lines.append("| Case | Engine | Arch | profile | status | 进公平主表 | not_for_fair | 违规码 | 警告码 |")
        lines.append("|---|---|---|---|:--:|:--:|:--:|---|---|")
        badge = {"pass": "🟢 pass", "warn": "🟡 warn", "fail": "🔴 fail"}
        for r in sorted(locked, key=lambda x: (x.get("case", ""), x.get("engine", ""), x.get("arch", ""))):
            pl = _lock(r)
            vio = "; ".join(v.get("code", "") for v in (pl.get("violations") or [])) or "—"
            wrn = "; ".join(w.get("code", "") for w in (pl.get("warnings") or [])) or "—"
            fair = "✅" if _lock_fair_eligible(r) else "—"
            nf = "是" if pl.get("not_for_fair_e2e_total") else "否"
            lines.append(
                f"| {r.get('case')} | {r.get('engine')} | {r.get('arch')} | {pl.get('profile')} | "
                f"{badge.get(pl.get('status'), pl.get('status') or '—')} | {fair} | {nf} | {vio} | {wrn} |"
            )
        invalid = [r for r in recs if _lock_invalid(r)]
        if invalid and not include_suspicious:
            lines.append("")
            lines.append("### 🔴 perf_lock 判定 invalid(status=fail,已排除默认对比表)")
            for r in sorted(invalid, key=lambda x: (x.get("case", ""), x.get("arch", ""))):
                pl = _lock(r)
                vio = "; ".join(v.get("code", "") for v in (pl.get("violations") or [])) or "—"
                lines.append(f"- `{r.get('case')}` [{r.get('engine')}/{r.get('arch')}] "
                             f"{pl.get('profile')}: {vio} (artifact={r.get('artifact')})")

    failed = [r for r in recs if r.get("status") != "ok" or r.get("returncode") not in (0, None)]
    if failed:
        lines.append("")
        lines.append("## 失败/不完整 Bundle")
        for r in failed:
            lines.append(f"- `{r.get('case')}` [{r.get('engine')}/{r.get('arch')}] status={r.get('status')} rc={r.get('returncode')} artifact={r.get('artifact')}")
    return "\n".join(lines)


# ---- 多轮稳定性聚合(正式报告口径:主结论用 median,非 fastest) ----

def _bench_rounds(recs: list[dict], case: str, engine: str, arch: str,
                  include_suspicious: bool = False, profile: str | None = None) -> list[dict]:
    """同 _best_bench 的入选门,但返回**全部**合格轮次(不取最快),供多轮统计。"""
    return [
        r for r in recs
        if r.get("case") == case and r.get("engine") == engine and r.get("arch") == arch
        and r.get("status") == "ok" and isinstance(r.get("elapsed"), (int, float))
        and (include_suspicious or not _is_suspicious_ipc(r))
        and (include_suspicious or not _lock_invalid(r))
        and (profile is None or _profile_of(r) == profile)
    ]


def _med(vals) -> float | None:
    nums = [v for v in vals if isinstance(v, (int, float))]
    return statistics.median(nums) if nums else None


def _cv_pct(vals) -> float | None:
    """变异系数 = 样本 stdev / mean × 100;N<2 或 mean=0 返回 None。"""
    nums = [v for v in vals if isinstance(v, (int, float))]
    if len(nums) < 2:
        return None
    m = statistics.mean(nums)
    return (statistics.stdev(nums) / m * 100.0) if m else None


def render_bench_stats(recs: list[dict], include_suspicious: bool = False,
                       profile: str | None = None) -> str:
    """多轮稳定性长表:每 (case,engine,arch) 聚合 min/median/max/cv% + 各硬件指标中位数。

    正式报告口径:主结论只看 elapsed_median;cv% 给波动;IPC/L1D/LLC/RSS/CPU_s 为归因证据。
    **写正式 fair 报告务必传 profile=fair_e2e(或 scale)**,否则会把 smoke/attribution 混进表。"""
    title_suffix = f" — profile={profile}" if profile else " — 全 profile 混合(写报告请用 --profile fair_e2e 过滤)"
    lines = [f"# Bench Capture 多轮稳定性统计{title_suffix}"]
    lines.append("")
    lines.append("> 每 (case,engine,arch) 聚合**全部合格轮次**(status=ok + perf_lock∈{pass,warn} + 非疑似IPC);fail/疑似默认排除。")
    lines.append("> 主口径 = elapsed_median(非最快值)。cv% = 样本 stdev÷mean×100(需 N≥2)。IPC/miss%/RSS/CPU_s 取各轮中位数。")
    if profile:
        profile_label = "公平表" if profile in {"fair_e2e", "scale"} else f"{profile} 功能/归因表"
        lines.append(f"> **仅 profile={profile}**:其他 profile 与无锁旧跑已剔除,得到纯净 {profile_label}。")
    else:
        lines.append("> ⚠ 未过滤 profile:表内可能混入 smoke/attribution/无锁旧跑(如 *_bench 微基准)。正式 fair 报告请加 `--profile fair_e2e`。")
    if not include_suspicious:
        lines.append("> --include-suspicious 可纳入 IPC 疑似脏点与 perf_lock fail 记录。")
    lines.append("")
    lines.append("| case | scope | engine | arch | rounds | min_s | median_s | max_s | cv% | IPC | L1D miss% | LLC miss% | RSS MB | CPU_s | lock(profile/status/warn) |")
    lines.append("|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|")
    cases = sorted({r["case"] for r in recs})
    engines = sorted({r["engine"] for r in recs})
    arches = sorted({r["arch"] for r in recs})
    medians: dict[tuple, float] = {}
    emitted = False
    for case in cases:
        for engine in engines:
            for arch in arches:
                rr = _bench_rounds(recs, case, engine, arch, include_suspicious, profile=profile)
                if not rr:
                    continue
                emitted = True
                el = [r["elapsed"] for r in rr]
                med_el = statistics.median(el)
                medians[(case, engine, arch)] = med_el
                statuses = [(_lock(r).get("status")) for r in rr if _lock(r)]
                lock_status = ("warn" if "warn" in statuses
                               else "pass" if "pass" in statuses
                               else (statuses[0] if statuses else "—"))
                lock_profile = next((_lock(r).get("profile") for r in rr if _lock(r)), "—")
                warns = sorted({w.get("code") for r in rr
                                for w in (_lock(r).get("warnings") or []) if w.get("code")})
                lock_cell = f"{lock_profile}/{lock_status}" + (f"/{','.join(warns)}" if warns else "")
                lines.append(
                    f"| {case} | {_fair_scope(case)} | {engine} | {arch} | {len(rr)} | "
                    f"{_f(min(el))} | {_f(med_el)} | {_f(max(el))} | {_fmt_pct(_cv_pct(el))} | "
                    f"{_f(_med([_bench_ipc(r) for r in rr]))} | "
                    f"{_fmt_pct(_med([(r.get('perf') or {}).get('l1d_miss_pct') for r in rr]))} | "
                    f"{_fmt_pct(_med([(r.get('perf') or {}).get('llc_miss_pct') for r in rr]))} | "
                    f"{_f(_med([r.get('peak_rss') for r in rr]))} | "
                    f"{_f(_med([r.get('tree_cpu_total') for r in rr]))} | {lock_cell} |"
                )
    if not emitted:
        lines.append("| — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |")

    lines.append("")
    lines.append("## 中位数跨架构比值 (ARM_median ÷ x86_median, >1 → x86 更快)")
    lines.append("")
    lines.append("| case | engine | ARM median_s | x86 median_s | ARM/x86 |")
    lines.append("|---|---|--:|--:|--:|")
    for case in cases:
        for engine in engines:
            a = medians.get((case, engine, "ARM"))
            x = medians.get((case, engine, "x86"))
            if a is None and x is None:
                continue
            ratio = f"{a / x:.2f}×" if (a and x) else "—"
            lines.append(f"| {case} | {engine} | {_f(a)} | {_f(x)} | {ratio} |")
    return "\n".join(lines)


def emit_bench_digest(paths: list[str]) -> str:
    """Compress bench_capture summaries into JSONL for manual cross-host relay."""
    recs = collect_bench_summaries(paths)
    out: list[str] = []
    for r in recs:
        out.append(json.dumps({
            "case": r.get("case"),
            "engine": r.get("engine"),
            "arch": _norm_arch(r.get("arch", "")),
            "status": r.get("status"),
            "returncode": r.get("returncode"),
            "perf_lock": r.get("perf_lock"),
            "elapsed": r.get("elapsed"),
            "in": r.get("in"),
            "out": r.get("out"),
            "peak_rss": r.get("peak_rss"),
            "tree_cpu_total": r.get("tree_cpu_total"),
            "op_boundaries": r.get("op_boundaries") or [],
            "ops": r.get("ops") or [],
            "artifact": r.get("artifact"),
            "perf": r.get("perf") or {},
        }, ensure_ascii=False))
    return "\n".join(out)


def load_bench_digests(files: list[str]) -> list[dict]:
    recs: list[dict] = []
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                r["arch"] = _norm_arch(r.get("arch", ""))
                r.setdefault("ops", [])
                r.setdefault("op_boundaries", [])
                r.setdefault("perf", {})
                r.setdefault("perf_lock", None)
                recs.append(r)
    return recs


def render_per_op(recs: list[dict]) -> str:
    """逐算子跨架构归因 + 固定开销拆分。需 per-op 剖析数据(materialize_policy=per_op)。

    固定开销 = elapsed − Σ算子墙钟(= scan/sink/Ray启动等不归属算子的部分)。
    媒体小 N 若开销占比高 → 印证'被开销稀释',此时算子级 ARM/x86 才是真算力差距。
    """
    lines = ["# 逐算子跨架构归因 (ARM vs x86, daft per-op 剖析)"]
    lines.append("> 固定开销 = elapsed − Σ算子(scan/sink/启动)。算子级 ARM/x86 才是去掉开销后的真算力差。")
    tasks = sorted({r["task"] for r in recs})
    any_op = False
    for task in tasks:
        a = _fastest_ok(recs, task, "ARM", "daft")
        x = _fastest_ok(recs, task, "x86", "daft")
        if not (a and x):
            continue
        a_ops, x_ops = a.get("ops") or [], x.get("ops") or []
        if not (a_ops and x_ops):
            continue
        any_op = True
        ea, ex = a["elapsed"], x["elapsed"]
        ax = {(o.get("order"), o.get("op")): o.get("s") for o in a_ops}
        xx = {(o.get("order"), o.get("op")): o.get("s") for o in x_ops}
        sum_a = sum(v for v in ax.values() if isinstance(v, (int, float)))
        sum_x = sum(v for v in xx.values() if isinstance(v, (int, float)))
        lines.append(f"\n## {task}  (in={a.get('in')})")
        lines.append("| 算子 | ARM_s | x86_s | ARM/x86 | ARM占比 |")
        lines.append("|---|--:|--:|--:|--:|")
        for key in sorted(set(ax) | set(xx), key=lambda k: (k[0] if k[0] is not None else 0)):
            sa, sx = ax.get(key), xx.get(key)
            ratio = f"{sa / sx:.2f}×" if (isinstance(sa, (int, float)) and isinstance(sx, (int, float)) and sx) else "—"
            share = f"{sa / ea * 100:.0f}%" if (isinstance(sa, (int, float)) and ea) else "—"
            lines.append(f"| {key[1]} | {_f(sa)} | {_f(sx)} | {ratio} | {share} |")
        oh_a, oh_x = ea - sum_a, ex - sum_x
        ohr = f"{oh_a / oh_x:.2f}×" if oh_x else "—"
        lines.append(f"| **固定开销(scan/sink/启动)** | {oh_a:.2f} | {oh_x:.2f} | {ohr} | {oh_a / ea * 100:.0f}% |")
        lines.append(f"| **总计 elapsed** | {ea:.2f} | {ex:.2f} | {ea / ex:.2f}× | 100% |")
    if not any_op:
        lines.append("\n(无逐算子数据 → 需 materialize_policy=per_op 重跑剖析才有逐算子墙钟。)")
    return "\n".join(lines)


def emit_digest(dirs: list[str]) -> str:
    """每个结果压成一行 JSONL(几行字,无 scp 也能手动复制粘贴汇总)。arch 用本机真实架构。"""
    import platform
    recs = collect(dirs)
    arch = _norm_arch(platform.machine())  # 本机架构规范化(ARM/x86),与渲染口径一致
    out = []
    for r in recs:
        out.append(json.dumps({
            "task": r["task"], "engine": r["engine"], "arch": arch,
            "in": r["in"], "out": r["out"], "elapsed": r["elapsed"], "status": r["status"],
            "ops": r.get("ops") or [],  # 逐算子(per-op 剖析跑才非空)
        }, ensure_ascii=False))
    return "\n".join(out)


def load_digests(files: list[str]) -> list[dict]:
    recs: list[dict] = []
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    r["arch"] = _norm_arch(r.get("arch", ""))  # 兼容 raw(aarch64/x86_64)digest
                    r.setdefault("ops", [])
                    recs.append(r)
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description="双引擎对齐对比表(支持无 scp 的 digest 汇总)")
    ap.add_argument("dirs", nargs="*", help="result JSON 目录(可多个,含两机两引擎)")
    ap.add_argument("--digest", action="store_true",
                    help="只输出本机 digest(每结果一行JSONL),复制粘贴到另一机汇总,免 scp")
    ap.add_argument("--from-digest", nargs="+", metavar="FILE",
                    help="从 digest 文件(可多个)渲染对比表,不读目录")
    ap.add_argument("--per-op", action="store_true",
                    help="逐算子跨架构归因 + 固定开销拆分(需 per-op 剖析数据)")
    ap.add_argument("--bench-summary", action="store_true",
                    help="读取 bench_capture artifact summary.json,输出 elapsed+IPC+cache+RSS 跨架构表")
    ap.add_argument("--bench-digest", action="store_true",
                    help="只输出 bench_capture digest(JSONL),用于两机无 scp 手动汇总")
    ap.add_argument("--from-bench-digest", nargs="+", metavar="FILE",
                    help="从 bench_capture digest 文件(可多个)渲染硬件/RSS 跨架构表")
    ap.add_argument("--include-suspicious", action="store_true",
                    help="bench 表中包含 IPC 疑似脏点与 perf_lock 判定 fail 的记录(默认排除)")
    ap.add_argument("--bench-stats", action="store_true",
                    help="多轮稳定性聚合(min/median/max/cv%+各指标中位数);配 --bench-summary 或 --from-bench-digest")
    ap.add_argument("--profile", metavar="NAME",
                    help="只聚合该 perf_lock profile 的记录(fair_e2e/scale/smoke/...);写正式 fair 报告用 --profile fair_e2e 得纯净表")
    ap.add_argument("--out", help="同时写出 markdown 文件")
    args = ap.parse_args()

    if args.from_bench_digest:
        recs = load_bench_digests(args.from_bench_digest)
        if not recs:
            raise SystemExit("bench digest 文件为空")
        md = (render_bench_stats(recs, include_suspicious=args.include_suspicious, profile=args.profile)
              if args.bench_stats
              else render_bench_summaries(recs, include_suspicious=args.include_suspicious, profile=args.profile))
        print(md)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(md + "\n")
            print(f"\n[wrote] {args.out}")
        return

    if args.bench_digest:
        if not args.dirs:
            raise SystemExit("--bench-digest 需指定 bench-results 目录或 summary.json")
        print(emit_bench_digest(args.dirs))
        return

    if args.bench_summary:
        if not args.dirs:
            raise SystemExit("--bench-summary 需指定 bench-results 目录或 summary.json")
        recs = collect_bench_summaries(args.dirs)
        if not recs:
            raise SystemExit("no bench_capture summary.json found under given dirs")
        md = (render_bench_stats(recs, include_suspicious=args.include_suspicious, profile=args.profile)
              if args.bench_stats
              else render_bench_summaries(recs, include_suspicious=args.include_suspicious, profile=args.profile))
        print(md)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(md + "\n")
            print(f"\n[wrote] {args.out}")
        return

    if args.from_digest:
        recs = load_digests(args.from_digest)
        if not recs:
            raise SystemExit("digest 文件为空")
    elif args.digest:
        if not args.dirs:
            raise SystemExit("--digest 需指定 result 目录")
        print(emit_digest(args.dirs))
        return
    else:
        if not args.dirs:
            raise SystemExit("需指定 result 目录,或用 --from-digest")
        recs = collect(args.dirs)
        if not recs:
            raise SystemExit("no result JSON found under given dirs")

    md = render_per_op(recs) if args.per_op else render(recs, include_suspicious=args.include_suspicious)
    print(md)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print(f"\n[wrote] {args.out}")


if __name__ == "__main__":
    main()
