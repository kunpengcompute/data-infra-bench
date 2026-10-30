#!/usr/bin/env python3
"""并行度 sweep 聚合器：读一批 run_perf_rounds 产物，出 N→时延曲线 + 最优并行度。

输入：sweep 根目录，结构由 sweep_cpu_budget.sh 落成
    <root>/<arch>/N<budget>/<task_id>__<engine>__rounds.json

每个 rounds.json 已是 run_perf_rounds 的多轮聚合(median_s/p95/cv/high_variance)。
本脚本只做**跨 N 的横向归并**，不重算轮内统计。

产出三张表：
  ① per-(task,engine,arch) 各自最优 N      —— 单机单引擎该配几个 worker
  ② 跨架构公共最优 N (minimax)             —— 一套配置两架构都不吃亏时选哪个 N
  ③ USL 拟合 α/β/预测峰值 N*               —— 解释曲线为什么压平/为什么回退

用法：
    # 单机：扫完直接出报告
    python scripts/bench/sweep_report.py --root <sweep_root> --md out.md --json out.json

    # 跨机：两台主机无共享 FS 时，各机先出 --json，再把两份报告拿到一处合并（不要 cp -r 合目录）
    python scripts/bench/sweep_report.py --merge arm.json x86.json --md merged.md --json merged.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

# rounds.json 文件名：<task_id>__<engine>__rounds.json（task_id 可能含 @v0）
_FN = re.compile(r"^(?P<task>.+)__(?P<engine>[^_].*?)__rounds\.json$")


def _load_rows(root: str) -> list[dict]:
    """扫 <root>/<arch>/N<budget>/*__rounds.json → 扁平记录。"""
    rows: list[dict] = []
    for path in glob.glob(os.path.join(root, "*", "N*", "*__rounds.json")):
        rel = os.path.relpath(path, root)
        parts = rel.split(os.sep)
        if len(parts) < 3:
            continue
        arch, nbucket = parts[0], parts[1]
        m = _FN.match(os.path.basename(path))
        if not m or not nbucket.startswith("N"):
            continue
        try:
            budget = int(nbucket[1:])
        except ValueError:
            continue
        try:
            doc = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        rnd = doc.get("rounds") or {}
        cp = doc.get("cluster_profile") or {}
        task_id = doc.get("task_id") or m.group("task")
        engine = doc.get("engine_id") or m.group("engine")
        rows.append({
            "arch": arch,
            "budget": budget,
            "task": task_id,
            "engine": engine,
            "status": doc.get("status"),
            "median_s": rnd.get("median_s"),
            "p95_s": rnd.get("p95_s"),
            "cv": rnd.get("cv"),
            "high_variance": rnd.get("high_variance"),
            "throughput": rnd.get("throughput_rows_per_s"),
            "cpu_budget": cp.get("ray_num_cpus") or cp.get("dj_np") or budget,
            "warmup": rnd.get("warmup"),
            "measured": rnd.get("measured"),
            "input_rows": (doc.get("metrics") or {}).get("input_rows"),
            "cluster_profile": cp,
            "out_dir": os.path.dirname(path),
            "provenance": _provenance(os.path.dirname(path), task_id, engine),
        })
    return rows


def _provenance(round_out_dir: str, task_id: str, engine: str) -> dict:
    """从原始每轮 result JSON 捞运行声明（rounds.json 只留 3 个 metrics 字段，不带 env）。

    性能对比必须声明：task JSON / engine / input rows / fixture /
    warmup·repeats / 机器和并行度 / 输出目录 / xarch·xdj 环境版本指纹 / input parity gate。
    这些只在 `<out_dir>/.rounds/<task_id>__<engine>/measure_*/<uuid>.json` 里齐全。

    顺带：把 lib_versions 带进 report，`--merge` 两机报告后就能自动 diff 出环境漂移
    （torch 2.12.1 vs 2.12.0 这种差异之前只能靠手工核对才发现）。
    """
    pat = os.path.join(round_out_dir, ".rounds", f"{task_id}__{engine}", "measure_*", "*.json")
    cand = sorted(glob.glob(pat))
    if not cand:
        return {}
    try:
        d = json.load(open(cand[0], encoding="utf-8"))
    except Exception:
        return {}
    env = (d.get("resources") or {}).get("env") or {}
    spec = d.get("task_spec") or {}
    inp = spec.get("input") or {}
    return {
        "task_json": _task_json_from_command(env.get("command")),
        "fixture": inp.get("path") or inp.get("manifest_path"),
        "fixture_id": inp.get("fixture_id"),
        "hostname": env.get("hostname"),
        "kernel": env.get("kernel"),
        "os": env.get("os"),
        "python_exe": env.get("python_exe"),
        "python_version": env.get("python_version"),
        "conda_env": env.get("conda_env"),
        "cpu_logical": env.get("cpu_logical"),
        "cpu_physical": env.get("cpu_physical"),
        "mem_total_gb": env.get("mem_total_gb"),
        "git_sha": env.get("git_sha"),
        "git_dirty": env.get("git_dirty"),
        "lib_versions": env.get("lib_versions") or {},
    }


def _task_json_from_command(command: str | None) -> str | None:
    if not command:
        return None
    m = re.search(r"--task\s+(\S+)", command)
    return m.group(1) if m else None


def _series(rows: list[dict]) -> dict[tuple, list[dict]]:
    """按 (task, engine, arch) 分组，每组按 budget 升序，仅保留 status=ok 且有 median。"""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["status"] != "ok" or not isinstance(r["median_s"], (int, float)):
            continue
        groups.setdefault((r["task"], r["engine"], r["arch"]), []).append(r)
    for k in groups:
        groups[k].sort(key=lambda r: r["budget"])
    return groups


def _knee(series: list[dict], eps: float = 0.05) -> int | None:
    """拐点：从小到大，第一处"再翻倍 N 提速 < eps(默认5%)"的 N。

    speedup(N) = t(min_N)/t(N)。相邻两点提速增量小于 eps 视为收益枯竭 → 取前一个 N。
    没有明显拐点(一直在提速/一直在退化)返回 None，交给最优 N 兜底。
    """
    pts = [(s["budget"], s["median_s"]) for s in series if s["median_s"] > 0]
    if len(pts) < 3:
        return None
    base = pts[0][1]
    prev_speedup = base / pts[0][1]
    for i in range(1, len(pts)):
        sp = base / pts[i][1]
        if sp - prev_speedup < eps:
            return pts[i - 1][0]
        prev_speedup = sp
    return None


def _solve3(a: list[list[float]], b: list[float]) -> list[float] | None:
    """3×3 高斯消元（带部分主元）。无解/奇异返回 None。避免为 3 个未知数引 numpy。"""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-14:
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(3):
            if r == c:
                continue
            f = m[r][c] / m[c][c]
            for k in range(c, 4):
                m[r][k] -= f * m[c][k]
    return [m[i][3] / m[i][i] for i in range(3)]


def usl_fit(budgets: list[int], medians: list[float]) -> dict | None:
    """拟合 Universal Scalability Law (Gunther)，返回 α(竞争)/β(一致性)/预测峰值 N*。

    模型  X(N) = N / D(N)，  D(N) = 1 + α(N-1) + βN(N-1)      # X = 容量(吞吐)

    ⚠️ 不要求 N=1 在测点里。教科书写法把 S(N)=t(1)/t(N) 代进去，隐含 base_N=1；
    若拿 base_N=8 冒充串行基线，观测 S(8)=1 而模型认为 S(8)≈1.4，整条曲线被钉在错误
    原点上，α 会被推到 0.6+（"60% 串行"的荒谬值）、R² 转负。实测踩过这个坑。

    正解：把归一化常数当第三个待拟合参数。吞吐 ∝ 1/t，故 X(N) = k/t(N)，k 未知：
        N/D(N) = k/t(N)  →  D(N) = N·t(N)/k
        →  α·(N-1) + β·N(N-1) − γ·N·t(N) = −1,   γ := 1/k
    对 (α, β, γ) 仍是线性的 → 3×3 最小二乘，任意 N 网格都能拟合（需 ≥3 点）。

    α：串行/竞争份额（早期压平的元凶，堆核收益递减但不转负）。
    β：一致性/协调开销（曲线掉头向下的元凶）；β>0 才存在有限峰值。
    N* = sqrt((1-α)/β)：理论最优并发。

    ⚠️ 仍存在的前提：每 worker 固定开销（如各加载一次模型）随 N 线性增长，会被误算进
    α/β。放大数据量摊薄固定开销后重拟合，α/β 才可作正式结论。
    """
    pts = [(int(n), float(t)) for n, t in zip(budgets, medians) if t and t > 0]
    if len(pts) < 3:
        return None
    pts.sort()
    base_N, base_t = pts[0]

    # 正规方程：每点一行 [N-1, N(N-1), -N·t(N)] · [α,β,γ]ᵀ = -1
    rows = [[(n - 1.0), n * (n - 1.0), -n * t] for n, t in pts]
    ata = [[sum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
    atb = [sum(r[i] * -1.0 for r in rows) for i in range(3)]
    sol = _solve3(ata, atb)
    if sol is None:
        return None
    alpha, beta, gamma = sol
    if gamma <= 0:  # k=1/γ 必须为正（吞吐正比 1/t）；否则拟合发散，不出结论
        return None

    def x_hat(n: int) -> float:
        d = 1.0 + alpha * (n - 1) + beta * n * (n - 1)
        return n / d if d > 0 else float("nan")

    # 相对 base_N 的加速比：观测 t(base)/t(N)，模型 X(N)/X(base) —— 消掉未知 k，可比。
    x_base = x_hat(base_N)
    obs = [base_t / t for _, t in pts]
    pred = [x_hat(n) / x_base for n, _ in pts]
    mean = sum(obs) / len(obs)
    ss_tot = sum((o - mean) ** 2 for o in obs)
    ss_res = sum((o - p) ** 2 for o, p in zip(obs, pred))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else None

    # N* 的三种情形要分清（曾把 α>=1 误报成 "β<=0"）：
    #   α>=1  串行份额吃满，并行无收益 → 最优 N=1（不管 β 多大）
    #   β<=0  区间内没观察到回退 → 峰值在已测 N 之外，得扩大 N 再测
    #   否则  N* = sqrt((1-α)/β)
    peak_n: float | None = None
    notes: list[str] = []
    if alpha >= 1.0:
        peak_n = 1.0
        notes.append(f"α={alpha:.3f}≥1：无可并行份额（切分区净负收益），最优 N=1")
    elif beta <= 1e-12:
        notes.append("β<=0：测试区间内未见回退，峰值在已测最大 N 之外（需扩大 N 再测）")
    else:
        peak_n = ((1.0 - alpha) / beta) ** 0.5
        if peak_n < 1.0:  # 数学上 N*<1 无意义：并行任何一步都是净负收益
            peak_n = 1.0
            notes.append(f"N*<1（α={alpha:.3f} 近 1）：并行无收益，最优 N=1")

    # 拟合可信度：R² 低说明 USL 形状根本没描述住这条曲线，α/β/N* 都不该引用。
    if r2 is not None and r2 < 0.9:
        notes.append(f"R²={r2:.3f}<0.9：USL 拟合不可信，勿引用 α/β/N*")
    # N* 落在测点区间外 = 外推，只能当"下一轮往哪扫"的提示，不能当结论。
    if peak_n is not None and (peak_n < base_N or peak_n > pts[-1][0]):
        notes.append(f"N*={peak_n:.1f} 在实测区间 [{base_N},{pts[-1][0]}] 之外（外推值，需补测）")

    return {
        "alpha_contention": round(alpha, 6),
        "beta_coherency": round(beta, 8),
        "peak_N_predicted": round(peak_n, 1) if peak_n else None,
        "peak_N_note": "；".join(notes) or None,
        "r2_on_speedup": round(r2, 4) if r2 is not None else None,
        "fit_trustworthy": bool(r2 is not None and r2 >= 0.9),
        "base_N": base_N,
        "observed_speedup": [round(o, 3) for o in obs],
        "predicted_speedup": [round(p, 3) for p in pred],
        "fit_points": len(pts),
    }


def _cross_arch(per_series: list[dict]) -> list[dict]:
    """② 跨架构公共最优 N（minimax）：对每个 (task,engine)，在两架构都测过的 N 里，
    选"两架构里较慢那个也最快"的 N —— 即 min over N of max over arch of median_s。

    只吃 per_series（不吃原始 rows），所以跨机 --merge 的报告也能算这张表。
    """
    by_te: dict[tuple, dict[str, dict[int, float]]] = {}
    for r in per_series:
        d = by_te.setdefault((r["task"], r["engine"]), {})
        d[r["arch"]] = dict(zip(r["budgets"], r["median_s"]))

    common = []
    for (task, engine), archmap in sorted(by_te.items()):
        if len(archmap) < 2:
            continue  # 只有一个架构测过，无跨架构公共口径
        shared_N = set.intersection(*[set(m.keys()) for m in archmap.values()])
        if not shared_N:
            continue
        scored = [(N, max(m[N] for m in archmap.values())) for N in sorted(shared_N)]
        best_N, best_worst = min(scored, key=lambda x: x[1])
        # 各架构自身最优 N —— 用来判断口径①(等预算) 与口径②(峰值对峰值) 是否重合
        own_best = {a: min(m, key=m.get) for a, m in archmap.items()}
        common.append({
            "task": task, "engine": engine,
            "archs": sorted(archmap.keys()),
            "shared_budgets": sorted(shared_N),
            "common_best_N": best_N,
            "worst_arch_median_s_at_common_N": round(best_worst, 4),
            "per_arch_best_N": own_best,
            "iso_budget_equals_peak_to_peak": len(set(own_best.values())) == 1
                                              and next(iter(own_best.values())) == best_N,
            "note": "minimax：该 N 让两架构里较慢的一方也最快（一套配置两架构都不吃亏）",
        })
    return common


def build_report(rows: list[dict]) -> dict:
    groups = _series(rows)

    per_series = []
    for (task, engine, arch), s in sorted(groups.items()):
        best = min(s, key=lambda r: r["median_s"])
        base = s[0]  # 最小 N（通常 N=1）作扩展基线
        speedup_at_best = round(base["median_s"] / best["median_s"], 2) if best["median_s"] else None
        budgets = [r["budget"] for r in s]
        medians = [r["median_s"] for r in s]
        per_series.append({
            "task": task, "engine": engine, "arch": arch,
            "budgets": budgets,
            "median_s": medians,
            "cv": [r["cv"] for r in s],
            "best_N": best["budget"],
            "best_median_s": best["median_s"],
            "knee_N": _knee(s),
            "base_N": base["budget"],
            "speedup_best_vs_base": speedup_at_best,
            "any_high_variance": any(r.get("high_variance") for r in s),
            "usl": usl_fit(budgets, medians),
            # 运行声明：取该系列任一点即可，同系列同环境同 fixture
            "input_rows": s[0].get("input_rows"),
            "warmup": s[0].get("warmup"),
            "measured_rounds": s[0].get("measured"),
            "out_dir": os.path.dirname(s[0].get("out_dir") or ""),
            "cluster_profile_example": s[0].get("cluster_profile"),
            "provenance": s[0].get("provenance") or {},
        })

    return {
        "per_series": per_series,
        "cross_arch_common": _cross_arch(per_series),
        "env_diff": _env_diff(per_series),
    }


def _env_diff(per_series: list[dict]) -> dict:
    """按 (engine) 比较各架构的 lib_versions，列出**不一致**的包。

    为什么单列出来：vectorize 整条链跑在 torch 上，两机 torch 版本不同(2.12.1 vs 2.12.0)
    就意味着跨架构的绝对时延比值带着版本混淆 —— 各架构**内部**的 N→时延曲线仍然有效，
    但"ARM 比 x86 慢 1.4×"这类结论不能写。之前这个差异是手工 diff 才发现的，现在自动摊出来。
    """
    by_engine: dict[str, dict[str, dict]] = {}
    for r in per_series:
        libs = (r.get("provenance") or {}).get("lib_versions") or {}
        if libs:
            by_engine.setdefault(r["engine"], {})[r["arch"]] = libs

    out: dict[str, dict] = {}
    for engine, archmap in sorted(by_engine.items()):
        if len(archmap) < 2:
            continue
        names = sorted({k for libs in archmap.values() for k in libs})
        mismatch = {}
        for name in names:
            vals = {a: libs.get(name) for a, libs in archmap.items()}
            if len({str(v) for v in vals.values()}) > 1:
                mismatch[name] = vals
        out[engine] = {
            "archs": sorted(archmap),
            "mismatched": mismatch,
            "comparable": not mismatch,
        }
    return out


def merge_reports(paths: list[str]) -> dict:
    """跨机合并：两台主机各自出的 report JSON 合成一份，重算跨架构表。

    两台机器没有共享文件系统，`cp -r` 合目录不可行；各机跑完 --json 后把报告拿到一处
    `--merge a.json b.json` 即可。同 (task,engine,arch) 重复时后者覆盖前者并告警。
    """
    merged: dict[tuple, dict] = {}
    for p in paths:
        doc = json.load(open(p, encoding="utf-8"))
        for r in doc.get("per_series", []):
            key = (r["task"], r["engine"], r["arch"])
            if key in merged:
                print(f"[sweep_report][WARN] {key} 在多份报告中出现，用 {p} 的覆盖")
            # 旧版报告没有 usl 字段（加 USL 拟合之前跑的），这里就地补算，免得重跑 sweep
            if not r.get("usl"):
                r["usl"] = usl_fit(r.get("budgets") or [], r.get("median_s") or [])
            merged[key] = r
    per_series = [merged[k] for k in sorted(merged)]
    if not per_series:
        raise SystemExit("[sweep_report] --merge 的报告里没有 per_series")
    return {
        "per_series": per_series,
        "cross_arch_common": _cross_arch(per_series),
        "env_diff": _env_diff(per_series),
    }


def _md(report: dict) -> str:
    L = ["# 并行度 sweep 报告（CPU 预算 N = ray_num_cpus = dj_np）", ""]
    L += ["> median_s 为多轮中位；speedup = t(base_N)/t(best_N)；knee_N = 再翻倍收益<5% 的拐点。",
          "> cv>5% 的点标 ⚠️（该 N 抖动大，结论慎用，建议补轮）。", ""]

    L += ["## ① 各 (pipeline, 引擎, 架构) 自身最优并行度", ""]
    L += ["| task | engine | arch | N 序列 | best_N | best_median_s | knee_N | speedup(best/base) | 抖动 |",
          "|---|---|---|---|--:|--:|--:|--:|:--:|"]
    for r in report["per_series"]:
        curve = " → ".join(f"{n}:{m:.1f}s" for n, m in zip(r["budgets"], r["median_s"]))
        warn = "⚠️" if r["any_high_variance"] else ""
        L.append(f"| {r['task']} | {r['engine']} | {r['arch']} | {curve} | "
                 f"**{r['best_N']}** | {r['best_median_s']:.2f} | "
                 f"{r['knee_N'] if r['knee_N'] is not None else '—'} | "
                 f"{r['speedup_best_vs_base'] if r['speedup_best_vs_base'] is not None else '—'}× | {warn} |")

    L += ["", "## ② 跨架构公共最优并行度（minimax，一套配置两架构都不吃亏）", ""]
    if report["cross_arch_common"]:
        L += ["| task | engine | 架构 | 公共 N 候选 | **公共最优 N** | 较慢架构在该 N 的 median_s | 各架构自身最优 N | 等预算=峰值对峰值 |",
              "|---|---|---|---|--:|--:|---|:--:|"]
        for c in report["cross_arch_common"]:
            own = ", ".join(f"{a}:{n}" for a, n in sorted(c["per_arch_best_N"].items()))
            same = "✅" if c["iso_budget_equals_peak_to_peak"] else "⚠️ 冲突"
            L.append(f"| {c['task']} | {c['engine']} | {'+'.join(c['archs'])} | "
                     f"{','.join(map(str, c['shared_budgets']))} | **{c['common_best_N']}** | "
                     f"{c['worst_arch_median_s_at_common_N']:.2f} | {own} | {same} |")
        L += ["", "> 「等预算=峰值对峰值」✅ 表示两架构自身最优 N 相同且等于公共最优 N —— "
              "此时口径①(同 N 等预算，fair_e2e 的 require_ray_dj_cpu_budget_equal) 与口径②(各跑自身峰值) "
              "给出同一配置，跨架构公平对比无两难。⚠️ 则须在报告里分别列两套数。"]
    else:
        L.append("_（暂无两架构都测过的同一 (task,engine)；两架构 sweep 都跑完后此表才出）_")

    L += ["", "## ③ USL 拟合（Universal Scalability Law）", ""]
    L += ["| task | engine | arch | α 竞争 | β 一致性 | 预测峰值 N* | R²(加速比) | 备注 |",
          "|---|---|---|--:|--:|--:|--:|---|"]
    for r in report["per_series"]:
        u = r.get("usl")
        if not u:
            L.append(f"| {r['task']} | {r['engine']} | {r['arch']} | — | — | — | — | 点数不足(<3) |")
            continue
        ok = u.get("fit_trustworthy")
        peak = (f"**{u['peak_N_predicted']}**" if ok else f"~~{u['peak_N_predicted']}~~") \
            if u["peak_N_predicted"] else "—"
        r2s = f"{u['r2_on_speedup']}" if u["r2_on_speedup"] is not None else "—"
        L.append(f"| {r['task']} | {r['engine']} | {r['arch']} | {u['alpha_contention']:.4f} | "
                 f"{u['beta_coherency']:.6f} | {peak} | {'✅' if ok else '❌'} {r2s} | "
                 f"{u['peak_N_note'] or ''} |")
    L += ["", "> α = 竞争(串行份额)：早期压平的元凶，堆核收益递减但不转负。",
          "> β = 一致性(协调开销)：曲线掉头向下的元凶；β>0 才有有限峰值 N* = √((1-α)/β)。",
          "> 拟合用三参数形式（α,β,γ=1/k），**不要求 N=1 在测点里**；R²<0.9 的行 N* 打删除线，不可引用。",
          "> **⚠️ 拟合前提**：若 pipeline 存在**每 worker 固定开销**（如每个 Ray worker 各加载一次模型），"
          "该开销随 N 增长会被误算进 α/β，导致 N* 失真 —— 小数据量下尤甚。放大行数摊薄固定开销后重拟合，"
          "α/β 才可作正式结论。"]

    L += _md_run_declaration(report)
    L += _md_env_diff(report)

    L += ["", "---", "*口径：smoke/attribution 级并行度扫描，用于选 worker 数，非正式跨架构性能结论。*"]
    return "\n".join(L) + "\n"


def _md_run_declaration(report: dict) -> list[str]:
    """④ 运行声明 —— 性能对比必须列全的项。"""
    L = ["", "## ④ 运行声明", ""]
    any_prov = any(r.get("provenance") for r in report["per_series"])
    if not any_prov:
        L.append("_（缺原始轮次 JSON，无法出具运行声明；报告缺少运行声明，不可作为对比依据）_")
        return L
    L += ["| task | engine | arch | task JSON | fixture | input rows | warmup/轮 | 机器 | git |",
          "|---|---|---|---|---|--:|:--:|---|---|"]
    for r in report["per_series"]:
        p = r.get("provenance") or {}
        machine = f"{p.get('hostname', '?')} · {p.get('cpu_physical', '?')}物理/{p.get('cpu_logical', '?')}逻辑核"
        git = f"{(p.get('git_sha') or '?')[:8]}{'（dirty）' if p.get('git_dirty') else ''}"
        L.append(f"| {r['task']} | {r['engine']} | {r['arch']} | {p.get('task_json') or '?'} | "
                 f"{p.get('fixture') or '?'} | {r.get('input_rows') or '?'} | "
                 f"{r.get('warmup')}/{r.get('measured_rounds')} | {machine} | {git} |")
    L += ["", f"并行度：三旋钮同设 N（`{json.dumps(report['per_series'][0].get('cluster_profile_example') or {}, ensure_ascii=False)}` 为示例）。",
          f"输出目录：`{report['per_series'][0].get('out_dir') or '?'}`（各 arch 各自 root）。",
          "",
          "> ⚠️ **input parity gate**（files / bytes / sha256_rollup / partition_spec）不在本报告范围。"
          "两机 fixture 是否同源须由 `scripts/validation/check_scale_parity.py` 单独证明，"
          "未通过前跨架构数值不可比。"]
    return L


def _md_env_diff(report: dict) -> list[str]:
    """⑤ 跨架构环境指纹 diff —— 有任何不一致，跨架构绝对时延比值就不可引用。"""
    diff = report.get("env_diff") or {}
    L = ["", "## ⑤ 跨架构环境指纹一致性", ""]
    if not diff:
        L.append("_（只有单架构数据，或缺环境指纹；两架构报告 `--merge` 后此表才有意义）_")
        return L
    for engine, info in diff.items():
        archs = " vs ".join(info["archs"])
        if info["comparable"]:
            L.append(f"- **{engine}**（{archs}）：库版本完全一致 ✅ 跨架构时延可比。")
            continue
        L += [f"- **{engine}**（{archs}）：❌ **{len(info['mismatched'])} 个库版本不一致**，"
              "各架构**内部**的 N→时延曲线仍有效，但跨架构的绝对时延比值带版本混淆，不可写入结论。", ""]
        L += ["| package | " + " | ".join(info["archs"]) + " |",
              "|---|" + "---|" * len(info["archs"])]
        for name, vals in sorted(info["mismatched"].items()):
            L.append(f"| {name} | " + " | ".join(str(vals.get(a) or "缺失") for a in info["archs"]) + " |")
        L.append("")
    L.append("> 环境是否符合 pin：`python scripts/env/check_env_pins.py --env <xarch|xdj> --python <path>`")
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description="并行度 sweep 聚合器")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--root", help="sweep 根目录(含 <arch>/N<budget>/*.rounds.json)")
    g.add_argument("--merge", nargs="+", metavar="REPORT.json",
                   help="跨机合并：多份各机产出的 report JSON，重算跨架构表"
                        "（两台主机无共享 FS 时，不要 cp -r 合目录）")
    ap.add_argument("--md", default=None, help="markdown 报告输出路径(默认打印到 stdout)")
    ap.add_argument("--json", default=None, help="结构化 JSON 输出路径")
    args = ap.parse_args()

    if args.merge:
        report = merge_reports(args.merge)
    else:
        rows = _load_rows(args.root)
        if not rows:
            raise SystemExit(f"[sweep_report] {args.root} 下没找到任何 __rounds.json")
        report = build_report(rows)
    md = _md(report)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"[sweep_report] markdown -> {args.md}")
    else:
        print(md)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[sweep_report] json -> {args.json}")


if __name__ == "__main__":
    main()
