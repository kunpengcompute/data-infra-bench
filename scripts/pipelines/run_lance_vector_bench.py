#!/usr/bin/env python3
"""Lance 向量检索验收入口（docs/ops/EXTENDED_PIPELINES.md）。

子命令（依次执行，各段可单独重跑）：
  prepare     Cohere 分片 → dataset.lance + 查询集 + 过滤用索引（须用 V0 环境的 Python）
  conditions  按目标选择率算定并冻结四种场景的过滤条件 → conditions.json
  truth       精确真值 → truth/*.npz（不受资源档位限制）
  run         按版本与档位建索引、扫描查询 → <out>/results.jsonl（编排器本身不需要 Lance）
  report      → <out>/report.md、summary.json

示例（本地主机冒烟）：
  PY=python3
  $PY scripts/pipelines/run_lance_vector_bench.py prepare --task tasks/pipeline_lance_vector_search_smoke.json \\
      --source-dir <分片根目录> --work-dir <工作目录>
  $PY scripts/pipelines/run_lance_vector_bench.py conditions --task ... --work-dir ...
  $PY scripts/pipelines/run_lance_vector_bench.py truth --task ... --work-dir ...
  $PY scripts/pipelines/run_lance_vector_bench.py run --task ... --work-dir ... --machine devbox \\
      --python V0=/path/to/v0/bin/python --out <结果目录>
  $PY scripts/pipelines/run_lance_vector_bench.py report --out <结果目录>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONFIG = ROOT / "configs" / "lance_vector_search.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repo_sha() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _matrix(cfg: dict, task: dict) -> dict:
    return {**cfg["matrix"], **(task.get("matrix") or {})}


def opt_candidate_profile(cfg: dict, task: dict, identity: dict) -> tuple[dict, dict]:
    """Opt-in V0/OPT profile; keep the public V0 configuration and its validation intact."""
    import copy
    import re

    if not isinstance(identity.get("commit"), str) or not re.fullmatch(r"[0-9a-f]{40}", identity["commit"]):
        raise ValueError("OPT commit must be a full SHA")
    if not all(isinstance(identity.get(k), str) and identity[k].strip()
               for k in ("repo", "expected_version_prefix")):
        raise ValueError("OPT repo and expected_version_prefix are required")
    features = identity.get("features", ["IVF_RQ"])
    if (not isinstance(features, list) or not all(isinstance(f, str) for f in features)
            or "IVF_RQ" not in features or set(features) - {"IVF_RQ", "PCA", "SVE_DIST_TABLE"}):
        raise ValueError("OPT features must explicitly describe supported IVF_RQ/PCA/SVE_DIST_TABLE")
    if identity.get("base_build") or identity.get("query_only_reuses") not in (None, "V0"):
        raise ValueError("OPT is independent or explicitly reuses V0; no V1/V2 dependency")
    picks = identity.get("cherry_pick", [])
    if not isinstance(picks, list) or any(not isinstance(p, str) or not re.fullmatch(r"[0-9a-f]{40}", p) for p in picks):
        raise ValueError("OPT cherry_pick entries must be full SHAs")
    result, candidate_task = copy.deepcopy(cfg), copy.deepcopy(task)
    result["builds"] = {"V0": copy.deepcopy(cfg["builds"]["V0"]),
                        "OPT": {**copy.deepcopy(identity), "features": list(features)}}
    for machine in result["machines"].values():
        machine["builds"] = ["V0", "OPT"]
    for machine in candidate_task.get("machine_builds", {}):
        candidate_task["machine_builds"][machine] = ["V0", "OPT"]
    if "PCA" not in features:
        candidate_task.setdefault("matrix", {})["pca_dimensions"] = []
    candidate_task["candidate_profile"] = "V0_OPT"
    return result, candidate_task


def cmd_prepare(a, cfg, task) -> int:
    from runner.vector_bench_data import prepare

    d = task["dataset"]
    source = dict(d.get("source") or {"kind": "parquet"})
    if source.get("rowmap"):
        source["rowmap"] = str(ROOT / source["rowmap"])       # 对照表随代码入库，按仓库路径解析
    if a.parquet:
        if not source.get("rowmap"):
            raise ValueError("--parquet requires a task with a pinned Cohere row map")
        source["kind"] = "parquet"
    manifest = prepare(Path(a.source_dir), Path(a.work_dir), langs=d.get("langs") or None,
                       base_rows=int(d["base_rows"]), n_queries=int(d["queries"]), mode=d["mode"],
                       seed=int(d["seed"]), geo_cfg=cfg["geo"], rows_per_file=int(d["rows_per_file"]),
                       data_storage_version=d["data_storage_version"], hash_sources=not a.no_hash,
                       source=source)
    print(json.dumps({"counts": manifest["counts"], "filter_indexes": manifest["filter_indexes"]}, ensure_ascii=False))
    return 0


def cmd_source_files(a, cfg, task) -> int:
    from runner.vector_bench_data import load_fbin_rowmap, mapped_parquet_selection

    dataset = task["dataset"]
    rowmap_path = (dataset.get("source") or {}).get("rowmap")
    if not rowmap_path:
        raise ValueError("source-files requires a task with a pinned Cohere row map")
    rowmap = load_fbin_rowmap(ROOT / rowmap_path)
    _, segments = mapped_parquet_selection(rowmap, dataset.get("langs") or None,
                                           dataset["base_rows"] + dataset["queries"], dataset["mode"])
    print(json.dumps({"repo": rowmap["repo"], "revision": rowmap["revision"],
                      "files": sorted({segment.file for segment in segments})}, indent=2))
    return 0


def cmd_conditions(a, cfg, task) -> int:
    from runner.vector_bench_truth import build_conditions, load_attributes

    wd = Path(a.work_dir)
    m = _matrix(cfg, task)
    attrs = load_attributes(str(wd / "dataset.lance"))
    conds = build_conditions(attrs, m["scenarios"], m["selectivities"], cfg["geo"])
    (wd / "conditions.json").write_text(json.dumps({"rows": len(attrs["row_id"]), "conditions": conds},
                                                   ensure_ascii=False, indent=1) + "\n")
    for c in conds:
        print(f"{c['id']:28s} rows={c['rows']:>10d} selectivity={c['selectivity']:.5f}  {c['filter']}")
    return 0


def cmd_truth(a, cfg, task) -> int:
    from runner.vector_bench_truth import compute_truth

    meta = compute_truth(Path(a.work_dir), max(_matrix(cfg, task)["k"]),
                         block_rows=int(task.get("truth_block_rows", 65536)), repo_sha=_repo_sha())
    print(json.dumps({k: meta[k] for k in ("k_max", "queries", "elapsed_s")}, ensure_ascii=False))
    return 0


def build_gate_violations(cfg: dict, label: str, env: dict, machine_arch: str | None) -> list[str]:
    """正式模式下一个版本环境不满足的条件；空列表表示通过。"""
    bc = cfg["builds"].get(label)
    if bc is None:
        return [f"{label} 不在 configs/lance_vector_search.json 的 builds 中"]
    v: list[str] = []
    if machine_arch and env.get("machine") != machine_arch:
        v.append(f"{label} 环境架构 {env.get('machine')} 与机器配置 {machine_arch} 不符")
    if not str(env.get("lance_version", "")).startswith(bc["expected_version_prefix"]):
        v.append(f"{label} 环境的 Lance 版本 {env.get('lance_version')} 与配置 {bc['expected_version_prefix']} 不符")
    if "PCA" in bc["features"] and not env.get("supports_pca"):
        v.append(f"{label} 应支持 PCA，但其环境的 create_index 没有 pca 参数")
    info = env.get("build_info")
    if not info:
        v.append(f"{label} 环境缺 BUILD_INFO.json（须用 scripts/env/build_lance_variant.sh 构建）")
        return v
    want = cfg["builds"][bc["base_build"]]["commit"] if bc.get("base_build") else bc["commit"]
    if info.get("commit") != want:
        v.append(f"{label} 环境构建自 {info.get('commit')}，配置要求 {want}")
    if label == "OPT" and info.get("repo") != bc["repo"]:
        v.append(f"OPT 构建来源 {info.get('repo')} 与候选身份 {bc['repo']} 不符")
    if list(info.get("cherry_picks") or []) != list(bc.get("cherry_pick") or []):
        v.append(f"{label} 环境的 cherry-pick {info.get('cherry_picks')} 与配置 {bc.get('cherry_pick')} 不符")
    if not info.get("installed_native_lib_sha256") or info["installed_native_lib_sha256"] != env.get("native_lib_sha256"):
        v.append(f"{label} 环境实际安装的 Lance 原生库与构建记录不一致（可能被覆盖安装）")
    if "SVE_DIST_TABLE" in bc["features"]:
        sve = env.get("sve") or {}
        if info.get("sve_dist_table_built") is not True:
            v.append(f"{label} 构建记录显示 SVE 距离表未编译（Skipping build of SVE dist_table）")
        if not sve.get("hwcap_sve") or sve.get("thread_vector_length_bytes") != 32:
            v.append(f"{label} 运行线程的 SVE 向量长度为 {sve.get('thread_vector_length_bytes')} 字节"
                     f"（hwcap_sve={sve.get('hwcap_sve')}），SVE 距离表要求 32 字节，运行时会退回 NEON")
    return v


def _probe_envs(pythons: dict[str, str]) -> dict:
    import tempfile

    envs = {}
    for label, py in pythons.items():
        with tempfile.TemporaryDirectory() as td:
            spec, out = Path(td) / "s.json", Path(td) / "o.json"
            spec.write_text("{}")
            subprocess.run([py, str(ROOT / "runner" / "vector_bench_run.py"), "worker", "--op", "env",
                            "--spec", str(spec), "--out", str(out)], check=True)
            envs[label] = _load(out)
    return envs


def truth_binding_violations(work_dir: Path, k_needed: int, *, check_data: bool = True) -> list[str]:
    """真值必须由当前的数据清单、条件与查询生成，且文件未被替换；库表基础数据片段须与清单冻结的指纹一致。"""
    import numpy as np

    td = work_dir / "truth"
    if not (td / "meta.json").exists():
        return ["缺 truth/meta.json，先执行 truth"]
    meta = _load(td / "meta.json")
    v = []
    for key, f in (("manifest_sha256", "manifest.json"), ("conditions_sha256", "conditions.json"),
                   ("queries_sha256", "queries.npy")):
        if meta.get(key) != _sha(work_dir / f):
            v.append(f"{f} 与生成真值时不同（真值已过期，须重新执行 truth）")
    manifest = _load(work_dir / "manifest.json")
    if manifest.get("queries_sweep_order_sha256") != _sha(work_dir / "queries_sweep_order.npy"):
        v.append("queries_sweep_order.npy 与数据清单记录不符")
    if check_data:
        from runner.vector_bench_data import data_fingerprint_violations

        v += data_fingerprint_violations(str(work_dir / "dataset.lance"), manifest.get("data_fingerprint"))
    nq = len(np.load(work_dir / "queries.npy", mmap_mode="r"))
    if meta.get("queries") != nq:
        v.append(f"真值查询数 {meta.get('queries')} ≠ 当前查询数 {nq}")
    if int(meta.get("k_max", 0)) < k_needed:
        v.append(f"真值 k_max={meta.get('k_max')} 小于矩阵所需 k={k_needed}")
    conds = {c["id"]: c for c in _load(work_dir / "conditions.json")["conditions"]}
    if set(conds) != set(meta.get("files", {})):
        v.append("真值覆盖的条件与 conditions.json 不一致")
    for cid, f in meta.get("files", {}).items():
        p = td / f["file"]
        if not p.exists() or _sha(p) != f["sha256"]:
            v.append(f"真值文件 {f['file']} 缺失或被修改")
        elif cid in conds and conds[cid]["rows"] != f["subset_rows"]:
            v.append(f"条件 {cid} 的子集行数与真值记录不符")
    return v


def cmd_run(a, cfg, task) -> int:
    from runner.vector_bench_run import orchestrate
    from runner.vector_bench_resources import page_cache_storage_violations

    if task.get("num_partitions") is None:
        raise SystemExit("任务未固定 num_partitions（须由 Pilot 确定后写入任务文件）")
    pythons = dict(p.split("=", 1) for p in a.python)
    if task.get("candidate_profile") == "V0_OPT" and set(pythons) != {"V0", "OPT"}:
        raise SystemExit("V0/OPT candidate requires exactly --python V0=... and --python OPT=...")
    machines = cfg["machines"]
    if a.machine not in machines and a.machine not in (task.get("machine_builds") or {}):
        raise SystemExit(f"未知机器 {a.machine}；可选：{sorted(machines)}")
    wd = Path(a.work_dir)
    storage_v = page_cache_storage_violations([wd / "dataset.lance"])
    if storage_v and not a.dev:
        raise SystemExit("数据存储未通过门禁：\n  " + "\n  ".join(storage_v))
    m = _matrix(cfg, task)
    truth_v = truth_binding_violations(wd, max(m["k"]))
    if truth_v:                                  # 真值绑定任何模式都不放宽
        raise SystemExit("真值与当前输入不匹配：\n  " + "\n  ".join(truth_v))
    envs = _probe_envs(pythons)
    if "dynamic" in m["probe_modes"]:            # 动态模式是必测项，任何模式都不放宽，在建索引之前拒绝
        no_dyn = sorted(label for label, env in envs.items() if not env.get("supports_search_effort"))
        if no_dyn:
            versions = "、".join(f"{x}={envs[x].get('lance_version')}" for x in no_dyn)
            raise SystemExit(f"这些环境的 Lance 不支持 search_effort，不能测动态模式：{versions}")
    arch = machines.get(a.machine, {}).get("arch")
    waivers = {label: build_gate_violations(cfg, label, env, arch) for label, env in envs.items()}
    waivers = {k: v for k, v in waivers.items() if v}
    if waivers and not a.dev:
        raise SystemExit("版本环境未通过门禁：\n  " + "\n  ".join(x for v in waivers.values() for x in v))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiers = a.tiers.split(",") if a.tiers else task["tiers"]
    meta = {"repo_sha": _repo_sha(), "config_sha256": _sha(CONFIG), "task": task, "machine": a.machine,
            "pythons": pythons, "envs": envs, "tiers": tiers, "build_tier": a.build_tier or task["build_tier"],
            "cold": a.cold, "dev_mode": a.dev, "dev_waivers": waivers, "storage_violations": storage_v,
            "manifest_sha256": _sha(wd / "manifest.json"), "conditions_sha256": _sha(wd / "conditions.json"),
            "truth_meta_sha256": _sha(wd / "truth" / "meta.json")}
    meta["effective_config_sha256"] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    (out / "effective_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str) + "\n")
    res, failures = orchestrate(work_dir=wd, task=task, cfg=cfg, machine=a.machine, pythons=pythons, tiers=tiers,
                                build_tier=meta["build_tier"], allow_unlimited=a.dev, cold=a.cold, out_dir=out,
                                only_configs=a.configs.split(",") if a.configs else None)
    print(f"[vector-bench] results: {res}；失败步骤 {len(failures)} 个")
    for f in failures:
        print(f"  {f}")
    return 1 if failures else 0


def cmd_report(a, cfg, task) -> int:
    from runner.vector_bench_report import write_report

    out = Path(a.out)
    print(f"[vector-bench] report: {write_report(out / 'results.jsonl', out, cfg['matrix']['recall_target'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sources = sub.add_parser("source-files", help="List the public parquet shards needed for a pinned task")
    sources.add_argument("--task", required=True)
    for name in ("prepare", "conditions", "truth", "run"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True)
        p.add_argument("--work-dir", required=True)
        if name == "prepare":
            p.add_argument("--source-dir", required=True)
            p.add_argument("--parquet", action="store_true", help="Read the pinned shards directly instead of fbin")
            p.add_argument("--no-hash", action="store_true", help="不计算源文件 sha256，只核对文件头、行数与版本记录（2 亿行 fbin 约 819 GB，逐字节哈希耗时数十分钟）")
        if name == "run":
            p.add_argument("--machine", required=True)
            p.add_argument("--python", action="append", required=True, metavar="LABEL=PATH")
            p.add_argument("--out", required=True)
            p.add_argument("--opt-build", type=Path, default=None,
                           help="Explicit V0/OPT candidate identity JSON; separate environments, no required PCA/SVE")
            p.add_argument("--baseline-only", action="store_true", help="Run only the frozen V0 baseline, without PCA/SVE variants")
            p.add_argument("--tiers", default=None, help="逗号分隔；默认取任务文件")
            p.add_argument("--build-tier", default=None)
            p.add_argument("--configs", default=None, help="只跑这些配置（逗号分隔，如 IVF_RQ_b1,IVF_RQ_b1_pca256）")
            p.add_argument("--cold", action="store_true", help="每个测量点前清空页缓存（需 root，勿在共享机器上用）")
            p.add_argument("--dev", action="store_true",
                           help="开发冒烟：放宽版本 / 构建记录 / SVE 门禁，无 cgroup 时不加限制；放宽项写入 run_meta，"
                                "结果不得用于验收")
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = _load(CONFIG)
    task = _load(Path(a.task)) if getattr(a, "task", None) else {}
    if a.cmd == "run":
        if a.baseline_only and a.opt_build:
            ap.error("--baseline-only and --opt-build are mutually exclusive")
        if not a.opt_build:
            if len(a.python) != 1 or not a.python[0].startswith("V0="):
                ap.error("baseline requires one --python V0=PATH; use --opt-build for a comparison")
            task.setdefault("matrix", {})["pca_dimensions"] = []
            task["machine_builds"] = {name: ["V0"] for name in {*cfg["machines"], *task.get("machine_builds", {})}}
    if getattr(a, "opt_build", None):
        cfg, task = opt_candidate_profile(cfg, task, _load(a.opt_build))
        task["opt_identity_sha256"] = _sha(a.opt_build)
    return {"source-files": cmd_source_files, "prepare": cmd_prepare, "conditions": cmd_conditions, "truth": cmd_truth, "run": cmd_run,
            "report": cmd_report}[a.cmd](a, cfg, task)


if __name__ == "__main__":
    sys.exit(main())
