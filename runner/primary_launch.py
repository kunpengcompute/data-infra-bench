"""Resolve the seven active business entries and their shared resource profile."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS", "TOKIO_WORKER_THREADS", "OPENCV_FOR_THREADS_NUM")


def load_inventory():
    return json.loads((ROOT / "configs/pipelines/primary_review.json").read_text())["pipelines"]


def execution_budget(profile, requested=None):
    policy = json.loads((ROOT / "configs/pipelines/primary_runtime.json").read_text())
    config = json.loads((ROOT / policy["profile_source"]).read_text())
    if policy["worker_cpu_slots"] != 1 or policy["worker_library_threads_per_slot"] != 1:
        raise ValueError("current Daft/B1 worker contract is one CPU slot; multi-thread workers need matching CPU reservations first")
    if profile not in {"smoke", "cross_arch"}:
        raise ValueError("select smoke or cross_arch")
    spec = config["profiles"][profile]
    cpus = requested if requested is not None else spec.get("ray_cpus", policy["smoke_cpus"])
    if type(cpus) is not int or cpus < 1:
        raise ValueError("CPU budget must be positive")
    if spec.get("ray_cpus") and cpus != spec["ray_cpus"]:
        raise ValueError("CPU override conflicts with cross_arch typical configuration")
    return {"profile": profile, "ray_cpus": cpus, "partitions": cpus, "actor_pool_total": cpus,
            "worker_cpu_slots": policy["worker_cpu_slots"],
            "worker_library_threads": policy["worker_library_threads_per_slot"],
            "total_gb": spec.get("total_gb"), "object_store_gb": spec.get("object_store_gb"),
            "input_unit_cap": True, "legacy_barrier_n1": False}


def execution_env(budget, original=None):
    env = dict(os.environ if original is None else original)
    # New launches cannot inherit experimental concurrency or cluster overrides.
    for key in list(env):
        if key.startswith("VOLC_UDF_") or key in {"VOLC_RAY_PROFILE_FILE", "RAY_ADDRESS", "THREADS_PER_PROC",
                    "VOLC_PARALLELISM_APPLY", "VOLC_RAY_FORCE_LOCAL_MINHASH", "VOLC_INPUT_ROW_CAP",
                    "VOLC_DEDUP_NATIVE_PROPAGATION", "VOLC_BATCH_MAPPER_UDF", "VOLC_PROCESS_UDF_OPS",
                    "LANCE_CPU_THREADS", "LANCE_IO_THREADS", "LANCE_FFMPEG_DECODER_THREADS"}:
            env.pop(key)
    env.update({key: str(budget["worker_library_threads"]) for key in THREAD_ENV})
    env.update(json.loads((ROOT / "configs/ray_profile.json").read_text())["system_env"])
    env.update(VOLC_PRIMARY_EXECUTION=json.dumps(budget), VOLC_RAY_PROFILE=budget["profile"],
               VOLC_PARALLELISM_APPLY="off", CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *[p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                                                       if p and p != str(ROOT)]])
    return env


def command_for(row, args, budget):
    out = args.out_dir.resolve()
    task = ROOT / row["task"]
    cpus = str(budget["ray_cpus"])
    prefix = [sys.executable]
    kind = row["id"]
    if kind in {"text", "image"}:
        profile = {"use_ray": True, "ray_num_cpus": int(cpus), "materialize_policy": "end",
                   "timing_tier": "p0", "into_partitions": int(cpus)}
        return prefix + ["-m", "runner.run_perf_suite", "--task", str(task), "--engine", "daft_ray",
                         "--out_dir", str(out / "artifacts"), "--cluster_profile", json.dumps(profile)]
    if kind in {"audio", "video"}:
        command = prefix + [str(ROOT / row["entry"]), "--task", str(task), "--use-ray", "--ray-num-cpus", cpus,
                            "--object-partitions", cpus, "--fanout-partitions", cpus,
                            "--segments-out", str(out / "segments.lance")]
        if args.objects_lance:
            command += ["--objects-lance", str(args.objects_lance.resolve())]
        if kind == "audio":
            command += ["--seg-dir", str(out / "clips"), "--skip-dj", "--json-out", str(out / "metrics.json")]
        else:
            command += ["--frame-partitions", cpus, "--frames-out", str(out / "frames.lance"),
                        "--failures-out", str(out / "frame_failures.lance"), "--json-out", str(out / "metrics.json")]
        return command
    if kind == "pdf":
        return prefix + [str(ROOT / row["entry"]), "--manifest", str(args.pdf_manifest), "--use-ray",
                         "--ray-num-cpus", cpus, "--object-partitions", cpus, "--udf-concurrency", cpus,
                         "--out-dir", str(out / "tables"), "--result-json", str(out / "result.json"),
                         "--metrics-json", str(out / "metrics.json")]
    if kind == "ads":
        needed = ("nusc_root", "media_python", "media_fork_root", "official")
        missing = [key for key in needed if not getattr(args, key)]
        if missing:
            raise ValueError(f"AD requires {missing}")
        command = prefix + [str(ROOT / row["entry"]), "--task", str(task), "--nusc-root", str(args.nusc_root),
                            "--media-python", str(args.media_python), "--media-fork-root", str(args.media_fork_root),
                            "--official", str(args.official), "--out-dir", str(out / "ads"),
                            "--executor", "ray", "--ray-profile", budget["profile"], "--ray-num-cpus", cpus,
                            "--ingest-partitions", cpus, "--partitions", cpus, "--udf-concurrency", cpus,
                            "--build-workers", cpus]
        for key in ("tables_dir", "tier", "sample_count", "media_engine_path", "media_importer"):
            if getattr(args, key) is not None:
                command += ["--" + key.replace("_", "-"), str(getattr(args, key))]
        return command
    if kind == "vector":
        if args.work_dir is None or args.machine is None:
            raise ValueError("vector requires prepared --work-dir and --machine")
        vector_task = json.loads(Path(args.vector_task or task).read_text())
        if not args.dry_run and vector_task.get("num_partitions") is None:
            raise ValueError("vector num_partitions must be frozen by Pilot before launching Ray")
        tiers = json.loads((ROOT / "configs/lance_vector_search.json").read_text())["tiers"]
        selected_tiers = set(vector_task["tiers"]) | {vector_task["build_tier"]}
        if any(tiers[t]["physical_cores"] > budget["ray_cpus"] for t in selected_tiers):
            raise ValueError("vector tier exceeds the selected Ray CPU budget; select a matching task/profile")
        command = prefix + [str(ROOT / row["entry"]), "run", "--task", str(args.vector_task or task),
                            "--work-dir", str(args.work_dir), "--machine", args.machine, "--out", str(out / "vector")]
        labels = args.vector_python or [f"V0={sys.executable}"]
        for label in labels:
            command += ["--python", label]
        command += ["--opt-build", str(args.opt_build)] if args.opt_build else ["--baseline-only"]
        return command
    raise ValueError(f"not an enabled pipeline: {kind}")


def run_vector_job(command, env, log_path, cpus):
    """Ray schedules the native Lance job; its existing per-step cgroups remain authoritative."""
    old_env = dict(os.environ)
    os.environ.clear()
    os.environ.update(env)
    ray = None
    try:
        import ray
        from runner.ray_profile import ray_init_args
        ray.init(address="local", include_dashboard=False, **ray_init_args(cpus))
        from runner.ray_profile import record_primary_runtime
        record_primary_runtime("vector_job", require_daft=False)
        @ray.remote(num_cpus=cpus)
        def execute(argv, child_env, output, root):
            with open(output, "w", encoding="utf-8") as log:
                return subprocess.run(argv, cwd=root, env=child_env, stdout=log, stderr=subprocess.STDOUT).returncode

        return ray.get(execute.remote(command, env, str(log_path), str(ROOT)))
    finally:
        if ray is not None:
            ray.shutdown()
        os.environ.clear()
        os.environ.update(old_env)


def verify_runtime_receipts(kind, directory, budget):
    expected = {"text": {"generic"}, "image": {"generic"}, "audio": {"audio"}, "video": {"video"},
                "pdf": {"pdf"}, "ads": {"ads_build", "ads_ingest", "ads_decode", "ads_b1"}, "vector": {"vector_job"}}[kind]
    records = [json.loads(path.read_text()) for path in directory.glob("*.json")]
    observed = {record["stage"] for record in records}
    invalid = any(r["ray_cpus"] != budget["ray_cpus"]
                  or not set(r.get("cpu_affinity", [])) <= set(budget.get("cpu_affinity", []))
                  or any(r.get("thread_env", {}).get(key) != str(budget["worker_library_threads"]) for key in THREAD_ENV)
                  for r in records)
    if not expected <= observed or invalid:
        raise RuntimeError(f"runtime resource evidence missing or inconsistent: expected {expected}, observed {observed}")
    return {"ok": True, "expected_stages": sorted(expected), "observed": records}


def main(argv=None):
    rows = load_inventory()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", choices=[r["id"] for r in rows])
    parser.add_argument("--profile", choices=("smoke", "cross_arch"), default="cross_arch")
    parser.add_argument("--ray-num-cpus", type=int)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    for name in ("objects-lance", "pdf-manifest", "nusc-root", "tables-dir", "media-python", "media-fork-root",
                 "official", "media-engine-path", "media-importer", "work-dir", "opt-build", "vector-task"):
        parser.add_argument("--" + name, type=Path,
                            default="configs/pdf_fixture_manifest.jsonl" if name == "pdf-manifest" else None)
    parser.add_argument("--tier")
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--machine", choices=("kunpeng950", "epyc9654"))
    parser.add_argument("--vector-python", action="append", metavar="LABEL=PATH")
    args = parser.parse_args(argv)
    try:
        row = next(r for r in rows if r["id"] == args.pipeline)
        budget = execution_budget(args.profile, args.ray_num_cpus)
        if args.pipeline == "vector":
            budget["native_cpu_placement"] = "per_tier"
        command = command_for(row, args, budget)
    except ValueError as exc:
        parser.error(str(exc))
    env = execution_env(budget)
    plan = {"case_id": row["case_id"], "pipeline": row["id"], "task": row["task"], "resources": budget,
            "command": command, "thread_env": {k: env[k] for k in THREAD_ENV},
            "removed_environment_keys": sorted(set(os.environ) - set(env)),
            "scope": "configured launch; not proof that useful work saturates every core"}
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if args.out_dir.exists():
        parser.error("output directory already exists; use a new run directory")
    from runner.ray_profile import read_host, resolve_profile, pinned_cpus
    resolved = resolve_profile(read_host(), args.profile, json.loads((ROOT / "configs/ray_profile.json").read_text()))
    if args.pipeline == "vector":
        # R1 needs 12 cores in one NUMA node, while R2 spreads 80 across nodes.
        # A fixed 10-per-node R2 mask would incorrectly make R1 impossible on 8-node hosts.
        from runner.vector_bench_resources import physical_cores
        cpus = sorted(os.sched_getaffinity(0))
        if sum(core.cpu in cpus for core in physical_cores()) < budget["ray_cpus"]:
            parser.error("not enough allowed physical cores for the native Ray job")
    else:
        cpus = pinned_cpus(resolved) or sorted(os.sched_getaffinity(0))[:budget["ray_cpus"]]
    if len(cpus) < budget["ray_cpus"]:
        parser.error("not enough allowed CPUs for the selected budget")
    for tid in os.listdir("/proc/self/task"):
        os.sched_setaffinity(int(tid), cpus)
    plan["cpu_affinity"] = cpus
    budget.update(cpu_affinity=cpus, receipt_dir=str(args.out_dir.resolve() / "runtime_receipts"))
    env = execution_env(budget)
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "launch.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    error = None
    try:
        if args.pipeline == "vector":
            rc = run_vector_job(command, env, args.out_dir / "pipeline.log", budget["ray_cpus"])
        else:
            with (args.out_dir / "pipeline.log").open("w", encoding="utf-8") as log:
                rc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            audit = verify_runtime_receipts(args.pipeline, Path(budget["receipt_dir"]), budget)
            (args.out_dir / "resource_audit.json").write_text(json.dumps(audit, indent=2))
    except Exception as exc:
        rc, error = 1, f"{type(exc).__name__}: {exc}"
    (args.out_dir / "exit.json").write_text(json.dumps({"exit_code": rc, "case_id": row["case_id"], "error": error}))
    return rc
