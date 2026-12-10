"""Resolve the seven active business entries and their shared resource profile."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS", "TOKIO_WORKER_THREADS", "OPENCV_FOR_THREADS_NUM",
              # ffmpeg 子进程的解码 / 滤镜 / 编码线程（ops._ffmpeg_utils.limit_threads）；不设置时 ffmpeg 按核数自开线程，
              # 多个 worker 各自多线程会超出作业的 CPU 预算。
              "VOLC_FFMPEG_THREADS")
LANCE_THREAD_ENV = ("LANCE_CPU_THREADS", "LANCE_IO_THREADS")
RECORDED_THREAD_ENV = THREAD_ENV + LANCE_THREAD_ENV + ("LANCE_FFMPEG_DECODER_THREADS",)
PROFILES = ("smoke", "cross_arch", "machine_max", "oob")

# Scheduling knobs a launch may override with --tuning (baseline calibration).
# Only execution placement, partitioning, concurrency and thread pools; operators, their parameters
# and native replacements (e.g. native_length_filter) are not tunable here.
_INT, _BOOL01 = "int", "bool01"
_LANCE_ENV = {"LANCE_CPU_THREADS": _INT, "LANCE_IO_THREADS": _INT}
# Thread pools of Daft's native engine (Rust rayon / tokio). The controlled thread policy sets both to 1 so that
# each Ray worker stays on one core, but Daft runs its native engine in a single RaySwordfishActor per node, which
# that setting turns single-threaded: on 16 CPUs the same text query took about 2.6 times as long with 1 thread
# as with the pools unset, and on a large budget the Swordfish process keeps only one or two cores busy.
DAFT_NATIVE_THREAD_ENV = ("RAYON_NUM_THREADS", "TOKIO_WORKER_THREADS")
_DAFT_THREAD_ENV = {name: _INT for name in DAFT_NATIVE_THREAD_ENV}
_GENERIC_ENV = {"VOLC_UDF_CONCURRENCY": _INT, "VOLC_UDF_USE_PROCESS": _BOOL01, "VOLC_PROCESS_UDF_OPS": "ops",
                "VOLC_UDF_BATCH_SIZE": _INT, **_LANCE_ENV, **_DAFT_THREAD_ENV}
TUNABLE = {
    "text": {"profile": {"into_partitions": _INT, "fuse_mappers": "bool"},
             "env": {**_GENERIC_ENV, "VOLC_DEDUP_NATIVE_PROPAGATION": _BOOL01, "VOLC_DEDUP_NATIVE_THREADS": _INT},
             "args": {}},
    "image": {"profile": {"into_partitions": _INT, "fuse_mappers": "bool"}, "env": dict(_GENERIC_ENV), "args": {}},
    "audio": {"profile": {}, "env": {**_LANCE_ENV, **_DAFT_THREAD_ENV},
              "args": {"object-partitions": _INT, "fanout-partitions": _INT}},
    "video": {"profile": {}, "env": {**_LANCE_ENV, **_DAFT_THREAD_ENV},
              "args": {"object-partitions": _INT, "fanout-partitions": _INT, "frame-partitions": _INT,
                       "object-order": ("input", "largest_first")}},
    "pdf": {"profile": {}, "env": {**_LANCE_ENV, **_DAFT_THREAD_ENV},
            "args": {"object-partitions": _INT, "udf-concurrency": _INT, "udf-mode": ("actor_pool", "process"),
                     "document-order": ("input", "largest_first")}},
    "ads": {"profile": {}, "env": {**_DAFT_THREAD_ENV, "VOLC_ADS_UDF_TRACE": _BOOL01},
            "args": {"udf-batch-size": _INT, "ingest-partitions": _INT, "partitions": _INT, "udf-concurrency": _INT, "build-workers": _INT}},
    "vector": {"profile": {}, "env": {}, "args": {}},
}
# Knobs that size an actor or thread pool inside the job; they may not exceed the job's CPU budget.
_BUDGET_CAPPED = {"VOLC_UDF_CONCURRENCY", "VOLC_DEDUP_NATIVE_THREADS", "LANCE_CPU_THREADS", "udf-concurrency",
                  "build-workers", *DAFT_NATIVE_THREAD_ENV}


def _tuning_value(name, kind, value):
    if kind == _INT:
        if type(value) is not int or value < 1:
            raise ValueError(f"tuning {name} must be a positive integer")
        return value
    if kind == _BOOL01:
        if value not in (0, 1, True, False):
            raise ValueError(f"tuning {name} must be 0 or 1")
        return "1" if value else "0"
    if kind == "bool":
        if type(value) is not bool:
            raise ValueError(f"tuning {name} must be true or false")
        return value
    if kind == "ops":
        if not isinstance(value, str) or not all(op.replace("_", "").isalnum() for op in value.split(",") if op):
            raise ValueError(f"tuning {name} must be a comma-separated operator list")
        return value
    if value not in kind:
        raise ValueError(f"tuning {name} must be one of {', '.join(kind)}")
    return value


def load_tuning(kind, source, budget):
    """Validate a --tuning file ({"profile": {}, "env": {}, "args": {}}) against TUNABLE[kind]."""
    raw = json.loads(Path(source).read_text(encoding="utf-8")) if not isinstance(source, dict) else source
    allowed = TUNABLE[kind]
    unknown = set(raw) - {"profile", "env", "args", "_note"}
    if unknown:
        raise ValueError(f"tuning sections not supported: {sorted(unknown)}")
    out = {}
    for section in ("profile", "env", "args"):
        values = raw.get(section) or {}
        extra = sorted(set(values) - set(allowed[section]))
        if extra:
            raise ValueError(f"{kind} cannot tune {section} {extra}; allowed: {sorted(allowed[section]) or 'none'}")
        out[section] = {name: _tuning_value(name, allowed[section][name], value) for name, value in values.items()}
    for section in ("env", "args"):
        for name, value in out[section].items():
            if name in _BUDGET_CAPPED and int(value) > budget["ray_cpus"]:
                raise ValueError(f"tuning {name}={value} exceeds the {budget['ray_cpus']}-CPU budget")
    if int(out["env"].get("LANCE_IO_THREADS", 2)) < 2:
        raise ValueError("LANCE_IO_THREADS below 2 hangs Lance writes (AD ingest); use >= 2 or leave it unset")
    return out


def apply_tuning(command, kind, tuning, budget):
    """Return the tuned command and record thread / extra env in the budget (receipts check thread_env)."""
    command = list(command)
    if tuning["profile"]:
        index = command.index("--cluster_profile") + 1
        command[index] = json.dumps({**json.loads(command[index]), **tuning["profile"]})
    for name, value in tuning["args"].items():
        flag = "--" + name
        if flag in command:
            command[command.index(flag) + 1] = str(value)
        else:
            command += [flag, str(value)]
    thread_keys = set(LANCE_THREAD_ENV) | set(DAFT_NATIVE_THREAD_ENV)
    if budget.get("thread_policy") == "controlled":
        budget["thread_env"] = {**(budget.get("thread_env") or {}),
                                **{k: str(v) for k, v in tuning["env"].items() if k in thread_keys}}
    budget["tuning_env"] = {k: str(v) for k, v in tuning["env"].items()
                            if k not in thread_keys or budget.get("thread_policy") != "controlled"}
    budget["tuning"] = tuning
    return command


def load_inventory():
    return json.loads((ROOT / "configs/pipelines/primary_review.json").read_text())["pipelines"]


LEGACY_PDF_MANIFEST = "configs/pdf_fixture_manifest.jsonl"


def pdf_manifest_for(task_path):
    """PDF deep-entry manifest: the task's fixed `deep_entry.manifest` (data-root relative), else the legacy registry."""
    task = json.loads(Path(task_path).read_text(encoding="utf-8"))
    manifest = (task.get("deep_entry") or {}).get("manifest")
    return manifest or LEGACY_PDF_MANIFEST


def task_mock_provenance(row):
    """七条统一记录 Mock 标识（Mock 规范 §三.2）：从该条 task 的步骤与参数派生；无 Mock 时 has_mock=false。

    两层/AD/向量入口自身的结果文件不写这个字段，所以统一入口在 launch.json 里为七条都写一份。
    """
    from ops.mock_provenance import mock_manifest
    steps = json.loads((ROOT / row["task"]).read_text(encoding="utf-8")).get("pipeline") or []
    out = mock_manifest([s for s in steps if isinstance(s, dict)])
    out["source"] = row["task"]
    return out


def execution_budget(profile, requested=None, host=None):
    """Resource budget of one launch. Thread policy and CPU binding come from primary_runtime.json per profile:
    cross_arch / smoke / machine_max are controlled (thread pools set explicitly), oob keeps library defaults."""
    policy = json.loads((ROOT / "configs/pipelines/primary_runtime.json").read_text())
    config = json.loads((ROOT / policy["profile_source"]).read_text())
    if policy["worker_cpu_slots"] != 1 or policy["worker_library_threads_per_slot"] != 1:
        raise ValueError("current Daft/B1 worker contract is one CPU slot; multi-thread workers need matching CPU reservations first")
    if profile not in PROFILES:
        raise ValueError(f"select one of {', '.join(PROFILES)}")
    spec = config["profiles"][profile]
    rules = policy["profiles"][profile]
    total_gb, store_gb = spec.get("total_gb"), spec.get("object_store_gb")
    if profile == "machine_max":
        from runner.ray_profile import read_host, resolve_profile
        resolved = resolve_profile(host or read_host(), profile, config)
        cpus, total_gb, store_gb = resolved["ray_cpus"], resolved["total_gb"], resolved["object_store_gb"]
        if requested is not None and requested != cpus:
            raise ValueError("CPU override conflicts with machine_max (derived from this machine's memory)")
    elif profile == "oob":
        cpus = requested if requested is not None else (host or {}).get("logical") or os.cpu_count()
    else:
        cpus = requested if requested is not None else spec.get("ray_cpus", policy["smoke_cpus"])
    if type(cpus) is not int or cpus < 1:
        raise ValueError("CPU budget must be positive")
    if spec.get("ray_cpus") and cpus != spec["ray_cpus"]:
        raise ValueError("CPU override conflicts with cross_arch typical configuration")
    controlled = rules["thread_policy"] == "controlled"
    thread_env = {}
    if controlled:
        thread_env = {key: str(policy["worker_library_threads_per_slot"]) for key in THREAD_ENV}
        thread_env.update({k: v for k, v in policy["controlled_thread_pools"].items() if not k.startswith("_")})
        if "LANCE_IO_THREADS" in thread_env and int(thread_env["LANCE_IO_THREADS"]) < 2:
            raise ValueError("LANCE_IO_THREADS below 2 hangs Lance writes (AD ingest); use >= 2 or leave it unset")
    return {"profile": profile, "launch_profile_version": policy["launch_profile_version"],
            "report_table": rules["report_table"], "thread_policy": rules["thread_policy"],
            "cpu_binding": rules["cpu_binding"], "ray_cpus": cpus, "partitions": cpus, "actor_pool_total": cpus,
            "worker_cpu_slots": policy["worker_cpu_slots"],
            "worker_library_threads": policy["worker_library_threads_per_slot"] if controlled else None,
            "thread_env": thread_env, "total_gb": total_gb, "object_store_gb": store_gb,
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
    if budget.get("thread_policy") == "library_default":
        for key in THREAD_ENV:          # out-of-box: every library keeps its own default
            env.pop(key, None)
    env.update(budget.get("thread_env") or {})
    env.update(budget.get("tuning_env") or {})      # validated --tuning knobs only (TUNABLE)
    env.update(json.loads((ROOT / "configs/ray_profile.json").read_text())["system_env"])
    env["VOLC_THREAD_POLICY"] = budget.get("thread_policy") or "controlled"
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
    mode = getattr(args, "operator_mode", None)
    if mode and kind not in {"text", "image"}:
        raise ValueError("--operator-mode applies to the generic text/image operator chain")
    if kind in {"text", "image"}:
        profile = {"use_ray": True, "ray_num_cpus": int(cpus), "materialize_policy": "end",
                   "timing_tier": "p0", "into_partitions": int(cpus)}
        if mode:
            profile["operator_mode"] = mode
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
        manifest = args.pdf_manifest or pdf_manifest_for(task)
        return prefix + [str(ROOT / row["entry"]), "--task", str(task), "--manifest", str(manifest), "--use-ray",
                         "--ray-num-cpus", cpus, "--object-partitions", cpus, "--udf-concurrency", cpus,
                         "--out-dir", str(out / "tables"), "--result-json", str(out / "result.json"),
                         "--metrics-json", str(out / "metrics.json")]
    if kind == "ads":
        video_profile = getattr(args, "video_profile", None) or "rgb24"
        if bool(args.media_python) != bool(args.media_fork_root):
            raise ValueError("provide both --media-python and --media-fork-root for the engine")
        needed = ("nusc_root",) + (("official",) if video_profile == "rgb24" or not args.media_python else ())
        missing = [key for key in needed if not getattr(args, key)]
        if missing:
            raise ValueError(f"AD requires {missing}")
        command = prefix + [str(ROOT / row["entry"]), "--task", str(task), "--nusc-root", str(args.nusc_root),
                            *(["--official", str(args.official)] if args.official else []),
                            *(["--video-profile", video_profile] if video_profile != "rgb24" else []),
                            "--out-dir", str(out / "ads"),
                            "--executor", "ray", "--ray-profile", budget["profile"], "--ray-num-cpus", cpus,
                            "--ingest-partitions", cpus, "--partitions", cpus, "--udf-concurrency", cpus,
                            "--build-workers", cpus]
        for key in ("media_python", "media_fork_root", "media_tools_dir", "tables_dir", "tier", "sample_count", "warmup", "media_engine_path", "media_importer", "fb_media_engine_path"):
            if getattr(args, key, None) is not None:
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


def verify_runtime_receipts(kind, directory, budget, *, ads_engine=True):
    expected = {"text": {"generic"}, "image": {"generic"}, "audio": {"audio"}, "video": {"video"},
                "pdf": {"pdf"}, "ads": {"ads_build", "ads_ingest", "ads_decode", "ads_b1"}, "vector": {"vector_job"}}[kind]
    if kind == "ads" and not ads_engine:
        expected = expected - {"ads_decode"}
    records = [json.loads(path.read_text()) for path in directory.glob("*.json")]
    observed = {record["stage"] for record in records}
    expected_env = budget.get("thread_env") or {}
    invalid = any(r["ray_cpus"] != budget["ray_cpus"]
                  or not set(r.get("cpu_affinity", [])) <= set(budget.get("cpu_affinity", []))
                  or any(r.get("thread_env", {}).get(key) != value for key, value in expected_env.items())
                  for r in records)
    if not expected <= observed or invalid:
        raise RuntimeError(f"runtime resource evidence missing or inconsistent: expected {expected}, observed {observed}")
    return {"ok": True, "expected_stages": sorted(expected), "thread_policy": budget.get("thread_policy"),
            "cpu_binding": budget.get("cpu_binding"), "observed": records}


OPERATOR_RECEIPTS = {"text": "generic", "image": "generic", "audio": "audio", "video": "video", "pdf": "pdf",
                     "ads": "ads", "vector": "vector"}


def verify_operator_receipts(kind, run_dir):
    """声明 = 执行：执行器写的算子执行记录（runner/op_ledger.py）必须存在且全部 consistent。"""
    files = sorted((run_dir / "operator_receipts").glob(f"{OPERATOR_RECEIPTS[kind]}-*.json"))
    reports = [json.loads(path.read_text()) for path in files]
    if not reports:
        raise RuntimeError("operator execution receipt missing: the runner did not record declared vs executed operators")
    bad = [{k: r.get(k) for k in ("runner", "unbound", "order_violations", "implicit")}
           for r in reports if r.get("consistent") is not True]
    if bad:
        raise RuntimeError(f"declared operators and executed implementations differ: {bad}")
    return {"ok": True, "receipts": reports}


def main(argv=None):
    rows = load_inventory()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", choices=[r["id"] for r in rows])
    parser.add_argument("--profile", choices=PROFILES, default="cross_arch",
                        help="cross_arch: equal-resource comparison (shared physical-core range, controlled threads); "
                             "machine_max: per-machine capacity (memory-derived cores, unpinned); "
                             "oob: out-of-box (unpinned, library defaults); smoke: development")
    parser.add_argument("--ray-num-cpus", type=int)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    for name in ("objects-lance", "pdf-manifest", "nusc-root", "tables-dir", "media-python", "media-fork-root",
                 "official", "media-tools-dir", "media-engine-path", "media-importer", "fb-media-engine-path", "work-dir", "opt-build",
                 "vector-task"):
        parser.add_argument("--" + name, type=Path, default=None)
    parser.add_argument("--video-profile", choices=("rgb24", "gray12le"),
                        help="AD video line: rgb24 (default, accepted baseline) or gray12le (test line, B1 optional)")
    parser.add_argument("--operator-mode", choices=("native", "udf"), help="Select implementations for supported text/image operators")
    parser.add_argument("--tier")
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--warmup", type=int, help="AD video: untimed video-processing rounds before the timed ones")
    parser.add_argument("--machine", choices=("kunpeng950", "epyc9654", "devbox"))
    parser.add_argument("--vector-python", action="append", metavar="LABEL=PATH")
    parser.add_argument("--tuning", type=Path, default=None,
                        help="JSON of scheduling knobs ({profile, env, args}); only the TUNABLE keys of this pipeline")
    args = parser.parse_args(argv)
    try:
        row = next(r for r in rows if r["id"] == args.pipeline)
        budget = execution_budget(args.profile, args.ray_num_cpus)
        if args.pipeline == "vector":
            budget["native_cpu_placement"] = "per_tier"
        command = command_for(row, args, budget)
        if args.tuning is not None:
            command = apply_tuning(command, args.pipeline, load_tuning(args.pipeline, args.tuning, budget), budget)
    except ValueError as exc:
        parser.error(str(exc))
    env = execution_env(budget)
    from runner.ray_profile import read_host
    host = read_host()
    disk = shutil.disk_usage(args.out_dir.parent if args.out_dir.parent.exists() else Path.cwd())
    plan = {"case_id": row["case_id"], "pipeline": row["id"], "task": row["task"], "resources": budget,
            "host_at_launch": {**{k: round(v, 1) if isinstance(v, float) else v for k, v in host.items()},
                               "output_disk_free_gb": round(disk.free / 1024 ** 3, 1),
                               "_note": "measured at this launch; budgets never reuse earlier machine records"},
            "command": command, "thread_policy": budget["thread_policy"], "cpu_binding": budget["cpu_binding"],
            "report_table": budget["report_table"], "thread_env": {k: env.get(k) for k in RECORDED_THREAD_ENV},
            "system_env": {k: env.get(k) for k in json.loads((ROOT / "configs/ray_profile.json").read_text())["system_env"]},
            "removed_environment_keys": sorted(set(os.environ) - set(env)),
            "mock_provenance": task_mock_provenance(row),
            "tuning": budget.get("tuning"),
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
    elif budget["cpu_binding"] == "none":
        cpus = sorted(os.sched_getaffinity(0))       # unpinned: keep the full range the launcher was given
    else:
        cpus = pinned_cpus(resolved) or sorted(os.sched_getaffinity(0))[:budget["ray_cpus"]]
    if budget["cpu_binding"] != "none" and len(cpus) < budget["ray_cpus"]:
        parser.error("not enough allowed CPUs for the selected budget")
    for tid in os.listdir("/proc/self/task"):
        os.sched_setaffinity(int(tid), cpus)
    plan["cpu_affinity"] = cpus
    if budget["cpu_binding"] != "none":
        from runner.ray_profile import l3_usage
        try:
            plan["cpu_l3_usage"] = l3_usage(cpus)      # 每个 L3 共享范围用到的核数
        except OSError:
            plan["cpu_l3_usage"] = None
    budget.update(cpu_affinity=cpus, receipt_dir=str(args.out_dir.resolve() / "runtime_receipts"))
    env = execution_env(budget)
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "launch.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    error = None
    from runner.process_threads import ProcessTreeSampler
    sampler = ProcessTreeSampler(os.getpid()).start()
    try:
        if args.pipeline == "vector":
            rc = run_vector_job(command, env, args.out_dir / "pipeline.log", budget["ray_cpus"])
        else:
            with (args.out_dir / "pipeline.log").open("w", encoding="utf-8") as log:
                rc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            audit = verify_runtime_receipts(args.pipeline, Path(budget["receipt_dir"]), budget, ads_engine=bool(args.media_python))
            (args.out_dir / "resource_audit.json").write_text(json.dumps(audit, indent=2))
            operators = verify_operator_receipts(args.pipeline, args.out_dir)
            (args.out_dir / "operator_audit.json").write_text(json.dumps(operators, ensure_ascii=False, indent=2))
    except Exception as exc:
        rc, error = 1, f"{type(exc).__name__}: {exc}"
    (args.out_dir / "process_threads.json").write_text(json.dumps(sampler.stop(), ensure_ascii=False, indent=2))
    (args.out_dir / "exit.json").write_text(json.dumps({"exit_code": rc, "case_id": row["case_id"], "error": error}))
    return rc
