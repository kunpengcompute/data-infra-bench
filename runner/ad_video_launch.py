"""Task-configured AD entry: construction, ingestion and video processing are one run."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_ID = "pipeline_ad_video"
WORKFLOW_ID = "pipeline_ad_video_sampling_candidate"


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def resolve_launch(task, args):
    config = copy.deepcopy(task["active_launch"])
    if config.get("schema_version") != 1 or config.get("workflow") != "raw_nuscenes_rt10":
        raise ValueError("unsupported AD launch configuration")
    if config.get("task_id") != "pipeline_ad_video@v2":
        raise ValueError("unexpected AD launch task_id")
    for key in ("tier", "sample_count", "sample_seed", "worker_tensor_size", "build_workers", "rounds"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    resources = config["resources"]
    profile = args.ray_profile or resources["ray_profile"]
    profiles = json.loads((ROOT / "configs/ray_profile.json").read_text())["profiles"]
    if profile not in {"smoke", "cross_arch"}:
        raise ValueError("unified AD supports smoke or cross_arch Ray profiles")
    preset = profiles[profile]
    cpus = args.ray_num_cpus or preset.get("ray_cpus", resources["ray_num_cpus"])
    if preset.get("ray_cpus") and cpus != preset["ray_cpus"]:
        raise ValueError("cross_arch CPU count must match the frozen Ray profile")
    resources.update(executor=args.executor or resources["executor"], ray_profile=profile, ray_num_cpus=cpus)
    parallelism = preset.get("parallelism", {})
    if args.build_workers is None:
        config["build_workers"] = min(parallelism.get("ad_partitions", config["build_workers"]), cpus)
    elif config["build_workers"] > cpus:
        raise ValueError("build workers exceed the shared CPU budget")
    for key in ("ingest_partitions", "partitions", "udf_concurrency"):
        profile_key = "udf_actors_total" if key == "udf_concurrency" else "ad_partitions"
        resources[key] = getattr(args, key) or min(parallelism.get(profile_key, resources[key]), cpus)
    if resources["executor"] not in {"ray", "local"}:
        raise ValueError("executor must be ray or local")
    for key in ("sample_count", "build_workers", "rounds"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"invalid {key}")
    for key in ("ray_num_cpus", "ingest_partitions", "partitions", "udf_concurrency"):
        if type(resources[key]) is not int or not 1 <= resources[key] <= cpus:
            raise ValueError(f"invalid resource {key}")
    if not config["tier"] or type(config["sample_seed"]) is not int or config["sample_seed"] < 0:
        raise ValueError("invalid tier or sample seed")
    size = config["worker_tensor_size"].split("x")
    if len(size) != 2 or not all(x.isdigit() and int(x) > 0 for x in size):
        raise ValueError("worker tensor size must be WIDTHxHEIGHT")
    return config


def workflow_command(config, args, tables, workflow_result):
    resources = config["resources"]
    argv = [sys.executable, str(ROOT / "scripts/pipelines/run_ad_video_sampling_candidate.py"),
            "--tier", config["tier"], "--build-nusc-root", str(Path(args.nusc_root).resolve()),
            "--tables-dir", str(tables), "--build-workers", str(config["build_workers"]),
            "--sample-count", str(config["sample_count"]), "--sample-seed", str(config["sample_seed"]),
            "--worker-tensor-size", config["worker_tensor_size"], "--rounds", str(config["rounds"]),
            "--media-python", str(Path(args.media_python).resolve()),
            "--media-fork-root", str(Path(args.media_fork_root).resolve()),
            "--official", str(Path(args.official).resolve()),
            "--ray-num-cpus", str(resources["ray_num_cpus"]),
            "--ingest-partitions", str(resources["ingest_partitions"]),
            "--partitions", str(resources["partitions"]), "--udf-concurrency", str(resources["udf_concurrency"]),
            "--out-dir", str(workflow_result.parent), "--result-json", str(workflow_result)]
    if resources["executor"] == "ray":
        argv += ["--use-ray", "--ray-build"]
    for key in ("media_engine_path", "media_importer"):
        if getattr(args, key):
            argv += ["--" + key.replace("_", "-"), str(Path(getattr(args, key)).resolve())]
    return argv


def prepare_metadata(args, tables):
    from scripts.data.build_nusc_tables_lance import build_tables, find_meta_dir

    meta = Path(args.metadata_dir).resolve() if args.metadata_dir else find_meta_dir(args.nusc_root)
    # The video chain does not consume hardcase map-intersection extensions.
    tables.parent.mkdir(parents=True, exist_ok=True)
    return build_tables(meta, tables, map_dir=None)


def main(argv=None):
    parser = argparse.ArgumentParser(description="AD single pipeline: raw nuScenes -> rosbag -> Lance -> B1/engine -> Ray tensors")
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--nusc-root", required=True)
    metadata = parser.add_mutually_exclusive_group()
    metadata.add_argument("--metadata-dir", help="raw metadata JSON directory; otherwise detect the unique nuScenes version")
    metadata.add_argument("--tables-dir", help="explicitly reuse preconverted Lance metadata (not rosbag or video output)")
    parser.add_argument("--media-python", required=True)
    parser.add_argument("--media-fork-root", required=True)
    parser.add_argument("--official", required=True)
    parser.add_argument("--media-engine-path")
    parser.add_argument("--media-importer")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tier")
    parser.add_argument("--executor", choices=("ray", "local"))
    parser.add_argument("--ray-profile", choices=("smoke", "cross_arch"))
    for name in ("sample-count", "build-workers", "rounds", "ray-num-cpus", "ingest-partitions", "partitions", "udf-concurrency"):
        parser.add_argument("--" + name, type=positive_int)
    parser.add_argument("--sample-seed", type=int)
    parser.add_argument("--worker-tensor-size")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved launch without importing Ray or writing output")
    args = parser.parse_args(argv)
    try:
        task = json.loads(args.task.read_text(encoding="utf-8"))
        config = resolve_launch(task, args)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    out = args.out_dir.resolve()
    if args.tables_dir:
        tables = Path(args.tables_dir).resolve()
    else:
        try:
            if args.metadata_dir:
                meta = Path(args.metadata_dir).resolve()
            elif args.dry_run and not Path(args.nusc_root).is_dir():
                meta = Path("<detected-nuScenes-version>")
            else:
                from scripts.data.build_nusc_tables_lance import find_meta_dir
                meta = find_meta_dir(args.nusc_root)
            args.metadata_dir = str(meta)
            tables = out / "metadata" / meta.name
        except (OSError, RuntimeError) as exc:
            parser.error(str(exc))
    workflow_result = out / "workflow" / "result.json"
    command = workflow_command(config, args, tables, workflow_result)
    if args.dry_run:
        print(json.dumps({"pipeline_id": PIPELINE_ID, "config": config, "metadata": str(tables),
                          "command": command, "dry_run": True}, ensure_ascii=False, indent=2))
        return 0
    for name in ("nusc_root", "media_fork_root", "tables_dir", "metadata_dir"):
        value = getattr(args, name)
        if value and not Path(value).is_dir():
            parser.error(f"{name} directory is missing: {value}")
    for name in ("media_python", "official", "media_engine_path", "media_importer"):
        value = getattr(args, name)
        if value and not Path(value).is_file():
            parser.error(f"{name} file is missing: {value}")
    if out.exists():
        parser.error("output directory already exists; use a new run directory")
    out.mkdir(parents=True)
    (out / "launch.json").write_text(json.dumps({"task_sha256": hashlib.sha256(args.task.read_bytes()).hexdigest(),
                                                "config": config, "command": command}, indent=2))
    started = time.perf_counter()
    result = {"pipeline_id": PIPELINE_ID, "task_id": config["task_id"], "status": "failed", "formal": False,
              "launch": config, "failure_reasons": [], "steps": [], "formal_blockers": []}
    try:
        t0 = time.perf_counter()
        if not args.tables_dir:
            manifest = prepare_metadata(args, tables)
            result["metadata_fingerprint"] = manifest["fingerprint"]
        else:
            result["metadata_fingerprint"] = json.loads((tables / "_manifest.json").read_text())["fingerprint"]
        result["steps"].append({"stage": "metadata", "status": "ok", "reused": bool(args.tables_dir),
                                 "wall_s": time.perf_counter() - t0})
        env = dict(os.environ)
        env["VOLC_RAY_PROFILE"] = config["resources"]["ray_profile"]
        with (out / "pipeline.log").open("w", encoding="utf-8") as log:
            rc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        result["steps"].append({"stage": "construction_ingestion_video", "status": "ok" if rc == 0 else "failed",
                                 "exit_code": rc, "result_json": str(workflow_result)})
        if not workflow_result.is_file():
            raise ValueError("workflow did not write its result; inspect pipeline.log")
        workflow = json.loads(workflow_result.read_text())[WORKFLOW_ID]
        result["workflow"] = workflow
        result["formal_blockers"] = workflow.get("formal_blockers") or ["new_parent_contract_pending"]
        if config["resources"]["executor"] != "ray":
            result["formal_blockers"].append("local_debug_only")
        if rc != 0 or workflow.get("status") != "ok":
            raise ValueError(f"workflow failed: {workflow.get('failure_reasons')}")
        if set(workflow.get("main_routes", [])) != {"e", "b1c"} or not workflow.get("same_requests_all_routes"):
            raise ValueError("B1/engine routes or shared frozen request evidence missing")
        result["status"] = "ok"
    except Exception as exc:
        result["failure_reasons"].append(f"{type(exc).__name__}: {exc}")
    # 整次运行墙钟包含元数据、构建、入湖与视频处理，不是任何一段的耗时；各段耗时见 timing
    result["run_wall_s"] = time.perf_counter() - started
    workflow_timing = (result.get("workflow") or {}).get("timing") or {}
    result["timing"] = {"analysis_scope": "video_processing",
                        "video_processing": workflow_timing.get("video_processing"),
                        "other_stages": {**(workflow_timing.get("other_stages") or {}),
                                                    "metadata_s": next((s["wall_s"] for s in result["steps"]
                                                                        if s.get("stage") == "metadata"), None)}}
    result_path = out / "result.json"
    result_path.write_text(json.dumps({PIPELINE_ID: result}, ensure_ascii=False, indent=2))
    print(json.dumps({"status": result["status"], "formal": False, "result_json": str(result_path),
                      "failure_reasons": result["failure_reasons"]}, ensure_ascii=False))
    return 0 if result["status"] == "ok" else 1
