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
TASK_ID = "pipeline_ad_video@v2"
# 一个任务、一个开关：--video-profile 选视频处理线。rgb24 是已验收主线（默认，行为不变）；gray12le 是 AD
# hevc2raw 方法的测试线，用自己的 task_id / pipeline_id 记录结果，两线成绩不混比。每线的默认值见任务的 video_profiles。
VIDEO_PROFILES = {"rgb24": (TASK_ID, PIPELINE_ID),
                  "gray12le": ("pipeline_ad_video_gray12le@v1", "pipeline_ad_video_gray12le")}
PROFILE_OVERRIDABLE = ("tier", "sample_count", "sample_seed", "worker_tensor_size", "build_workers", "rounds", "warmup")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def non_negative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


VIDEO_EXEC_DEFAULTS = {"udf_batch_size": 64, "decode_threads": 1}
NOT_EXPOSED = {
    "resize_threads": "fixed at 1 in runner/ad_video_common.py (libswscale threads=1)",
    "b1_decode": "frozen colleague official.py; internal decode settings are not changed",
    "engine_gop_concurrency": "engine internal (checked version caps at 8); not configurable from this repo",
    "host_decode_concurrency": "Lance batch-read decode pools follow the launch thread policy (controlled LANCE_* or library default)",
    "results_return": "each query window is collected to the driver; no iter_partitions results buffer in this path"}


def resolve_launch(task, args):
    config = copy.deepcopy(task["active_launch"])
    if config.get("schema_version") != 1 or config.get("workflow") != "raw_nuscenes_rt10":
        raise ValueError("unsupported AD launch configuration")
    if config.get("task_id") != TASK_ID:
        raise ValueError("unexpected AD launch task_id")
    video_profile = getattr(args, "video_profile", None) or config.get("video_profile") or "rgb24"
    if video_profile not in VIDEO_PROFILES:
        raise ValueError(f"video_profile must be one of {sorted(VIDEO_PROFILES)}")
    line = (task.get("video_profiles") or {}).get(video_profile) or {}
    for key, value in (line.get("launch_defaults") or {}).items():
        if key not in PROFILE_OVERRIDABLE:
            raise ValueError(f"video_profiles.{video_profile}.launch_defaults cannot set {key}")
        config[key] = value
    config["video_profile"] = video_profile
    config["task_id"] = VIDEO_PROFILES[video_profile][0]
    for key in PROFILE_OVERRIDABLE:
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    resources = config["resources"]
    profile = args.ray_profile or resources["ray_profile"]
    profiles = json.loads((ROOT / "configs/ray_profile.json").read_text())["profiles"]
    if profile not in {"smoke", "cross_arch", "machine_max", "oob"}:
        raise ValueError("unified AD supports smoke, cross_arch, machine_max or oob Ray profiles")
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
    config.setdefault("warmup", 0)
    if type(config["warmup"]) is not int or config["warmup"] < 0:
        raise ValueError("invalid warmup")
    for key in ("ray_num_cpus", "ingest_partitions", "partitions", "udf_concurrency"):
        if type(resources[key]) is not int or not 1 <= resources[key] <= cpus:
            raise ValueError(f"invalid resource {key}")
    # Video execution knobs are explicit and recorded; values not exposed by this repo are recorded as such.
    video = config.setdefault("video_exec", {})
    for key, default in VIDEO_EXEC_DEFAULTS.items():
        value = getattr(args, key, None) or video.get(key, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"invalid video_exec {key}")
        video[key] = value
    video.setdefault("not_exposed", NOT_EXPOSED)
    if not config["tier"] or type(config["sample_seed"]) is not int or config["sample_seed"] < 0:
        raise ValueError("invalid tier or sample seed")
    size = config["worker_tensor_size"].split("x")
    if len(size) != 2 or not all(x.isdigit() and int(x) > 0 for x in size):
        raise ValueError("worker tensor size must be WIDTHxHEIGHT")
    return config


def workflow_command(config, args, tables, workflow_result):
    resources = config["resources"]
    argv = [sys.executable, str(ROOT / "scripts/pipelines/run_ad_video_sampling_candidate.py"),
            "--task", str(Path(args.task).resolve()), "--tier", config["tier"], "--build-nusc-root", str(Path(args.nusc_root).resolve()),
            "--tables-dir", str(tables), "--build-workers", str(config["build_workers"]),
            "--sample-count", str(config["sample_count"]), "--sample-seed", str(config["sample_seed"]),
            "--worker-tensor-size", config["worker_tensor_size"], "--rounds", str(config["rounds"]),
            "--warmup", str(config["warmup"]),
            "--ray-num-cpus", str(resources["ray_num_cpus"]),
            "--ingest-partitions", str(resources["ingest_partitions"]),
            "--partitions", str(resources["partitions"]), "--udf-concurrency", str(resources["udf_concurrency"]),
            "--udf-batch-size", str(config["video_exec"]["udf_batch_size"]),
            "--decode-threads", str(config["video_exec"]["decode_threads"]),
            "--out-dir", str(workflow_result.parent), "--result-json", str(workflow_result)]
    if args.official:
        argv += ["--official", str(Path(args.official).resolve())]
    if config["video_profile"] != "rgb24":
        argv += ["--video-profile", config["video_profile"]]
    if getattr(args, "fb_media_engine_path", None):
        argv += ["--fb-media-engine-path", str(Path(args.fb_media_engine_path).resolve())]
        if args.fb_media_build_stamp:
            argv += ["--fb-media-build-stamp", str(Path(args.fb_media_build_stamp).resolve())]
    if resources["executor"] == "ray":
        argv += ["--use-ray", "--ray-build"]
    for key in ("media_python", "media_fork_root", "media_engine_path", "media_importer", "media_tools_dir"):
        if getattr(args, key, None):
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
    parser.add_argument("--video-profile", choices=sorted(VIDEO_PROFILES),
                        help="video processing line: rgb24 (default, accepted baseline) or gray12le (AD hevc2raw test line)")
    parser.add_argument("--nusc-root", required=True)
    metadata = parser.add_mutually_exclusive_group()
    metadata.add_argument("--metadata-dir", help="raw metadata JSON directory; otherwise detect the unique nuScenes version")
    metadata.add_argument("--tables-dir", help="explicitly reuse preconverted Lance metadata (not rosbag or video output)")
    parser.add_argument("--media-python", help="Opt into the engine comparison together with --media-fork-root")
    parser.add_argument("--media-fork-root")
    parser.add_argument("--official", help="colleague B1 official.py; required for rgb24, optional until the gray B1 is registered")
    parser.add_argument("--fb-media-engine-path", help="FB engine .so (same fork commit and host, patched FFmpeg)")
    parser.add_argument("--fb-media-build-stamp", help="build stamp of the FB engine (default: next to the .so)")
    parser.add_argument("--media-engine-path")
    parser.add_argument("--media-importer")
    parser.add_argument("--media-tools-dir")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tier")
    parser.add_argument("--executor", choices=("ray", "local"))
    parser.add_argument("--ray-profile", choices=("smoke", "cross_arch", "machine_max", "oob"))
    for name in ("sample-count", "build-workers", "rounds", "ray-num-cpus", "ingest-partitions", "partitions", "udf-concurrency",
                 "udf-batch-size", "decode-threads"):
        parser.add_argument("--" + name, type=positive_int)
    parser.add_argument("--warmup", type=non_negative_int, help="untimed video-processing rounds before the timed ones")
    parser.add_argument("--sample-seed", type=int)
    parser.add_argument("--worker-tensor-size")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved launch without importing Ray or writing output")
    args = parser.parse_args(argv)
    try:
        task = json.loads(args.task.read_text(encoding="utf-8"))
        config = resolve_launch(task, args)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    pipeline_id = VIDEO_PROFILES[config["video_profile"]][1]
    if config["video_profile"] == "rgb24" and not args.official:
        parser.error("--official is required for the rgb24 line")
    if bool(args.media_python) != bool(args.media_fork_root):
        parser.error("--media-python and --media-fork-root must be supplied together")
    if not args.media_python and any((args.media_tools_dir, args.media_importer, args.media_engine_path, args.fb_media_engine_path)):
        parser.error("engine options require --media-python and --media-fork-root")
    if not args.media_python and not args.official:
        parser.error("standalone B1 requires --official")
    if args.fb_media_build_stamp and not args.fb_media_engine_path:
        parser.error("--fb-media-build-stamp needs --fb-media-engine-path")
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
        print(json.dumps({"pipeline_id": pipeline_id, "config": config, "metadata": str(tables),
                          "command": command, "dry_run": True}, ensure_ascii=False, indent=2))
        return 0
    for name in ("nusc_root", "media_fork_root", "tables_dir", "metadata_dir"):
        value = getattr(args, name)
        if value and not Path(value).is_dir():
            parser.error(f"{name} directory is missing: {value}")
    for name in ("media_python", "official", "media_engine_path", "media_importer", "fb_media_engine_path",
                 "fb_media_build_stamp"):
        value = getattr(args, name)
        if value and not Path(value).is_file():
            parser.error(f"{name} file is missing: {value}")
    if out.exists():
        parser.error("output directory already exists; use a new run directory")
    out.mkdir(parents=True)
    (out / "launch.json").write_text(json.dumps({"task_sha256": hashlib.sha256(args.task.read_bytes()).hexdigest(),
                                                "config": config, "command": command}, indent=2))
    started = time.perf_counter()
    result = {"pipeline_id": pipeline_id, "task_id": config["task_id"], "status": "failed", "formal": False,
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
        want_routes = {"b1c"} | ({"e"} if args.media_python else set()) | ({"e_fb"} if args.fb_media_engine_path else set())
        if set(workflow.get("main_routes", [])) != want_routes or not workflow.get("same_requests_all_routes"):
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
    result_path.write_text(json.dumps({pipeline_id: result}, ensure_ascii=False, indent=2))
    print(json.dumps({"status": result["status"], "formal": False, "result_json": str(result_path),
                      "failure_reasons": result["failure_reasons"]}, ensure_ascii=False))
    return 0 if result["status"] == "ok" else 1
