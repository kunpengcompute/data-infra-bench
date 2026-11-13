#!/usr/bin/env python3
"""打印本机实际生效的 Daft、Ray、Lance 配置，用于两机核对；只读，Lance 探测写在临时目录。

用法：python scripts/ops/show_bench_config.py [--profile cross_arch|machine_max|smoke] [--json-out 文件]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runner.ray_profile import DEFAULT_PROFILE, PROFILE_ENV, active_budget, pinned_cpus, ray_init_args, read_host  # noqa: E402

PACKAGES = ("daft", "ray", "pylance", "lance-namespace", "pyarrow", "numpy", "av", "rosbags", "torch", "transformers",
            "sentence-transformers", "opencv-python", "py-data-juicer")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS", "TOKENIZERS_PARALLELISM")


SECRET_NAME = re.compile(r"KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL", re.I)


def _attrs(obj, skip=()) -> dict:
    out = {}
    for name in dir(obj):
        if name.startswith("_") or name in skip:
            continue
        try:
            value = getattr(obj, name)
        except Exception as e:
            value = f"<读取失败 {type(e).__name__}>"
        if not callable(value):
            out[name] = value if isinstance(value, (int, float, str, bool, type(None))) else repr(value)
    return out


def _env(*prefixes: str) -> dict:
    return {k: ("<已隐藏>" if SECRET_NAME.search(k) else v)
            for k, v in sorted(os.environ.items()) if k.startswith(prefixes)}


def _daft() -> dict:
    import daft
    ctx = daft.context.get_context()
    return {"version": daft.__version__, "execution_config": _attrs(ctx.daft_execution_config),
            # default_io_config 可能带存储密钥，不输出
            "planning_config": _attrs(ctx.daft_planning_config, skip=("default_io_config",)), "env": _env("DAFT_")}


def _ray(budget: dict) -> dict:
    import ray
    from ray._raylet import Config
    with tempfile.TemporaryDirectory(prefix="r", dir="/tmp") as tmp:
        kwargs = ray_init_args(budget["ray_cpus"])
        ray.init(address="local", include_dashboard=False, ignore_reinit_error=True, log_to_driver=False,
                 **{**kwargs, "_temp_dir": tmp})
        try:
            res = ray.cluster_resources()
            gb = 1024 ** 3
            return {"version": ray.__version__, "address": "local", "CPU": res.get("CPU"), "GPU": res.get("GPU", 0),
                    "memory_gb": round(res.get("memory", 0) / gb, 1), "object_store_gb": round(res.get("object_store_memory", 0) / gb, 1),
                    "worker_register_timeout_seconds": Config.worker_register_timeout_seconds(),
                    "max_grpc_message_size": Config.max_grpc_message_size(),
                    "temp_dir": os.environ.get("VOLC_RAY_TEMP_DIR"), "env": _env("RAY_"), "init_kwargs": kwargs,
                    "cpu_affinity_count": len(os.sched_getaffinity(0)), "pinned_cpus": pinned_cpus(budget)}
        finally:
            ray.shutdown()


def _lance() -> dict:
    import lance
    import pyarrow as pa
    with tempfile.TemporaryDirectory(prefix="lance_cfg") as tmp:
        ds = lance.write_dataset(pa.table({"x": [1, 2, 3]}), f"{tmp}/t.lance")
        default_version = ds.data_storage_version
    return {"version": lance.__version__, "default_data_storage_version": default_version, "env": _env("LANCE_"),
            "ad_video_data_storage_version": "2.2", "write_mode": "write_lance(mode=create)，Ray 下写后 compact_files"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default=os.environ.get(PROFILE_ENV) or DEFAULT_PROFILE)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    host = read_host()
    os.environ[PROFILE_ENV] = args.profile
    budget = active_budget()
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    git = subprocess.run(["git", "log", "-1", "--format=%h %s"], cwd=Path(__file__).resolve().parents[2],
                         capture_output=True, text=True).stdout.strip()
    report = {"python": sys.version.split()[0], "code": git, "host": host, "budget": budget, "packages": versions,
              "thread_env": {k: os.environ.get(k) for k in THREAD_ENV}, "volc_env": _env("VOLC_"),
              "daft": _daft(), "ray": _ray(budget), "lance": _lance()}
    text = json.dumps(report, ensure_ascii=False, indent=1, sort_keys=False)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
