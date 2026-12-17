"""Ray 启动层的统一配置，所有入口都经 ray_init_args 启动本地集群。

配置在 configs/ray_profile.json：system_env 对所有 pipeline 生效；资源档位由 VOLC_RAY_PROFILE 选择，默认 smoke。
smoke 档的分区数、UDF 并发、batch 大小由各 pipeline 自己决定；档位声明 parallelism 时统一取档位的值。

Ray 的 memory 不含 object store，所以 total_gb = memory_gb + object_store_gb。这些内存值只是 Ray 的预算；
Daft 0.7.2 的 daft.cls / daft.func 没有 memory_bytes 参数，单个 worker 的内存没有硬上限。
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

PROFILE_ENV = "VOLC_RAY_PROFILE"
PROFILE_FILE_ENV = "VOLC_RAY_PROFILE_FILE"
TEMP_DIR_ENV = "VOLC_RAY_TEMP_DIR"
DEFAULT_PROFILE = "smoke"
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ray_profile.json"
GIB = 1024 ** 3


def load_config() -> dict[str, Any]:
    with open(os.environ.get(PROFILE_FILE_ENV) or CONFIG, encoding="utf-8") as f:
        return json.load(f)


def read_host() -> dict[str, Any]:
    """读本机拓扑与可用内存。静态大页已被预留，普通进程用不到，从可用内存里扣掉。"""
    lscpu: dict[str, str] = {}
    for line in subprocess.run(["lscpu"], env={**os.environ, "LC_ALL": "C"}, capture_output=True, text=True,
                               check=True).stdout.splitlines():
        key, _, value = line.partition(":")
        lscpu[key.strip()] = value.strip()
    meminfo: dict[str, int] = {}
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            key, _, value = line.partition(":")
            meminfo[key] = int(value.split()[0])
    return {
        "logical": int(lscpu["CPU(s)"]),
        "physical": int(lscpu["Core(s) per socket"]) * int(lscpu["Socket(s)"]),
        "mem_gb": (meminfo["MemTotal"] - meminfo.get("Hugetlb", 0)) / 1024 ** 2,
        "shm_gb": shutil.disk_usage("/dev/shm").total / GIB,
    }


def resolve_profile(host: dict[str, Any], name: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """算出档位的实际资源。smoke 不限资源；机器满足不了固定档位时报错，不缩水。"""
    config = config or load_config()
    profiles = config["profiles"]
    if name not in profiles:
        raise ValueError(f"未知的 Ray 档位 {name!r}，可选：{sorted(profiles)}")
    spec = profiles[name]
    budget: dict[str, Any] = {"profile": name, "ray_cpus": None, "total_gb": None, "memory_gb": None,
                              "object_store_gb": None, "pin_physical_cores": bool(spec.get("pin_physical_cores")),
                              "load_target_pct": spec.get("load_target_pct")}
    shm_cap = host["shm_gb"] * config["object_store"]["shm_share"]
    if "ray_cpus" in spec:
        cpus, total, store = spec["ray_cpus"], spec["total_gb"], spec["object_store_gb"]
        problems = []
        if cpus > (host["physical"] if budget["pin_physical_cores"] else host["logical"]):
            problems.append(f"核数不足（需要 {cpus}）")
        if host["mem_gb"] - total < spec.get("min_reserved_gb", 0):
            problems.append(f"内存不足（需要 {total} GiB，另留 {spec.get('min_reserved_gb', 0)} GiB，本机 {host['mem_gb']:.0f} GiB）")
        if store > shm_cap:
            problems.append(f"/dev/shm 不足（object store {store} GiB，可用上限 {shm_cap:.0f} GiB）")
        if problems:
            raise ValueError(f"本机不满足 Ray 档位 {name}：" + "；".join(problems))
    elif "gb_per_core" in spec:
        usable = host["mem_gb"] * (1 - spec["reserve_share"])
        cpus = min(host["logical"], int(usable // spec["gb_per_core"]))
        if cpus < 1:
            raise ValueError(f"本机内存不足 1 个核的预算：{host}")
        total = cpus * spec["gb_per_core"]
        store = round(min(total * config["object_store"]["target_share"], shm_cap), 1)
    else:
        return budget
    budget.update(ray_cpus=cpus, total_gb=total, memory_gb=round(total - store, 1), object_store_gb=store)
    return budget


def load_status(budget: dict[str, Any], logical: int, cpu_mean_pct: float) -> str:
    """整机 CPU 考核结果。2026-11-19 起各档位整机 CPU 只报告、不作通过条件（load_target_pct 均为 null）；
    保留目标值分支只为读旧配置。分配的核全跑满也到不了目标时是不可达，不算未达标。"""
    target = budget["load_target_pct"]
    if target is None:
        return f"只报告：整机 CPU 均值 {cpu_mean_pct:.1f}%（不作通过条件）"
    if budget["ray_cpus"] / logical * 100 < target:
        return "不可达"
    return "达标" if cpu_mean_pct >= target else "未达标"


def _cpulist(text: str) -> list[int]:
    out: list[int] = []
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def _l3_group(path: str) -> int | None:
    """First CPU of the L3 (last-level) cache this logical CPU shares; None when sysfs does not expose it."""
    for index in sorted(glob.glob(f"{path}/cache/index[0-9]*")):
        try:
            with open(f"{index}/level", encoding="ascii") as f:
                if f.read().strip() != "3":
                    continue
            with open(f"{index}/shared_cpu_list", encoding="ascii") as f:
                return min(_cpulist(f.read()))
        except (OSError, ValueError):
            continue
    return None


def read_topology() -> list[dict[str, int]]:
    """每个逻辑核的路、物理核、NUMA 节点与所属 L3 共享范围（取该范围的第一个逻辑核编号）。"""
    out = []
    for path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*"):
        cpu = int(re.search(r"(\d+)$", path).group(1))
        with open(f"{path}/topology/physical_package_id", encoding="ascii") as f:
            package = int(f.read())
        with open(f"{path}/topology/core_id", encoding="ascii") as f:
            core = int(f.read())
        nodes = glob.glob(f"{path}/node[0-9]*")
        item = {"cpu": cpu, "package": package, "core": core,
                "node": int(re.search(r"(\d+)$", nodes[0]).group(1)) if nodes else 0}
        l3 = _l3_group(path)
        if l3 is not None:
            item["l3"] = l3
        out.append(item)
    return out


def _interleave_l3(cores: list[dict[str, int]]) -> list[int]:
    """One node's physical cores ordered so that consecutive picks rotate over its L3 domains (CCD / cluster)."""
    groups: dict[int, list[int]] = {}
    for item in cores:
        groups.setdefault(item.get("l3", -1), []).append(item["cpu"])
    queues = [sorted(g) for _, g in sorted(groups.items(), key=lambda kv: min(kv[1]))]
    order: list[int] = []
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.pop(0))
    return order


def select_physical_cores(count: int, topology: list[dict[str, int]]) -> list[int]:
    """每个物理核取一个逻辑核（编号最小的 SMT 兄弟），在 NUMA 节点间均匀分布，让内存也能分到各节点；
    节点内再在各 L3 共享范围（AMD 的 CCD、鲲鹏的 cluster 等，按 sysfs 实际缓存拓扑）间轮流选取，
    使每个 L3 用到的核数尽量相同。sysfs 不提供 L3 信息时按编号顺序选取。"""
    by_node: dict[int, dict[tuple[int, int], dict[str, int]]] = {}
    for item in sorted(topology, key=lambda x: x["cpu"]):
        by_node.setdefault(item["node"], {}).setdefault((item["package"], item["core"]), item)
    queues = [_interleave_l3(list(cores.values())) for _, cores in sorted(by_node.items())]
    picked: list[int] = []
    while len(picked) < count and any(queues):
        for queue in queues:
            if queue and len(picked) < count:
                picked.append(queue.pop(0))
    if len(picked) < count:
        raise ValueError(f"物理核不足：需要 {count}，本机 {len(picked)}")
    return sorted(picked)


def l3_usage(cpus: list[int], topology: list[dict[str, int]] | None = None) -> dict[str, int]:
    """How many selected CPUs fall into each L3 domain ("l3@<first cpu>"), for the launch record."""
    topology = read_topology() if topology is None else topology
    group = {t["cpu"]: t.get("l3") for t in topology}
    out: dict[str, int] = {}
    for cpu in cpus:
        key = f"l3@{group.get(cpu)}" if group.get(cpu) is not None else "l3@unknown"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0][3:]) if kv[0][3:].isdigit() else 1 << 30))


def pinned_cpus(budget: dict[str, Any], topology: list[dict[str, int]] | None = None) -> list[int] | None:
    if not budget["pin_physical_cores"]:
        return None
    return select_physical_cores(budget["ray_cpus"], read_topology() if topology is None else topology)


def _pin_current_process(cpus: list[int]) -> None:
    """绑定已有线程；之后启动的 raylet、worker 都继承这个范围。"""
    for tid in os.listdir("/proc/self/task"):
        os.sched_setaffinity(int(tid), cpus)


@lru_cache(maxsize=None)
def _active_budget(name: str, profile_file: str | None) -> dict[str, Any]:
    return resolve_profile(read_host(), name)


def active_budget() -> dict[str, Any]:
    return _active_budget(os.environ.get(PROFILE_ENV) or DEFAULT_PROFILE, os.environ.get(PROFILE_FILE_ENV))


def effective_ray_cpus(requested: int | str | None) -> int | None:
    """档位固定了核数就用档位的值，否则用入口声明的值。"""
    if os.environ.get("VOLC_PRIMARY_EXECUTION"):
        primary_cpus = int(json.loads(os.environ["VOLC_PRIMARY_EXECUTION"])["ray_cpus"])
        if requested is not None and int(requested) != primary_cpus:
            raise ValueError("entry CPU request conflicts with primary launch budget")
        return primary_cpus
    cpus = active_budget()["ray_cpus"]
    if cpus is not None:
        return cpus
    return int(requested) if requested else None


def profile_parallelism() -> dict[str, int]:
    """当前档位固定的并发：ad_partitions（AD 线分区数）与 udf_actors_total（UDF actor 总数）。未固定时为空。"""
    if os.environ.get("VOLC_PRIMARY_EXECUTION"):
        budget = json.loads(os.environ["VOLC_PRIMARY_EXECUTION"])
        cpus = int(budget["ray_cpus"])
        return {"ad_partitions": cpus, "udf_actors_total": cpus}
    name = os.environ.get(PROFILE_ENV) or DEFAULT_PROFILE
    return dict(load_config()["profiles"].get(name, {}).get("parallelism") or {})


def apply_profile_parallelism(cluster_profile: dict[str, Any] | None) -> dict[str, Any]:
    """档位固定核数时覆盖任务声明的核数，并去掉任务写死的分区数，交给 parallelism_policy 按负载形状决定。
    命令行参数由调用方继续优先。"""
    out = dict(cluster_profile or {})
    cpus = active_budget()["ray_cpus"]
    if cpus is not None:
        out.update(ray_num_cpus=cpus, dj_np=cpus)
        for key in ("into_partitions", "fanout_partitions", "frame_partitions"):
            out.pop(key, None)
    if os.environ.get("VOLC_PRIMARY_EXECUTION"):
        primary = json.loads(os.environ["VOLC_PRIMARY_EXECUTION"])
        cpus = int(primary["ray_cpus"])
        out.update(use_ray=True, ray_num_cpus=cpus, dj_np=cpus,
                   into_partitions=cpus, fanout_partitions=cpus, frame_partitions=cpus)
    return out


def profile_partitions(units: int) -> int | None:
    """沿用 AD 的分区规则：档位固定核数时分区数等于核数，但不超过任务单元数。其他档位返回 None。"""
    cpus = active_budget()["ray_cpus"]
    return max(1, min(units, cpus)) if cpus else None


def udf_concurrency_for(pools: int, rows: int | None = None) -> int | None:
    """每个 UDF 的实例数。actor 总数不超过 udf_actors_total，否则 actor 抢不到核会启动超时；也不超过输入行数。

    池数本身超过 actor 预算时，每个池至少 1 个 actor 都会超预算（实测 smoke 4 核 / 9 个 mapper 池
    会占满全部 CPU，Daft 数据任务无法调度而 actor 就绪超时）。此时关闭 actor 并发，退回无状态 UDF。
    """
    total = profile_parallelism().get("udf_actors_total")
    if not total or pools < 1:
        return None
    if pools > total:
        return None
    concurrency = max(1, total // pools)
    return min(concurrency, rows) if rows else concurrency


def ray_init_args(requested: int | str | None = None) -> dict[str, Any]:
    """ray.init 的资源参数，并设置全局 RAY_* 环境变量；raylet 启动时继承。"""
    for key, value in load_config()["system_env"].items():
        os.environ.setdefault(key, value)
    budget = active_budget()
    kwargs: dict[str, Any] = {"num_gpus": 0}    # GPU 环节均为占位；有 GPU 的机器也不能用，保证两机一致
    cpus = effective_ray_cpus(requested)
    if cpus is not None:
        kwargs["num_cpus"] = cpus
    if os.environ.get(TEMP_DIR_ENV):
        kwargs["_temp_dir"] = os.environ[TEMP_DIR_ENV]
    if budget["total_gb"] is not None:
        kwargs["_memory"] = int(budget["memory_gb"] * GIB)
        kwargs["object_store_memory"] = int(budget["object_store_gb"] * GIB)
    primary = json.loads(os.environ["VOLC_PRIMARY_EXECUTION"]) if os.environ.get("VOLC_PRIMARY_EXECUTION") else {}
    pinned = None if primary.get("native_cpu_placement") == "per_tier" else pinned_cpus(budget)
    if pinned:
        _pin_current_process(pinned)
    print(f"[ray-profile] {budget['profile']} cpus={cpus} total_gb={budget['total_gb']} "
          f"object_store_gb={budget['object_store_gb']} pinned={len(pinned) if pinned else 0}", flush=True)
    return kwargs


def record_primary_runtime(stage: str, *, require_daft: bool = True) -> dict[str, Any] | None:
    """Fail closed on active-run resource drift; legacy callers are unchanged."""
    raw = os.environ.get("VOLC_PRIMARY_EXECUTION")
    if not raw:
        return None
    primary = json.loads(raw)
    import ray
    if not ray.is_initialized():
        raise RuntimeError(f"{stage}: primary launch requires initialized Ray")
    actual = ray.cluster_resources().get("CPU")
    if actual != primary["ray_cpus"]:
        raise RuntimeError(f"{stage}: Ray CPU budget drift: expected {primary['ray_cpus']}, got {actual}")
    if require_daft:
        import daft
        if daft.get_or_create_runner().name != "ray":
            raise RuntimeError(f"{stage}: primary launch fell back to local execution")
    from runner.primary_launch import RECORDED_THREAD_ENV
    threads = {key: os.environ.get(key) for key in RECORDED_THREAD_ENV}
    expected = primary.get("thread_env") or {}
    if any(threads.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"{stage}: thread environment changed after launch: {threads}")
    actual_affinity = sorted(os.sched_getaffinity(0))
    if not set(actual_affinity) <= set(primary["cpu_affinity"]):
        raise RuntimeError(f"{stage}: CPU affinity widened outside the primary budget")
    record = {"stage": stage, "pid": os.getpid(), "ray_cpus": actual, "daft_ray": require_daft,
              "thread_policy": primary.get("thread_policy"), "cpu_binding": primary.get("cpu_binding"),
              "thread_env": threads, "cpu_affinity": actual_affinity,
              "process_threads": len(os.listdir("/proc/self/task"))}
    directory = Path(primary["receipt_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stage}-{os.getpid()}.json").write_text(json.dumps(record, indent=2))
    return record
