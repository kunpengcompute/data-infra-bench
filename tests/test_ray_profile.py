import json
import os
import re
from pathlib import Path

import pytest

from runner import ray_profile as rp

HOST_950 = {"logical": 384, "physical": 192, "mem_gb": 2167.0, "shm_gb": 1083.5}
HOST_9654 = {"logical": 384, "physical": 192, "mem_gb": 723.0, "shm_gb": 361.7}
REPO = Path(__file__).resolve().parents[1]


def _topology(nodes, cores_per_node, threads=2):
    out = []
    for node in range(nodes):
        for core in range(cores_per_node):
            for thread in range(threads):
                out.append({"cpu": (node * cores_per_node + core) + thread * nodes * cores_per_node,
                            "package": node // (nodes // 2), "core": core, "node": node})
    return out


def test_cross_arch_is_identical_on_both_machines_and_keeps_ratio():
    a, b = rp.resolve_profile(HOST_950, "cross_arch"), rp.resolve_profile(HOST_9654, "cross_arch")
    assert a == b
    assert (a["ray_cpus"], a["total_gb"], a["memory_gb"], a["object_store_gb"]) == (80, 640, 351, 289)
    assert a["total_gb"] / a["ray_cpus"] == 8
    assert a["pin_physical_cores"]
    assert HOST_9654["mem_gb"] - a["total_gb"] == 83


@pytest.mark.parametrize("host, message", [
    ({**HOST_9654, "mem_gb": 680.0}, "内存不足"),
    ({**HOST_9654, "shm_gb": 300.0}, "/dev/shm 不足"),
    ({**HOST_9654, "physical": 48}, "核数不足"),
])
def test_cross_arch_refuses_instead_of_shrinking(host, message):
    with pytest.raises(ValueError, match=message):
        rp.resolve_profile(host, "cross_arch")


def test_machine_max_keeps_system_reserve():
    a = rp.resolve_profile(HOST_950, "machine_max")
    assert (a["ray_cpus"], a["total_gb"], a["object_store_gb"], a["memory_gb"]) == (243, 1944, 866.8, 1077.2)
    b = rp.resolve_profile(HOST_9654, "machine_max")
    assert (b["ray_cpus"], b["total_gb"], b["object_store_gb"], b["memory_gb"]) == (81, 648, 289.4, 358.6)
    assert not a["pin_physical_cores"]


def test_load_status_separates_exempt_unreachable_and_real_misses():
    cross = rp.resolve_profile(HOST_950, "cross_arch")
    assert rp.load_status(cross, 384, 21.0) == "不考核"
    assert rp.load_status(rp.resolve_profile(HOST_9654, "machine_max"), 384, 21.0) == "不可达"
    big = rp.resolve_profile(HOST_950, "machine_max")
    assert rp.load_status(big, 384, 49.9) == "未达标"
    assert rp.load_status(big, 384, 50.0) == "达标"


def test_smoke_does_not_fix_resources_and_unknown_profile_fails():
    assert rp.resolve_profile(HOST_950, "smoke")["ray_cpus"] is None
    with pytest.raises(ValueError, match="未知的 Ray 档位"):
        rp.resolve_profile(HOST_950, "nope")


@pytest.mark.parametrize("nodes, cores_per_node, per_node", [(4, 48, 20), (8, 24, 10)])
def test_select_physical_cores_balances_nodes_without_siblings(nodes, cores_per_node, per_node):
    topo = _topology(nodes, cores_per_node)
    picked = rp.select_physical_cores(80, topo)
    assert len(picked) == len(set(picked)) == 80
    info = {t["cpu"]: t for t in topo}
    assert len({(info[c]["package"], info[c]["node"], info[c]["core"]) for c in picked}) == 80
    for node in range(nodes):
        assert sum(info[c]["node"] == node for c in picked) == per_node


def test_select_physical_cores_rejects_too_many():
    with pytest.raises(ValueError, match="物理核不足"):
        rp.select_physical_cores(100, _topology(2, 40))


def _clean(monkeypatch):
    for key in (rp.PROFILE_ENV, rp.PROFILE_FILE_ENV, rp.TEMP_DIR_ENV):
        monkeypatch.delenv(key, raising=False)
    for key in rp.load_config()["system_env"]:
        monkeypatch.delenv(key, raising=False)
    rp._active_budget.cache_clear()


def test_default_keeps_requested_cpus_and_sets_global_env(monkeypatch):
    _clean(monkeypatch)
    assert rp.ray_init_args(16) == {"num_gpus": 0, "num_cpus": 16}
    assert os.environ["RAY_worker_register_timeout_seconds"] == "600"
    assert os.environ["RAY_max_grpc_message_size"] == "1073741824"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert rp.ray_init_args(None) == {"num_gpus": 0}


def test_profile_overrides_requested_and_external_env_wins(monkeypatch):
    _clean(monkeypatch)
    monkeypatch.setenv(rp.PROFILE_ENV, "machine_max")
    monkeypatch.setenv(rp.TEMP_DIR_ENV, "/data/t")
    monkeypatch.setenv("RAY_worker_register_timeout_seconds", "900")
    monkeypatch.setattr(rp, "read_host", lambda: HOST_9654)
    kwargs = rp.ray_init_args(16)
    assert kwargs["num_cpus"] == rp.effective_ray_cpus(16) == 81
    assert kwargs["_temp_dir"] == "/data/t"
    assert kwargs["_memory"] == int(358.6 * 1024 ** 3)
    assert kwargs["object_store_memory"] == int(289.4 * 1024 ** 3)
    assert os.environ["RAY_worker_register_timeout_seconds"] == "900"
    rp._active_budget.cache_clear()


def test_every_ray_init_goes_through_shared_args():
    """新增入口绕开统一配置时报错。"""
    paths = list((REPO / "scripts").rglob("*.py")) + list((REPO / "runner").rglob("*.py"))
    # smoke_env 只验证环境本身，用自己的小集群
    paths = [p for p in paths if p.name != "smoke_env.py"]
    missing = [str(p.relative_to(REPO)) for p in paths
               if re.search(r"^\s*ray\.init\(", (text := p.read_text(encoding="utf-8")), re.M) and "ray_init_args" not in text]
    assert not missing


def _cross_arch(monkeypatch):
    _clean(monkeypatch)
    monkeypatch.setenv(rp.PROFILE_ENV, "cross_arch")
    monkeypatch.setattr(rp, "read_host", lambda: HOST_9654)
    rp._active_budget.cache_clear()


def test_cross_arch_removes_task_partitions_so_policy_decides(monkeypatch):
    _cross_arch(monkeypatch)
    out = rp.apply_profile_parallelism({"ray_num_cpus": 16, "dj_np": 16, "into_partitions": 16, "fanout_partitions": 16,
                                        "use_ray": True})
    assert out == {"ray_num_cpus": 80, "dj_np": 80, "use_ray": True}
    rp._active_budget.cache_clear()


def test_smoke_keeps_task_parallelism(monkeypatch):
    _clean(monkeypatch)
    declared = {"ray_num_cpus": 16, "into_partitions": 16}
    assert rp.apply_profile_parallelism(declared) == declared
    assert rp.udf_concurrency_for(8) is None


def test_udf_actor_total_never_exceeds_profile(monkeypatch):
    _cross_arch(monkeypatch)
    assert rp.udf_concurrency_for(0) is None
    assert {pools: rp.udf_concurrency_for(pools) for pools in (1, 2, 8)} == {1: 80, 2: 40, 8: 10}
    assert rp.udf_concurrency_for(3, 3) == 3
    assert all(pools * rp.udf_concurrency_for(pools) <= 80 for pools in range(1, 81))
    rp._active_budget.cache_clear()


def test_perf_suite_applies_cross_arch_and_cli_still_wins(monkeypatch):
    from runner import run_perf_suite as suite

    _cross_arch(monkeypatch)
    monkeypatch.delenv("VOLC_UDF_CONCURRENCY", raising=False)
    monkeypatch.delenv("VOLC_UDF_USE_PROCESS", raising=False)
    task = json.loads((REPO / "tasks" / "pipeline_text_fineweb_full_min.json").read_text(encoding="utf-8"))
    profile = suite._cluster_profile(task, None)
    assert profile["ray_num_cpus"] == 80 and "into_partitions" not in profile
    assert suite._cluster_profile(task, {"into_partitions": 7})["into_partitions"] == 7
    assert suite._apply_profile_udf_concurrency(task) == {"mapper_pools": 9, "concurrency": 8, "use_process": True}
    assert os.environ["VOLC_UDF_CONCURRENCY"] == "8"
    os.environ.pop("VOLC_UDF_CONCURRENCY"); os.environ.pop("VOLC_UDF_USE_PROCESS")
    # 图像的去重 key 也开 actor 池：只数 mapper 会算成 2 个池，actor 总数超预算后启动超时
    image = json.loads((REPO / "tasks" / "pipeline_image_full_min.json").read_text(encoding="utf-8"))
    assert suite._apply_profile_udf_concurrency(image) == {"mapper_pools": 3, "concurrency": 3, "use_process": True}
    os.environ.pop("VOLC_UDF_CONCURRENCY"); os.environ.pop("VOLC_UDF_USE_PROCESS")
    rp._active_budget.cache_clear()


def test_profile_partitions_follow_cores_and_never_exceed_units(monkeypatch):
    _cross_arch(monkeypatch)
    assert [rp.profile_partitions(n) for n in (1, 3, 80, 6412)] == [1, 3, 80, 80]
    rp._active_budget.cache_clear()
    _clean(monkeypatch)
    assert rp.profile_partitions(6412) is None
