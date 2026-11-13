import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from runner import primary_launch as P


@pytest.mark.parametrize("kind", ["text", "image", "audio", "video", "pdf", "ads", "vector"])
def test_every_active_entry_has_explicit_shared_resources_and_dry_run_is_side_effect_free(kind, tmp_path, capsys):
    extra = []
    if kind == "ads":
        extra = ["--nusc-root", "raw", "--media-python", "env/bin/python", "--media-fork-root", "fork", "--official", "official.py"]
    if kind == "vector":
        extra = ["--work-dir", "prepared", "--machine", "kunpeng950"]
    out = tmp_path / kind
    assert P.main([kind, "--out-dir", str(out), "--dry-run", *extra]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["resources"]["ray_cpus"] == 80
    assert plan["resources"]["partitions"] == plan["resources"]["actor_pool_total"] == 80
    assert plan["resources"]["legacy_barrier_n1"] is False
    assert not out.exists()
    command = plan["command"]
    if kind in {"audio", "video", "pdf", "ads"}:
        assert command[command.index("--ray-num-cpus") + 1] == "80"
    if kind == "ads":
        assert command[command.index("--task") + 1].endswith("pipeline_ad_video.json")
        assert command[command.index("--ingest-partitions") + 1] == "80"
    if kind == "vector":
        assert "--baseline-only" in command
    assert all(value == "1" for value in plan["thread_env"].values())  # explicitly one slot per worker, not one worker per pipeline


def test_typical_budget_rejects_conflicts_and_native_vector_overallocation(tmp_path):
    with pytest.raises(ValueError, match="typical"):
        P.execution_budget("cross_arch", 1)
    with pytest.raises(SystemExit) as exc:
        P.main(["vector", "--profile", "smoke", "--ray-num-cpus", "4", "--work-dir", "w",
                "--machine", "kunpeng950", "--out-dir", str(tmp_path / "o"), "--dry-run"])
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


def test_ambient_concurrency_and_thread_settings_do_not_change_a_launch():
    env = P.execution_env(P.execution_budget("smoke", 4), {
        "VOLC_UDF_CONCURRENCY": "1", "VOLC_UDF_USE_PROCESS": "0", "OMP_NUM_THREADS": "99",
        "RAYON_NUM_THREADS": "256", "RAY_ADDRESS": "remote-host", "VOLC_RAY_PROFILE_FILE": "/tmp/other.json",
        "VOLC_INPUT_ROW_CAP": "1", "VOLC_DEDUP_NATIVE_PROPAGATION": "1", "VOLC_PROCESS_UDF_OPS": "all",
        "THREADS_PER_PROC": "64", "MODEL_CACHE": "keep-this"})
    assert env["MODEL_CACHE"] == "keep-this"
    assert all(env[key] == "1" for key in P.THREAD_ENV)
    assert not any(k in env for k in ("VOLC_UDF_CONCURRENCY", "RAY_ADDRESS", "THREADS_PER_PROC", "VOLC_INPUT_ROW_CAP",
                                     "VOLC_RAY_PROFILE_FILE", "VOLC_DEDUP_NATIVE_PROPAGATION", "VOLC_PROCESS_UDF_OPS"))
    assert json.loads(env["VOLC_PRIMARY_EXECUTION"])["ray_cpus"] == 4


def test_legacy_profile_unchanged_and_active_profile_cannot_fall_back_to_single_partition(monkeypatch):
    from runner import ray_profile as R
    monkeypatch.setattr(R, "active_budget", lambda: {"ray_cpus": None})
    monkeypatch.delenv("VOLC_PRIMARY_EXECUTION", raising=False)
    old = {"into_partitions": 1, "use_ray": False}
    assert R.apply_profile_parallelism(old) == old
    monkeypatch.setenv("VOLC_PRIMARY_EXECUTION", json.dumps(P.execution_budget("smoke", 4)))
    current = R.apply_profile_parallelism(old)
    assert current["into_partitions"] == current["fanout_partitions"] == current["frame_partitions"] == 4
    assert current["use_ray"] is True
    assert R.profile_parallelism() == {"ad_partitions": 4, "udf_actors_total": 4}
    assert R.udf_concurrency_for(2) == 2
    assert R.effective_ray_cpus(None) == 4
    with pytest.raises(ValueError, match="conflicts"):
        R.effective_ray_cpus(1)


def test_native_vector_baseline_and_opt_identity_do_not_reenable_old_variants(tmp_path, monkeypatch):
    from scripts.pipelines import run_lance_vector_bench as V
    seen = []
    monkeypatch.setattr(V, "cmd_run", lambda args, config, task: seen.append((config, task)) or 0)
    args = ["run", "--task", str(P.ROOT / "tasks/pipeline_lance_vector_search_smoke.json"),
            "--work-dir", str(tmp_path), "--machine", "kunpeng950", "--python", "V0=/env/python", "--out", str(tmp_path)]
    assert V.main([*args, "--baseline-only"]) == 0
    config, task = seen.pop()
    assert set(config["builds"]) == {"V0"}
    assert all(machine["builds"] == ["V0"] for machine in config["machines"].values())
    assert all(labels == ["V0"] for labels in task["machine_builds"].values())
    with pytest.raises(SystemExit) as exc:
        V.main([*args, "--baseline-only", "--opt-build", "not-read.json"])
    assert exc.value.code == 2 and seen == []
    assert V.main(args) == 0
    assert set(seen[0][0]["builds"]) == {"V0", "V1", "V2"}  # historical invocation stays compatible


def test_native_steps_cannot_widen_the_cpu_affinity_beyond_the_ray_job(monkeypatch):
    from runner import vector_bench_resources as V
    cores = [V.PhysicalCore(i, (i,), 0) for i in range(8)]
    monkeypatch.setenv("VOLC_PRIMARY_EXECUTION", json.dumps(P.execution_budget("smoke", 2)))
    monkeypatch.setattr(V.os, "sched_getaffinity", lambda pid: {3, 5})
    assert V.pick_cpus(2, "single", cores)[0] == [3, 5]
    with pytest.raises(RuntimeError):
        V.pick_cpus(3, "single", cores)


def test_runtime_gate_rejects_actual_ray_local_thread_and_affinity_drift(tmp_path, monkeypatch):
    from runner import ray_profile as R
    budget = {**P.execution_budget("smoke", 4), "cpu_affinity": [0, 1, 2, 3], "receipt_dir": str(tmp_path)}
    for key, value in P.execution_env(budget).items():
        if key in P.THREAD_ENV or key == "VOLC_PRIMARY_EXECUTION":
            monkeypatch.setenv(key, value)
    state = {"cpu": 4, "runner": "ray", "affinity": {0, 1, 2, 3}}
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(is_initialized=lambda: True,
                                                           cluster_resources=lambda: {"CPU": state["cpu"]}))
    monkeypatch.setitem(sys.modules, "daft", SimpleNamespace(get_or_create_runner=lambda: SimpleNamespace(name=state["runner"])))
    monkeypatch.setattr(R.os, "sched_getaffinity", lambda pid: state["affinity"])
    assert R.record_primary_runtime("audio")["ray_cpus"] == 4
    assert P.verify_runtime_receipts("audio", tmp_path, budget)["ok"]
    state["cpu"] = 1
    with pytest.raises(RuntimeError, match="drift"):
        R.record_primary_runtime("audio")
    state.update(cpu=4, runner="native")
    with pytest.raises(RuntimeError, match="local"):
        R.record_primary_runtime("audio")
    state.update(runner="ray", affinity={0, 9})
    with pytest.raises(RuntimeError, match="affinity"):
        R.record_primary_runtime("audio")
    state["affinity"] = {0, 1}
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    with pytest.raises(RuntimeError, match="thread"):
        R.record_primary_runtime("audio")
    with pytest.raises(RuntimeError, match="missing"):
        P.verify_runtime_receipts("ads", tmp_path, budget)


def test_metadata_path_resolution_does_not_require_ray_before_construction(tmp_path, monkeypatch):
    from scripts.pipelines.run_ad_video_ingest import _resolve_tables_dir
    monkeypatch.setenv("VOLC_PRIMARY_EXECUTION", json.dumps(P.execution_budget("smoke", 4)))
    assert _resolve_tables_dir(str(tmp_path)) == tmp_path


def test_success_exit_without_runtime_evidence_is_rejected_and_written_to_exit_file(tmp_path, monkeypatch):
    from runner import ray_profile as R
    import subprocess
    monkeypatch.setattr(R, "read_host", lambda: {"shm_gb": 1})
    monkeypatch.setattr(R, "pinned_cpus", lambda resolved: None)
    monkeypatch.setattr(P.os, "sched_getaffinity", lambda pid: {0, 1})
    monkeypatch.setattr(P.os, "sched_setaffinity", lambda *args: None)
    monkeypatch.setattr(P.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0))
    out = tmp_path / "run"
    assert P.main(["text", "--profile", "smoke", "--ray-num-cpus", "2", "--out-dir", str(out)]) == 1
    result = json.loads((out / "exit.json").read_text())
    assert result["exit_code"] == 1 and "evidence missing" in result["error"]
    assert not (out / "resource_audit.json").exists()


def test_native_ray_job_does_not_pin_to_r2_mask_before_r1_single_numa_step(monkeypatch):
    from runner import ray_profile as R
    budget = {**P.execution_budget("smoke", 4), "native_cpu_placement": "per_tier"}
    monkeypatch.setenv("VOLC_PRIMARY_EXECUTION", json.dumps(budget))
    monkeypatch.setattr(R, "active_budget", lambda: {"profile": "smoke", "ray_cpus": None, "total_gb": None, "object_store_gb": None})
    monkeypatch.setattr(R, "pinned_cpus", lambda *a: pytest.fail("native tier selection must not be narrowed to the R2 mask"))
    assert R.ray_init_args(4)["num_cpus"] == 4
