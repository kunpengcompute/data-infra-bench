import argparse
import json
import os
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
    assert plan["resources"]["ray_cpus"] == 168
    assert plan["resources"]["partitions"] == plan["resources"]["actor_pool_total"] == 168
    assert plan["resources"]["legacy_barrier_n1"] is False
    assert not out.exists()
    command = plan["command"]
    if kind in {"audio", "video", "pdf", "ads"}:
        assert command[command.index("--ray-num-cpus") + 1] == "168"
    if kind == "ads":
        assert command[command.index("--task") + 1].endswith("pipeline_ad_video.json")
        assert command[command.index("--ingest-partitions") + 1] == "168"
    if kind == "vector":
        assert "--baseline-only" in command
    # explicitly one slot per worker, not one worker per pipeline; the engine decoder variable is set only by AD when >1
    assert all(plan["thread_env"][k] == "1" for k in P.THREAD_ENV + ("LANCE_CPU_THREADS",))
    assert plan["thread_env"]["LANCE_IO_THREADS"] is None
    assert plan["thread_env"]["LANCE_FFMPEG_DECODER_THREADS"] is None
    assert plan["cpu_binding"] == "job_shared_physical_range" and plan["report_table"] == "equal_resource"
    assert plan["host_at_launch"]["mem_gb"] > 0


@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize("mode", ["native", "udf"])
def test_public_operator_mode_reaches_the_task_profile(kind, mode, tmp_path, capsys):
    assert P.main([kind, "--operator-mode", mode, "--dry-run", "--out-dir", str(tmp_path)]) == 0
    command = json.loads(capsys.readouterr().out)["command"]
    profile = json.loads(command[command.index("--cluster_profile") + 1])
    assert profile["operator_mode"] == mode and profile["use_ray"]


def test_b1_only_and_devbox_vector_have_public_launch_paths(tmp_path, capsys):
    assert P.main(["ads", "--nusc-root", "raw", "--official", "official.py",
                   "--dry-run", "--out-dir", str(tmp_path)]) == 0
    command = json.loads(capsys.readouterr().out)["command"]
    assert "--official" in command and "--media-python" not in command
    assert P.main(["vector", "--machine", "devbox", "--profile", "smoke", "--ray-num-cpus", "4",
                   "--vector-task", "tasks/pipeline_lance_vector_search_smoke.json",
                   "--work-dir", "prepared", "--dry-run", "--out-dir", str(tmp_path)]) == 0
    command = json.loads(capsys.readouterr().out)["command"]
    assert command[command.index("--machine") + 1] == "devbox" and "--baseline-only" in command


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
    assert R.udf_concurrency_for(9) is None  # 9 个池 > 4 核预算：不许 each-pool-1 占满全部 CPU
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
    assert task["machine_builds"]["devbox"] == ["V0"]
    with pytest.raises(SystemExit) as exc:
        V.main([*args, "--baseline-only", "--opt-build", "not-read.json"])
    assert exc.value.code == 2 and seen == []
    assert V.main(args) == 0
    assert set(seen[0][0]["builds"]) == {"V0"}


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
        if key in P.RECORDED_THREAD_ENV or key == "VOLC_PRIMARY_EXECUTION":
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


def test_four_profiles_record_thread_policy_binding_and_report_table():
    host = {"logical": 384, "physical": 192, "mem_gb": 1510.0, "shm_gb": 700.0}
    cross = P.execution_budget("cross_arch")
    assert (cross["cpu_binding"], cross["thread_policy"], cross["report_table"]) == (
        "job_shared_physical_range", "controlled", "equal_resource")
    assert cross["thread_env"]["LANCE_CPU_THREADS"] == "1" and cross["thread_env"]["OMP_NUM_THREADS"] == "1"
    assert "LANCE_IO_THREADS" not in cross["thread_env"]      # =1 hangs Lance writes; left at library default until calibrated
    mm = P.execution_budget("machine_max", host=host)
    assert mm["cpu_binding"] == "none" and mm["report_table"] == "machine_capacity"
    assert mm["ray_cpus"] == min(384, int(1510.0 * 0.9 // 8)) and mm["total_gb"] == mm["ray_cpus"] * 8
    oob = P.execution_budget("oob", host=host)
    assert (oob["ray_cpus"], oob["thread_policy"], oob["thread_env"]) == (384, "library_default", {})
    with pytest.raises(ValueError):
        P.execution_budget("machine_max", 999, host=host)


def test_out_of_box_keeps_library_thread_defaults_and_controlled_sets_them():
    ambient = {"OMP_NUM_THREADS": "99", "LANCE_CPU_THREADS": "77", "RAYON_NUM_THREADS": "5"}
    oob = P.execution_env(P.execution_budget("oob", host={"logical": 8}), ambient)
    assert not any(k in oob for k in P.THREAD_ENV + P.LANCE_THREAD_ENV)
    assert oob["VOLC_THREAD_POLICY"] == "library_default"
    ctl = P.execution_env(P.execution_budget("smoke", 4), ambient)
    assert all(ctl[k] == "1" for k in P.THREAD_ENV + ("LANCE_CPU_THREADS",)) and ctl["VOLC_THREAD_POLICY"] == "controlled"
    assert "LANCE_IO_THREADS" not in ctl


def test_receipts_enforce_threads_only_for_controlled_profiles(tmp_path):
    def receipts(budget, env):
        d = tmp_path / budget["profile"]
        d.mkdir()
        (d / "generic-1.json").write_text(json.dumps({"stage": "generic", "ray_cpus": budget["ray_cpus"],
                                                      "cpu_affinity": [0], "thread_env": env}))
        return d
    oob = {**P.execution_budget("oob", host={"logical": 8}), "cpu_affinity": [0, 1]}
    assert P.verify_runtime_receipts("text", receipts(oob, {"OMP_NUM_THREADS": None}), oob)["thread_policy"] == "library_default"
    smoke = {**P.execution_budget("smoke", 4), "cpu_affinity": [0, 1]}
    with pytest.raises(RuntimeError):
        P.verify_runtime_receipts("text", receipts(smoke, {"OMP_NUM_THREADS": "1"}), smoke)   # LANCE_* missing


def test_cpu_report_is_report_only():
    from runner import ray_profile as R
    import json as _j
    profiles = _j.loads((P.ROOT / "configs/ray_profile.json").read_text())["profiles"]
    assert all(p.get("load_target_pct") is None for p in profiles.values())
    assert R.load_status({"load_target_pct": None, "ray_cpus": 80}, 384, 31.5).startswith("只报告")


def test_process_tree_sampler_records_child_threads(tmp_path):
    import subprocess as sp
    from runner.process_threads import ProcessTreeSampler
    sampler = ProcessTreeSampler(os.getpid(), interval_s=0.1).start()
    code = "import threading,time\nts=[threading.Thread(target=time.sleep,args=(0.6,)) for _ in range(5)]\n[t.start() for t in ts]\n[t.join() for t in ts]"
    sp.run([sys.executable, "-c", code], check=True)
    summary = sampler.stop()
    child = [v for k, v in summary["by_role"].items() if k.startswith("python")]
    assert child and child[0]["max_threads_per_process"]["max"] >= 6


def test_ads_launch_records_video_exec_and_not_exposed_knobs():
    from runner import ad_video_launch as A
    task = json.loads((P.ROOT / "tasks/pipeline_ad_video.json").read_text())
    args = SimpleNamespace(tier=None, sample_count=None, sample_seed=None, worker_tensor_size=None, build_workers=None,
                           rounds=None, ray_profile="oob", executor="ray", ray_num_cpus=8, ingest_partitions=None,
                           partitions=None, udf_concurrency=None, udf_batch_size=None, decode_threads=2)
    config = A.resolve_launch(task, args)
    assert config["video_exec"]["udf_batch_size"] == 64 and config["video_exec"]["decode_threads"] == 2
    assert set(config["video_exec"]["not_exposed"]) >= {"engine_gop_concurrency", "resize_threads", "results_return"}
    assert config["warmup"] == 0                                   # 默认不预热，行为与以前相同


def test_ads_warmup_reaches_the_video_processing_workflow(tmp_path, capsys):
    from runner import ad_video_launch as A
    extra = ["--nusc-root", "raw", "--media-python", "env/bin/python", "--media-fork-root", "fork", "--official", "official.py"]
    assert P.main(["ads", "--out-dir", str(tmp_path / "ads"), "--dry-run", "--warmup", "1", *extra]) == 0
    command = json.loads(capsys.readouterr().out)["command"]
    assert command[command.index("--warmup") + 1] == "1"
    task = json.loads((P.ROOT / "tasks/pipeline_ad_video.json").read_text())
    args = SimpleNamespace(tier=None, sample_count=None, sample_seed=None, worker_tensor_size=None, build_workers=None,
                           rounds=None, warmup=1, ray_profile="oob", executor="ray", ray_num_cpus=8,
                           ingest_partitions=None, partitions=None, udf_concurrency=None, udf_batch_size=None,
                           decode_threads=None, task="t.json", nusc_root="raw", media_python="p", media_fork_root="f",
                           official=None, fb_media_engine_path=None, media_engine_path=None, media_importer=None)
    config = A.resolve_launch(task, args)
    argv = A.workflow_command(config, args, tmp_path / "tables", tmp_path / "wf" / "result.json")
    assert argv[argv.index("--warmup") + 1] == "1" and argv[argv.index("--rounds") + 1] == "1"
    assert A.non_negative_int("0") == 0
    with pytest.raises(argparse.ArgumentTypeError):
        A.non_negative_int("-1")


def test_lance_io_threads_below_two_is_rejected(monkeypatch):
    real = json.loads((P.ROOT / "configs/pipelines/primary_runtime.json").read_text())
    real["controlled_thread_pools"]["LANCE_IO_THREADS"] = "1"
    orig = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: json.dumps(real)
                        if self.name == "primary_runtime.json" else orig(self, *a, **k))
    with pytest.raises(ValueError, match="LANCE_IO_THREADS"):
        P.execution_budget("cross_arch")


def test_actor_pools_follow_actual_execution_groups(monkeypatch):
    from runner.pipeline_builder import udf_actor_pools
    monkeypatch.delenv("VOLC_PROCESS_UDF_OPS", raising=False)
    text = json.loads((P.ROOT / "tasks/pipeline_text_fineweb_minhash_lsh_v1.json").read_text())
    base = dict(text["engine_overrides"])
    plain = udf_actor_pools(text["pipeline"], base)
    fused = udf_actor_pools(text["pipeline"], {**base, "fuse_mappers": True})
    assert len(plain) == 8                                  # native MinHash opens no pool
    assert len(fused) == 3 and len(fused[0]["ops"]) == 6    # six stand-in cleaners fuse; official whitespace is a boundary
    native = udf_actor_pools(text["pipeline"], {**base, "fuse_mappers": True, "native_expressions": True})
    assert len(native) < len(plain)                         # native expressions disable fusion but drop regex mappers
    image = json.loads((P.ROOT / "tasks/pipeline_image_full_min_v2.json").read_text())
    # Default: every image CPU UDF runs as a per-partition subprocess (VOLC_PROCESS_UDF_OPS); no actor pool at all.
    assert udf_actor_pools(image["pipeline"], {}) == []
    monkeypatch.setenv("VOLC_PROCESS_UDF_OPS", "")
    assert [g["ops"] for g in udf_actor_pools(image["pipeline"], {})] == [
        ["download_file_mapper"], ["image_blur_mapper"], ["image_deduplicator"]]


def _plan(capsys, kind, tuning, tmp_path, extra=()):
    path = tmp_path / f"{kind}_tuning.json"
    path.write_text(json.dumps(tuning))
    assert P.main([kind, "--out-dir", str(tmp_path / "out"), "--dry-run", "--tuning", str(path), *extra]) == 0
    return json.loads(capsys.readouterr().out)


def test_tuning_rewrites_only_whitelisted_scheduling_knobs(tmp_path, capsys):
    plan = _plan(capsys, "pdf", {"args": {"udf-mode": "process", "object-partitions": 320,
                                          "document-order": "largest_first"}, "env": {"LANCE_CPU_THREADS": 80}}, tmp_path)
    command = plan["command"]
    assert command[command.index("--object-partitions") + 1] == "320"
    assert command[command.index("--udf-mode") + 1] == "process"
    assert command[command.index("--udf-concurrency") + 1] == "168"          # untouched knob keeps the profile value
    assert plan["thread_env"]["LANCE_CPU_THREADS"] == "80" and plan["tuning"]["args"]["object-partitions"] == 320
    text = _plan(capsys, "text", {"profile": {"into_partitions": 160, "fuse_mappers": True},
                                  "env": {"VOLC_DEDUP_NATIVE_PROPAGATION": 1, "VOLC_DEDUP_NATIVE_THREADS": 80}}, tmp_path)
    profile = json.loads(text["command"][text["command"].index("--cluster_profile") + 1])
    assert profile["into_partitions"] == 160 and profile["fuse_mappers"] is True and profile["ray_num_cpus"] == 168


def test_tuning_env_reaches_the_child_and_thread_knobs_reach_the_receipt_check():
    budget = P.execution_budget("cross_arch")
    tuning = P.load_tuning("text", {"env": {"VOLC_DEDUP_NATIVE_PROPAGATION": 1, "LANCE_CPU_THREADS": 40}}, budget)
    P.apply_tuning(["python", "--cluster_profile", "{}"], "text", tuning, budget)
    env = P.execution_env(budget, {"VOLC_DEDUP_NATIVE_PROPAGATION": "0", "PATH": "/bin"})
    assert env["VOLC_DEDUP_NATIVE_PROPAGATION"] == "1" and env["LANCE_CPU_THREADS"] == "40"
    assert budget["thread_env"]["LANCE_CPU_THREADS"] == "40"            # verify_runtime_receipts compares this


def test_daft_native_threads_are_tunable_thread_knobs_capped_by_the_budget():
    """RAYON/TOKIO=1 makes Daft's single RaySwordfishActor per node single-threaded; the knob raises both for the whole job and reaches the receipt check like the Lance thread knobs."""
    budget = P.execution_budget("cross_arch")
    for kind in ("text", "image", "audio", "video", "pdf", "ads"):
        b = P.execution_budget("cross_arch")
        tuning = P.load_tuning(kind, {"env": {"RAYON_NUM_THREADS": 168, "TOKIO_WORKER_THREADS": 168}}, b)
        P.apply_tuning(["python", "--cluster_profile", "{}"], kind, tuning, b)
        assert b["thread_env"]["RAYON_NUM_THREADS"] == "168" and b["thread_env"]["TOKIO_WORKER_THREADS"] == "168"
        assert "RAYON_NUM_THREADS" not in b["tuning_env"]
        env = P.execution_env(b, {"RAYON_NUM_THREADS": "1", "PATH": "/bin"})
        assert env["RAYON_NUM_THREADS"] == "168" and env["OMP_NUM_THREADS"] == "1"
    with pytest.raises(ValueError, match="exceeds"):
        P.load_tuning("text", {"env": {"RAYON_NUM_THREADS": 169}}, budget)
    with pytest.raises(ValueError, match="cannot tune"):
        P.load_tuning("vector", {"env": {"RAYON_NUM_THREADS": 8}}, budget)


@pytest.mark.parametrize("kind, tuning, message", [
    ("text", {"profile": {"native_length_filter": True}}, "cannot tune"),       # native replacement is not scheduling
    ("image", {"env": {"VOLC_DEDUP_NATIVE_PROPAGATION": 1}}, "cannot tune"),
    ("pdf", {"args": {"udf-concurrency": 169}}, "exceeds"),
    ("text", {"env": {"VOLC_UDF_CONCURRENCY": 0}}, "positive"),
    ("video", {"args": {"object-order": "random"}}, "one of"),
    ("audio", {"env": {"LANCE_IO_THREADS": 1}}, "hangs"),
    ("ads", {"steps": {}}, "not supported"),
])
def test_tuning_rejects_non_scheduling_or_over_budget_values(kind, tuning, message):
    with pytest.raises(ValueError, match=message):
        P.load_tuning(kind, tuning, P.execution_budget("cross_arch"))


def test_launch_without_tuning_is_unchanged(tmp_path, capsys):
    assert P.main(["pdf", "--out-dir", str(tmp_path / "o"), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["tuning"] is None and "--udf-mode" not in plan["command"]
