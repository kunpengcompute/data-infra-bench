from __future__ import annotations

import json
from pathlib import Path

from runner.perf_lock import evaluate_perf_lock, input_fingerprint, load_profile


def _ctx(**overrides):
    base = {
        "governor": "performance",
        "swap_total_mb": 0.0,
        "numa_nodes": 1,
        "numa_policy": "node0",
        "ray_lifecycle": "warm",
        "cache_mode": "warm",
        "virtualization": "baremetal",
        "ulimit_nofile": {"soft": 65536, "hard": 65536},
        "thread_env": {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
        },
    }
    base.update(overrides)
    return base


def test_profiles_load():
    assert load_profile("fair_e2e")["name"] == "fair_e2e"
    assert load_profile("attribution")["not_for_fair_e2e_total"] is True
    assert load_profile("engine_best")["leaderboard"] == "engine_best_only"
    assert load_profile("smoke")["data_scale"]["tier"] == "smoke"
    assert load_profile("scale")["data_scale"]["tier"] == "scale"


def test_fair_e2e_passes_when_contract_is_locked(tmp_path: Path):
    task_path = tmp_path / "task.json"
    task = {
        "task_id": "t@v0",
        "input": {"kind": "jsonl", "jsonl_mirror": str(task_path), "rows": 10},
        "pipeline": [{"dj_ops": "op"}],
    }
    task_path.write_text(json.dumps(task), encoding="utf-8")
    result = {"status": "ok", "metrics": {"output_rows": 10}}
    block = evaluate_perf_lock(
        "fair_e2e",
        cluster_profile={
            "ray_num_cpus": 4,
            "dj_np": 4,
            "materialize_policy": "end",
            "timing_tier": "p0",
        },
        task=task,
        task_path=str(task_path),
        engine_id="daft_ray",
        mode="timing",
        result=result,
        lock_context=_ctx(),
    )
    assert block["status"] == "pass"
    assert block["violations"] == []
    assert block["input_fingerprint"]["task_json_sha256"]


def test_fair_e2e_fails_on_wrong_mode_and_budget():
    block = evaluate_perf_lock(
        "fair_e2e",
        cluster_profile={
            "ray_num_cpus": 4,
            "dj_np": 8,
            "materialize_policy": "per_op",
            "timing_tier": "p1",
        },
        engine_id="daft_ray",
        mode="perfrecord",
        result={"status": "ok", "metrics": {"output_rows": 1}},
        lock_context=_ctx(),
    )
    codes = {v["code"] for v in block["violations"]}
    assert block["status"] == "fail"
    assert "cluster_profile_mismatch" in codes
    assert "cpu_budget_mismatch" in codes
    assert "forbidden_instrumentation_mode" in codes


def test_thread_env_and_output_rows_are_hard_failures():
    bad_ctx = _ctx(thread_env={
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    })
    block = evaluate_perf_lock(
        "fair_e2e",
        cluster_profile={"ray_num_cpus": 4, "dj_np": 4, "materialize_policy": "end", "timing_tier": "p0"},
        result={"status": "ok", "metrics": {"output_rows": 0}},
        lock_context=bad_ctx,
    )
    codes = {v["code"] for v in block["violations"]}
    assert "thread_env_mismatch" in codes
    assert "output_rows_not_positive" in codes


def test_attribution_is_marked_not_for_fair_table():
    block = evaluate_perf_lock(
        "attribution",
        cluster_profile={"materialize_policy": "per_op", "timing_tier": "p1"},
        mode="perfrecord",
        result={"status": "ok", "metrics": {"output_rows": 5}},
        lock_context=_ctx(ulimit_nofile={"soft": 4096, "hard": 4096}),
    )
    assert block["not_for_fair_e2e_total"] is True
    assert block["status"] == "pass"


def test_smoke_is_not_for_fair_table_and_scale_marks_representative_tier():
    smoke = evaluate_perf_lock(
        "smoke",
        cluster_profile={},
        mode="timing",
        result={"status": "ok", "metrics": {"output_rows": 1}},
        lock_context=_ctx(ulimit_nofile={"soft": 4096, "hard": 4096}),
    )
    assert smoke["status"] == "pass"
    assert smoke["not_for_fair_e2e_total"] is True
    assert smoke["data_scale"]["tier"] == "smoke"

    scale = evaluate_perf_lock(
        "scale",
        cluster_profile={"ray_num_cpus": 4, "dj_np": 4, "materialize_policy": "end", "timing_tier": "p0"},
        mode="timing",
        result={"status": "ok", "metrics": {"output_rows": 10}},
        lock_context=_ctx(),
    )
    assert scale["status"] == "pass"
    assert scale["not_for_fair_e2e_total"] is False
    assert scale["data_scale"]["tier"] == "scale"


def test_env_only_skips_cluster_profile_and_result():
    # 纯机器 preflight:没给 cluster_profile/result 也不应报 materialize_policy/timing_tier 缺失
    block = evaluate_perf_lock(
        "fair_e2e",
        cluster_profile={},
        result=None,
        lock_context=_ctx(),
        env_only=True,
    )
    codes = {v["code"] for v in block["violations"]}
    assert "cluster_profile_mismatch" not in codes
    assert "output_rows_not_positive" not in codes
    assert block["env_only"] is True
    assert block["status"] == "pass"


def test_env_only_still_catches_thread_and_governor():
    block = evaluate_perf_lock(
        "fair_e2e",
        lock_context=_ctx(governor="powersave",
                           thread_env={"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "1",
                                       "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                                       "VECLIB_MAXIMUM_THREADS": "1"}),
        env_only=True,
    )
    codes = {v["code"] for v in block["violations"]}
    assert "thread_env_mismatch" in codes
    assert "governor_not_locked" in codes
    assert block["status"] == "fail"


def test_input_fingerprint_records_pipeline_and_files(tmp_path: Path):
    manifest = tmp_path / "m.jsonl"
    manifest.write_text('{"x":1}\n', encoding="utf-8")
    task = {
        "task_id": "case@v0",
        "input": {"kind": "file_manifest", "manifest_path": str(manifest), "rows": 1},
        "pipeline": [{"dj_ops": "a"}, {"dj_ops": "b"}],
    }
    fp = input_fingerprint(task, {"bench_target_rows": 10})
    assert fp["pipeline_ops"] == ["a", "b"]
    assert fp["bench_target_rows"] == 10
    assert fp["manifest_path_sha256"]
