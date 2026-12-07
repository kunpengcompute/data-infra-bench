"""Single AD entry wiring; mocked media boundaries, no Ray or performance run."""
import json
from pathlib import Path
import subprocess
import sys
import os
from types import SimpleNamespace

import pytest

from runner import ad_video_launch as L


def launch_args(tmp_path):
    raw, fork = tmp_path / "raw", tmp_path / "fork"
    raw.mkdir()
    (raw / "v1.0-mini").mkdir()
    (raw / "v1.0-mini/sample_annotation.json").write_text("[]")
    fork.mkdir()
    python, official = tmp_path / "python", tmp_path / "official.py"
    python.touch()
    official.touch()
    return ["--task", str(L.ROOT / "tasks/pipeline_ad_video.json"), "--nusc-root", str(raw),
            "--media-python", str(python), "--media-fork-root", str(fork), "--official", str(official),
            "--sample-count", "2", "--ray-num-cpus", "2", "--out-dir", str(tmp_path / "out")]


def test_task_dry_run_merges_resources_without_starting_or_writing(tmp_path, capsys, monkeypatch):
    argv = launch_args(tmp_path)
    monkeypatch.setattr(L.subprocess, "run", lambda *a, **k: pytest.fail("must not execute"))
    assert L.main([*argv, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["pipeline_id"] == "pipeline_ad_video"
    assert plan["config"]["task_id"] == "pipeline_ad_video@v2"
    assert plan["config"]["resources"] == {"executor": "ray", "ray_profile": "smoke", "ray_num_cpus": 2,
                                            "ingest_partitions": 2, "partitions": 2, "udf_concurrency": 2}
    assert "--use-ray" in plan["command"]
    assert "--ray-build" in plan["command"]
    assert plan["config"]["build_workers"] == 2
    assert "--build-nusc-root" in plan["command"] and "--reuse-ingest" not in plan["command"]
    assert not (tmp_path / "out").exists()


WINDOWS = [{"round": 0, "window": 0, "n_batches": 1, "wall_s": 0.4}, {"round": 0, "window": 1, "n_batches": 1, "wall_s": 0.2},
           {"round": 1, "window": 0, "n_batches": 1, "wall_s": 0.3}, {"round": 1, "window": 1, "n_batches": 1, "wall_s": 0.1}]


# 子脚本按注册表绑定后上报的执行记录（与真实入湖 / 取帧 / B1 子脚本的绑定顺序相同）
INGEST_STAGES = [("rosbag_manifest_read", "ad_stage"), ("rosbag_topic_extract", "ad_stage"),
                 ("h265_nal_parse", "ad_stage"), ("h265_frame_offset_compute", "ad_stage"),
                 ("h265_stream_assemble", "ad_stage"), ("video_frame_quality_join", "ad_stage"),
                 ("write_lance", "ad_ingest_tables")]
ENGINE_STAGES = [("ad_video_frame_lookup_join", "ad_stage"), ("ad_video_media_engine_decode", "ad_stage"),
                 ("ad_video_worker_tensor_assemble", "ad_stage"), ("write_lance", "ad_result_table")]
B1C_STAGES = [("ad_video_b1_container_build", "ad_stage"), ("ad_video_frame_lookup_join", "ad_stage"),
              ("ad_video_b1_container_decode", "ad_stage"), ("ad_video_worker_tensor_assemble", "ad_stage"),
              ("write_lance", "ad_result_table")]


def child_report(stages):
    from runner.op_ledger import OperatorLedger
    ledger = OperatorLedger(None, runner="fake_child")
    for name, contract in stages:
        ledger.resolve(name, contract)
    return ledger.report()


@pytest.mark.parametrize("failure", [None, "build", "ingest", "engine", "b1c", "rollup", "missing_result", "no_windows"])
def test_single_parent_calls_construction_ingest_and_both_routes_and_propagates_failures(tmp_path, monkeypatch, failure):
    from scripts.pipelines import run_ad_video_sampling_candidate as S

    calls = []
    argv = launch_args(tmp_path)
    def metadata(args, tables):
        assert tables.name == "v1.0-mini"
        tables.mkdir(parents=True)
        return {"fingerprint": "metadata-sha"}

    def build(args, out, env):
        calls.append(("build", [], env))
        return None if failure == "build" else {"build_s": 0.01, "bag_root": str(out / "build"), "matches_frozen": True}

    def run(name, arguments, log, env, python=None):
        calls.append((name, arguments, env))
        path = Path(arguments[arguments.index("--result-json") + 1])
        path.parent.mkdir(parents=True, exist_ok=True)
        if arguments[0].endswith("run_ad_video_ingest.py"):
            body = {"pipeline_ad_video_rosbag_ingest": {"scope": {"tier": "s0"}, "status": "ok", "formal": True,
                                                        "frozen_output": {"frames_uri": "frames", "streams_uri": "streams"}}}
            metrics = Path(arguments[arguments.index("--metrics-json") + 1])
            metrics.write_text(json.dumps({"operator_execution": child_report(INGEST_STAGES)}))
            ok = failure != "ingest"
        elif arguments[0].endswith("run_ad_video_gop_dataloader.py"):
            body = {"pipeline_ad_video_gop_dataloader": {"status": "ok", "formal": True,
                    "request_rollup_sha256": "same", "gates": {"gates": {}, "details": {}},
                    "path_metrics": {"e": {"windows": [] if failure == "no_windows" else WINDOWS}},
                    "operator_execution": child_report(ENGINE_STAGES)}}
            ok = failure != "engine"
        else:
            body = {"status": "ok", "requests": {"request_rollup_sha256": "different" if failure == "rollup" else "same"},
                    "build": {"build_s": 0.5}, "timing": {"windows": WINDOWS},
                    "operator_execution": child_report(B1C_STAGES)}
            ok = failure != "b1c"
        path.write_text(json.dumps(body))
        return ok

    def media(args, frozen, out, env):
        directory = out / "media"
        directory.mkdir()
        (directory / S.MEDIA_RECORD).write_text(json.dumps({"engine_path": "e.so"}))
        return directory

    def child(command, **kwargs):
        assert kwargs["env"]["VOLC_RAY_PROFILE"] == "smoke"
        if failure == "missing_result":
            return subprocess.CompletedProcess(command, 0)
        with monkeypatch.context() as scoped:
            scoped.setattr(sys, "argv", command[1:])
            rc = S.main()
        return subprocess.CompletedProcess(command, rc)

    monkeypatch.setattr(L, "prepare_metadata", metadata)
    monkeypatch.setattr(L.subprocess, "run", child)
    monkeypatch.setattr(S, "_build_bags", build)
    monkeypatch.setattr(S, "_run", run)
    monkeypatch.setattr(S, "_prepare_media", media)
    monkeypatch.setattr("runner.ad_video_chain.validate_ingest_for_tier", lambda *a: None)
    monkeypatch.setattr("runner.ad_video_sampling.freeze_sampling", lambda *a, **k: {
        "produced": 2, "shortfall": 0, "requested_count": 2, "request_rollup_sha256": "same", "requests_file": "frozen.jsonl"})
    assert L.main(argv) == (1 if failure else 0)
    parent = json.loads((tmp_path / "out/result.json").read_text())
    assert set(parent) == {"pipeline_ad_video"}
    result = parent["pipeline_ad_video"]
    assert result["formal"] is False
    if failure is None:   # 构建、入湖、采样、媒体表、引擎、B1 全部按 v2 声明绑定（FB / B2 诊断为可选路线）
        ops = result["workflow"]["operator_execution"]
        assert ops["consistent"] is True and not ops["unbound"] and not ops["order_violations"], ops
    assert bool(result["failure_reasons"]) == bool(failure)
    if failure is None:
        assert [name for name, _, _ in calls] == ["build", "入湖", "取帧 rt10_engine", "B1 容器候选"]
        assert result["workflow"]["main_routes"] == ["e", "b1c"]
        assert result["workflow"]["same_requests_all_routes"]
        assert result["formal_blockers"] == ["sampling_contract_unapproved", "b1_container_contract_unapproved"]
        # 各段分别计时；当前分析范围只看视频处理，构建、入湖等单独报告
        timing = result["timing"]
        assert timing["analysis_scope"] == "video_processing" and "wall_s" not in result
        assert set(timing["video_processing"]) == {"e", "b1c"}
        for route in ("e", "b1c"):
            vp = timing["video_processing"][route]
            assert vp["rounds_wall_s"] == [0.6, 0.4] and vp["batches"] == 4
            assert vp["batch_wall_s_p50"] == 0.2 and vp["batch_wall_s_p90"] == 0.4      # 两路同一最近秩定义
        prep = timing["other_stages"]
        assert {"build_s", "ingest_wall_s", "request_generation_s", "media_prep_s", "b1c_container_build_s",
                "metadata_s"} <= set(prep)
        assert prep["build_s"] == 0.01 and prep["b1c_container_build_s"] == 0.5
        assert result["run_wall_s"] >= 0
        for name, arguments, _ in calls[1:]:
            assert "--use-ray" in arguments
            assert arguments[arguments.index("--ray-num-cpus") + 1] == "2"
            assert arguments[arguments.index("--partitions") + 1] == "2"


def test_launch_rejects_bad_config_and_old_output_before_execution(tmp_path, monkeypatch):
    argv = launch_args(tmp_path)
    monkeypatch.setattr(L, "prepare_metadata", lambda *a: pytest.fail("must not prepare"))
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit) as exc:
        L.main(argv)
    assert exc.value.code == 2
    with pytest.raises(SystemExit):
        L.main([*argv, "--ray-profile", "cross_arch", "--ray-num-cpus", "1", "--dry-run"])


def test_existing_ad_video_entry_dispatches_task_mode_and_keeps_old_parser(monkeypatch):
    from scripts.pipelines import run_ad_video as entry
    monkeypatch.setattr(sys, "argv", ["run_ad_video.py", "--task", "tasks/pipeline_ad_video.json"])
    monkeypatch.setattr(L, "main", lambda: 7)
    assert entry.main() == 7


def test_shell_entry_defaults_to_one_unified_ads_launch_without_running_ray(tmp_path):
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    fake_python.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in {"AD_VIDEO_LEGACY", "RAY_PARTITIONS", "RAY_UDF_CONCURRENCY",
                                                         "BATCHES_PER_QUERY", "SHAPES", "ROUNDS", "RAY_CPUS"}}
    env.update(VOLC_DE_BENCH_ROOT=str(tmp_path), PY_B=str(fake_python), PY_E="/engine/bin/python",
               FORK_ROOT="/engine/source", NUSC_ROOT="/raw", B1_OFFICIAL="/official.py")
    script = L.ROOT / "scripts/ops/run_ad_video_acceptance.sh"
    run = subprocess.run(["bash", str(script), str(tmp_path / "out")], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines()[:2] == ["scripts/pipelines/run_primary_pipeline.py", "ads"]
    assert "--nusc-root\n/raw" in run.stdout and "--official\n/official.py" in run.stdout
    assert "run_ad_video_ingest.py" not in run.stdout and "run_ad_video_gop_dataloader.py" not in run.stdout
    env["SHAPES"] = "r1"
    bad = subprocess.run(["bash", str(script), str(tmp_path / "bad")], capture_output=True, text=True, env=env)
    assert bad.returncode == 2 and "SHAPES" in bad.stderr


def test_raw_metadata_conversion_preserves_nuscenes_version_and_needs_no_map_extension(tmp_path):
    from scripts.data.build_nusc_tables_lance import TABLES
    metadata = tmp_path / "raw/v1.0-mini"
    metadata.mkdir(parents=True)
    for table in TABLES:
        (metadata / f"{table}.json").write_text("[]")
    args = SimpleNamespace(metadata_dir=str(metadata), nusc_root=str(metadata.parent))
    output = tmp_path / "run/metadata/v1.0-mini"
    manifest = L.prepare_metadata(args, output)
    assert manifest["version"] == output.name == "v1.0-mini"
    assert manifest["fingerprint"]
    assert set(manifest["tables"]) == set(TABLES)
    assert not (output / "map_intersection.lance").exists()
    assert all((output / f"{table}.lance").is_dir() for table in TABLES)


def test_encoding_stage_is_ray_budgeted_in_bounded_batches_without_starting_real_ray(monkeypatch):
    from scripts.data import build_nusc_h265_rosbag as B
    from runner import ray_profile as R
    events = []
    state = {"ready": False}
    def init(**kwargs):
        state["ready"] = True
        events.append(("init", kwargs["num_cpus"]))
    def remote(**kwargs):
        assert kwargs == {"num_cpus": 1}
        return lambda fn: SimpleNamespace(remote=fn)
    def get(refs):
        events.append(("batch", len(refs)))
        return refs
    def shutdown():
        state["ready"] = False
        events.append(("shutdown", None))
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(is_initialized=lambda: state["ready"], init=init,
                                                           remote=remote, get=get, shutdown=shutdown))
    monkeypatch.setattr(R, "effective_ray_cpus", lambda n: n)
    monkeypatch.setattr(R, "ray_init_args", lambda n: {"num_cpus": n})
    monkeypatch.setattr(R, "record_primary_runtime", lambda *a, **k: None)
    monkeypatch.setattr(B, "_encode", lambda value: value * 2)
    assert B.encode_jobs([1, 2, 3, 4, 5], 2, use_ray=True, ray_num_cpus=2) == [2, 4, 6, 8, 10]
    assert events == [("init", 2), ("batch", 2), ("batch", 2), ("batch", 1), ("shutdown", None)]
    with pytest.raises(ValueError, match="budget"):
        B.encode_jobs([1], 3, use_ray=True, ray_num_cpus=2)
    assert not state["ready"]
