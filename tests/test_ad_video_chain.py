"""视频处理 pipeline_ad_video：R2g 请求形状、两段绑定门禁、golden 重跑两段结果。端到端用合成 nuScenes + 真 x265 码流。"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PID = "pipeline_ad_video"
CAMS2 = ("CAM_FRONT", "CAM_BACK")


@pytest.fixture(scope="module", autouse=True)
def current_bag_config(tmp_path_factory):
    from runner import ad_video_chain
    path = tmp_path_factory.mktemp("video_config") / "tiers.json"
    path.write_text(json.dumps({"tiers": {"s10": {"bag_rollup_sha256": "test-bags"}}}), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ad_video_chain, "DEFAULT_TIERS_CONFIG", path)
        yield path


def test_task_registered_with_contract_and_known_ops():
    from runner.golden_acceptance import validate_contract
    from runner.op_source_policy import OP_SOURCE_POLICY, find_stub_ops

    task = json.loads((ROOT / "tasks" / f"{PID}.json").read_text(encoding="utf-8"))
    assert task["task_id"] == f"{PID}@v1" and task["display_name"] == "AD 视频处理"
    ops = [s["dj_ops"] for s in task["pipeline"]]
    assert sorted(set(ops) - set(OP_SOURCE_POLICY)) == [] and find_stub_ops(ops) == []
    assert not [o for o in ops if "index" in o]                        # 不单列建索引步骤
    assert {"ad_video_request_builder", "ad_video_gop_deduplicate", "ad_video_pyav_b2_decode",
            "ad_video_media_engine_decode"} <= set(ops)
    assert task["params"]["paths"] == ["b2", "e"]
    cls = json.loads((ROOT / "configs/pipeline_classification.json").read_text(encoding="utf-8"))
    assert PID in cls["deep_extension"]
    golden = json.loads((ROOT / "configs/golden_acceptance.json").read_text(encoding="utf-8"))
    assert validate_contract({**golden["defaults"], **golden["pipelines"][PID], "pipeline_id": PID}) == []
    from runner.ad_video_chain import ROUTE_GATES
    assert golden["pipelines"][PID]["video_chain_required_paths"] == ["b2", "e"]
    assert {*ROUTE_GATES, "routes_identical", "ray_runner"} <= set(golden["pipelines"][PID]["video_chain_required_gates"])


def _run(shape="r1", paths=("b1", "b2"), rollup="f", formal=True, status="ok", batch_limit=None, batch_stride=1,
         runner="ray"):
    return {"status": status, "formal": formal, "exec_config": {"runner": runner},
            "scope": {"shape": shape, "paths": list(paths), "batches": 10,
                      "batch_limit": batch_limit, "batch_stride": batch_stride,
                      "request_source": "frames_table", "request_file": False},
            "frozen_input": {"frames_rollup_sha256": rollup, "streams_rollup_sha256": "s", "stream_rollup_sha256": "b",
                             "frames_version": 1, "streams_version": 1}}


INGEST = {"status": "ok", "formal": True, "exec_runner": "ray",
          "scope": {"tier": "s10"}, "fingerprints": {"bag_rollup_sha256": "test-bags"},
          "frozen_output": {"frames_rollup_sha256": "f", "streams_rollup_sha256": "s", "stream_rollup_sha256": "b",
                            "frames_version": 1, "streams_version": 1}}


def test_chain_gates_each_violation_fails():
    from runner.ad_video_chain import chain_gates
    good = {"r1": _run("r1"), "r2g": _run("r2g")}
    assert chain_gates(INGEST, good, ("r1", "r2g"), ("b1", "b2"))["all_ok"]

    def failed(ingest=INGEST, dls=good):
        g = chain_gates(ingest, dls, ("r1", "r2g"), ("b1", "b2"))["gates"]
        return {k for k, v in g.items() if not v}

    assert failed(dls={"r1": _run("r1")}) == {"required_shapes_present"}
    assert failed(dls={**good, "r2g": _run("r2g", rollup="other")}) == {"dataloader_reads_this_ingest"}
    assert failed(dls={**good, "r2g": _run("r2g", paths=("b1",))}) == {"required_paths_present"}
    assert failed(dls={**good, "r2g": _run("r1")}) == {"shape_labels_match"}
    assert failed(dls={**good, "r1": _run("r1", formal=False)}) == {"dataloaders_formal"}
    assert failed(ingest={**INGEST, "formal": False}) == {"ingest_formal"}
    assert failed(ingest={"status": "ok", "formal": True}) == {"frozen_input_complete", "dataloader_reads_this_ingest",
                                                               "bag_rollup_current", "ray_runner"}
    assert failed(dls={**good, "r2g": _run("r2g", batch_limit=1)}) == {"no_batch_limit"}
    assert failed(dls={}) >= {"dataloaders_formal", "required_shapes_present"}


def test_formal_chain_requires_ray_for_ingest_and_every_dataloader():
    """正式运行统一用 Ray；本地执行器（ExecConfig 里的 native）只作开发调试，结果不是 formal。"""
    from runner.ad_video_chain import chain_gates
    good = {"r1": _run("r1"), "r2g": _run("r2g")}

    def failed(ingest=INGEST, dls=good):
        return {k for k, v in chain_gates(ingest, dls, ("r1", "r2g"), ("b1", "b2"))["gates"].items() if not v}

    assert failed() == set()
    assert failed(ingest={**INGEST, "exec_runner": "local"}) == {"ray_runner"}
    assert failed(ingest={k: v for k, v in INGEST.items() if k != "exec_runner"}) == {"ray_runner"}   # 旧结果没记执行器
    assert failed(dls={**good, "r2g": _run("r2g", runner="native")}) == {"ray_runner"}
    local = chain_gates(INGEST, {**good, "r2g": _run("r2g", runner="native")}, ("r1", "r2g"), ("b1", "b2"))
    assert local["details"]["runners"] == {"ingest": "ray", "dataloaders": {"r1": "ray", "r2g": "local"}}
    # 本地执行器跑通：执行成功（execution_ok）但不是正式（all_ok）；没有任何开关能关掉这一门
    assert local["execution_ok"] and not local["all_ok"]
    assert chain_gates(INGEST, good, ("r1", "r2g"), ("b1", "b2"))["execution_ok"]
    other = chain_gates({**INGEST, "formal": False}, {**good, "r2g": _run("r2g", runner="native")}, ("r1", "r2g"), ("b1", "b2"))
    assert not other["execution_ok"] and not other["all_ok"]   # 其他门失败仍是执行失败


def test_chain_scope_records_batch_coverage_and_rejects_limit(tmp_path):
    from runner.ad_video_chain import build_chain_result

    ingest = {**INGEST, "scope": {"tier": "s10"}, "fingerprints": {**INGEST["fingerprints"], "input_fingerprint": "i"}}
    ingest_path = tmp_path / "ingest.json"
    ingest_path.write_text(json.dumps({"run_result": ingest}), encoding="utf-8")
    results = {}
    for shape in ("r1", "r2g"):
        run = _run(shape, batch_limit=1 if shape == "r2g" else None)
        run["fingerprints"] = {"input_fingerprint": shape}
        path = tmp_path / f"{shape}.json"
        path.write_text(json.dumps({"run_result": run}), encoding="utf-8")
        results[shape] = path
    chain = build_chain_result(ingest_path, results, required_shapes=("r1", "r2g"), required_paths=("b1", "b2"))
    assert not chain["formal"] and not chain["gates"]["gates"]["no_batch_limit"]
    assert chain["scope"]["shape_coverage"] == {
        "r1": {"batches": 10, "batch_limit": None, "batch_stride": 1, "coverage_mode": "full"},
        "r2g": {"batches": 10, "batch_limit": 1, "batch_stride": 1, "coverage_mode": "sampled"},
    }


def test_chain_gates_require_every_freeze_key_on_both_sides():
    from runner.ad_video_chain import chain_gates
    from runner.ad_video_gop_dataloader import FREEZE_KEYS

    for key in FREEZE_KEYS:
        for side in ("ingest", "dataloader", "both"):
            ingest = json.loads(json.dumps(INGEST))
            run = _run()
            if side in ("ingest", "both"):
                del ingest["frozen_output"][key]
            if side in ("dataloader", "both"):
                del run["frozen_input"][key]
            checked = chain_gates(ingest, {"r1": run}, ("r1",), ("b1", "b2"))
            assert not checked["gates"]["frozen_input_complete"], (key, side)
            assert not checked["gates"]["dataloader_reads_this_ingest"], (key, side)


@pytest.mark.parametrize("field,value", [("request_file", True), ("request_source", "request_file"),
                                        ("request_source", "hc_events"), ("batch_stride", None),
                                        ("batches", None)])
def test_parent_rejects_external_or_unknown_request_scope(field, value):
    from runner.ad_video_chain import chain_gates

    run = _run()
    run["scope"][field] = value
    assert not chain_gates(INGEST, {"r1": run}, ("r1",), ("b1", "b2"))["gates"]["generated_request_scope"]


@pytest.mark.parametrize("wrapper", ["pipeline_ad_video_rosbag_ingest", "run_result"])
@pytest.mark.parametrize("batch_limit", [None, 1])
def test_cli_reuses_ingest_result_and_metrics_formats(tmp_path, monkeypatch, wrapper, batch_limit):
    from scripts.pipelines import run_ad_video as cli

    ingest = {**INGEST, "scope": {"tier": "s10"},
              "frozen_output": {**INGEST["frozen_output"], "frames_uri": "frames", "streams_uri": "streams"}}
    source = tmp_path / "ingest.json"
    source.write_text(json.dumps({wrapper: ingest}), encoding="utf-8")
    result = tmp_path / "result.json"

    def fake_run(name, argv, log, env, python=None):
        shape = argv[argv.index("--shape") + 1]
        run = _run(shape, batch_limit=batch_limit, batch_stride=3)
        Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps(run), encoding="utf-8")
        return True

    monkeypatch.setattr(cli, "_run", fake_run)
    monkeypatch.setattr("sys.argv", ["run_ad_video.py", "--tier", "s10", "--reuse-ingest", str(source),
                                    "--paths", "b1,b2", "--use-ray", "--out-dir", str(tmp_path), "--result-json", str(result)])
    assert cli.main() == (0 if batch_limit is None else 1)
    chain = json.loads(result.read_text())[PID]
    assert chain["formal"] == (batch_limit is None)
    assert chain["scope"]["coverage_mode"] == "sampled"
    assert all(s["batch_stride"] == 3 for s in chain["scope"]["shape_coverage"].values())
    assert all(s["coverage_mode"] == "sampled" for s in chain["scope"]["shape_coverage"].values())


def test_reused_ingest_must_be_formal_and_match_requested_tier():
    from runner.ad_video_chain import validate_ingest_for_tier

    ingest = {**INGEST, "scope": {"tier": "s10"}}
    validate_ingest_for_tier(ingest, "s10")
    with pytest.raises(ValueError, match="不一致"):
        validate_ingest_for_tier(ingest, "all")
    with pytest.raises(ValueError, match="formal"):
        validate_ingest_for_tier({**ingest, "formal": False}, "s10")
    with pytest.raises(ValueError, match="frozen_output"):
        validate_ingest_for_tier({"status": "ok", "formal": True, "scope": {"tier": "s10"}}, "s10")


@pytest.fixture(scope="module")
def e2e(tmp_path_factory, current_bag_config):
    tvi = pytest.importorskip("test_ad_video_ingest")
    if not tvi._have_x265():
        pytest.skip("需要 ffmpeg + libx265")
    from runner.ad_video_gop_dataloader import freeze_input, run_ad_video_gop_dataloader
    from runner.ad_video_rosbag_ingest import run_ad_video_ingest
    from scripts.data.build_nusc_h265_rosbag import build

    base = tmp_path_factory.mktemp("avc")
    root = base / "nusc"
    saved = tvi.N_FRAMES
    tvi.N_FRAMES = 18
    try:
        tvi._write_nusc(root)
    finally:
        tvi.N_FRAMES = saved
    tables = tvi._tables(base, root)
    man = build(tables, root, "t1", base / "bags", workers=2, tiers_cfg=tvi._tiers_cfg(base / "tiers0.json"))
    cfg = tvi._tiers_cfg(base / "tiers.json", rollup=man["bag_rollup_sha256"])
    config = json.loads(current_bag_config.read_text())
    config["tiers"]["t1"] = {"bag_rollup_sha256": man["bag_rollup_sha256"]}
    current_bag_config.write_text(json.dumps(config), encoding="utf-8")
    ingest = run_ad_video_ingest(str(tables), str(base / "bags"), str(base / "ingest"), tier="t1",
                                 tiers_config=cfg)["run_result"]
    frozen = dict(ingest["frozen_output"])
    frozen.update(freeze_input(frozen["frames_uri"], frozen["streams_uri"]))
    ingest = {**ingest, "frozen_output": frozen}
    ingest_json = base / "ingest_result.json"
    ingest_json.write_text(json.dumps({"pipeline_ad_video_rosbag_ingest": ingest}, ensure_ascii=False), encoding="utf-8")
    results = {}
    for shape in ("r1", "r2g"):
        run = run_ad_video_gop_dataloader(frozen["frames_uri"], frozen["streams_uri"], base / f"dl_{shape}",
                                          ingest_result=ingest, shape=shape, paths=("b1", "b2"), batch_limit=None)["run_result"]
        results[shape] = base / f"dl_{shape}.json"
        results[shape].write_text(json.dumps({"pipeline_ad_video_gop_dataloader": run}, ensure_ascii=False), encoding="utf-8")
    return {"base": base, "ingest": ingest, "ingest_json": ingest_json, "results": results, "frames": frozen["frames_uri"]}


def test_r2g_targets_are_anchor_minus_2_and_4_within_two_gops(e2e):
    import lance

    from runner.ad_video_gop_dataloader import build_requests
    rows = build_requests(e2e["frames"], shape="r2g")
    frames = lance.dataset(e2e["frames"]).to_table().to_pylist()
    gop = {(r["stream_id"], int(r["frame_seq_id"])): r["gop_id"] for r in frames}
    assert rows and {r["shape"] for r in rows} == {"r2g"} and all(r["batch_id"].startswith("r2g-") for r in rows)
    by = {}
    for r in rows:
        by.setdefault((r["batch_id"], r["camera_id"]), []).append(r)
    for targets in by.values():
        seq = [int(t["target_frame_seq_id"]) for t in sorted(targets, key=lambda t: t["history_index"])]
        assert seq == [seq[0], seq[0] - 2, seq[0] - 4]
        assert len({gop[(targets[0]["target_stream_id"], s)] for s in seq}) <= 2


def _chain(e2e):
    from runner.ad_video_chain import build_chain_result
    # 合成 e2e 在测试进程的本地执行器上跑（同一进程不能再切到 Ray）：执行成功、不是 formal
    return build_chain_result(e2e["ingest_json"], e2e["results"], required_shapes=("r1", "r2g"), required_paths=("b1", "b2"))


def _contract():
    golden = json.loads((ROOT / "configs/golden_acceptance.json").read_text(encoding="utf-8"))
    # 合成 e2e 没有 fork 引擎，按 B 路线走两段 golden；引擎路线由下面的门禁单测和真实链路验收覆盖
    contract = {**golden["defaults"], **golden["pipelines"][PID], "pipeline_id": PID, "video_chain_required_paths": ["b1", "b2"]}
    # 只用于在本地执行器上核对其他门禁：去掉 ray_runner 后 golden 检查其余各门；
    # 真实合同对同一结果必然拒收，见 test_real_contract_rejects_local_e2e
    contract["video_chain_required_gates"] = [g for g in contract["video_chain_required_gates"] if g != "ray_runner"]
    return contract




def test_chain_golden_reruns_both_segments(e2e):
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    run = _chain(e2e)
    assert run["status"] == "ok" and not run["formal"] and run["formal_blockers"] == ["ray_runner"], run["gates"]
    assert run["scope"]["coverage_mode"] == "full"
    assert "total" not in json.dumps(run["timing"])                     # 两段耗时不相加
    c = _contract()
    obs = extract_observed(run, c, root="/")
    assert obs["ad_video_chain"]["readable"], obs["ad_video_chain"]
    assert check_golden(c, obs) == [], obs["ad_video_chain"].get("sub_errors")


def test_chain_golden_rejects_tampered_dataloader_and_missing_shape(e2e, tmp_path):
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    c = _contract()
    run = _chain(e2e)
    raw = json.loads(e2e["results"]["r2g"].read_text(encoding="utf-8"))
    raw["pipeline_ad_video_gop_dataloader"]["frozen_input"]["frames_rollup_sha256"] = "0" * 64
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    tampered = json.loads(json.dumps(run))
    for step in tampered["steps"]:
        if step.get("shape") == "r2g":
            step["result_json"] = str(bad)
    assert any("dataloader_reads_this_ingest" in e for e in check_golden(c, extract_observed(tampered, c, root="/")))
    missing = json.loads(json.dumps(run))
    missing["steps"] = [s for s in missing["steps"] if s.get("shape") != "r2g"]
    assert any("required_shapes_present" in e for e in check_golden(c, extract_observed(missing, c, root="/")))
    gone = json.loads(json.dumps(run))
    gone["steps"][0]["result_json"] = str(tmp_path / "nope.json")
    assert any("不可回读" in e for e in check_golden(c, extract_observed(gone, c, root="/")))


def test_chain_golden_rejects_limited_child_despite_formal_flag(e2e, tmp_path):
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed

    run = _chain(e2e)
    child = json.loads(e2e["results"]["r2g"].read_text(encoding="utf-8"))
    child["pipeline_ad_video_gop_dataloader"]["scope"]["batch_limit"] = 1
    assert child["pipeline_ad_video_gop_dataloader"]["formal"]
    limited = tmp_path / "limited.json"
    limited.write_text(json.dumps(child), encoding="utf-8")
    for step in run["steps"]:
        if step.get("shape") == "r2g":
            step["result_json"] = str(limited)
    errors = check_golden(_contract(), extract_observed(run, _contract(), root="/"))
    assert any("no_batch_limit" in error for error in errors), errors


def test_parent_golden_rejects_external_request_file(e2e, tmp_path):
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed

    run = _chain(e2e)
    child = json.loads(e2e["results"]["r2g"].read_text(encoding="utf-8"))
    child["pipeline_ad_video_gop_dataloader"]["scope"].update(
        request_file=True, request_source="request_file", batch_limit=None, batch_stride=None)
    external = tmp_path / "external.json"
    external.write_text(json.dumps(child), encoding="utf-8")
    for step in run["steps"]:
        if step.get("shape") == "r2g":
            step["result_json"] = str(external)
    errors = check_golden(_contract(), extract_observed(run, _contract(), root="/"))
    assert any("generated_request_scope" in error for error in errors), errors


def test_stride_200_is_formal_but_explicitly_sampled(e2e, tmp_path):
    from runner.ad_video_chain import build_chain_result
    from runner.ad_video_gop_dataloader import run_ad_video_gop_dataloader
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed

    frozen = e2e["ingest"]["frozen_output"]
    results = {}
    for shape in ("r1", "r2g"):
        run = run_ad_video_gop_dataloader(
            frozen["frames_uri"], frozen["streams_uri"], tmp_path / shape,
            ingest_result=e2e["ingest"], shape=shape, paths=("b1", "b2"),
            batch_limit=None, batch_stride=200)["run_result"]
        assert run["scope"]["batches"] == 1
        path = tmp_path / f"{shape}.json"
        path.write_text(json.dumps(run), encoding="utf-8")
        results[shape] = path
    chain = build_chain_result(e2e["ingest_json"], results, required_shapes=("r1", "r2g"), required_paths=("b1", "b2"))
    assert chain["status"] == "ok" and chain["formal_blockers"] == ["ray_runner"]
    assert chain["scope"]["coverage_mode"] == "sampled"
    assert all(scope == {"batches": 1, "batch_limit": None, "batch_stride": 200, "coverage_mode": "sampled"}
               for scope in chain["scope"]["shape_coverage"].values())
    assert check_golden(_contract(), extract_observed(chain, _contract(), root="/")) == []
    chain["scope"]["coverage_mode"] = "full"
    for recorded in chain["scope"]["shape_coverage"].values():
        recorded.update(coverage_mode="full", batch_stride=1)
    errors = check_golden(_contract(), extract_observed(chain, _contract(), root="/"))
    assert any("coverage_record_matches" in e for e in errors), errors


def test_case_table_lists_one_ads_business_without_claiming_formal_acceptance():
    """业务启用不等于正式验收；AD 父入口只占七条中的一个用例。"""
    from xml.etree import ElementTree as ET
    from zipfile import ZipFile

    task = json.loads((ROOT / "tasks/pipeline_ad_video.json").read_text(encoding="utf-8"))
    assert task["status"]["state"] == "experimental" and task["status"]["formal_matrix"] is False
    formal = json.loads((ROOT / "configs/pipelines/formal_pipelines.json").read_text())
    assert formal["groups"]["primary7"]["tasks"].count("pipeline_ad_video") == 1
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(ROOT / "docs/ops/BENCHMARK_CASE_TABLE.xlsx") as workbook:
        assert workbook.testzip() is None
        main = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        rows = main.findall("s:sheetData/s:row", ns)
        assert len(rows) == 8
        labels = ["".join(row.itertext()) for row in rows[1:]]
        assert sum("BM-AD-05" in label for label in labels) == 1
        assert not any("BM-AD-02" in label or "BM-AD-03" in label for label in labels)
    assert task["active_launch"]["task_id"] == "pipeline_ad_video@v2"


@pytest.mark.parametrize("field", ["coverage_mode", "shape_coverage", "stride", "batches", "shape_mode"])
def test_golden_rejects_missing_or_forged_parent_coverage(e2e, field):
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    run = _chain(e2e)
    scope = run["scope"]
    if field in ("coverage_mode", "shape_coverage"):
        del scope[field]
    elif field == "stride":
        scope["shape_coverage"]["r1"]["batch_stride"] = 200
    elif field == "batches":
        scope["shape_coverage"]["r1"]["batches"] = 999
    else:
        scope["shape_coverage"]["r1"]["coverage_mode"] = "sampled"
    errors = check_golden(_contract(), extract_observed(run, _contract(), root="/"))
    assert any("coverage_record_matches" in e for e in errors), errors


@pytest.mark.parametrize("rollup", [None, "other-bags"])
def test_changed_config_rejects_reuse_and_golden(e2e, tmp_path, monkeypatch, rollup):
    from runner import ad_video_chain
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    from scripts.pipelines import run_ad_video as cli
    run = _chain(e2e)
    config = tmp_path / "changed_tiers.json"
    config.write_text(json.dumps({"tiers": {"t1": {"bag_rollup_sha256": rollup}}}), encoding="utf-8")
    monkeypatch.setattr(ad_video_chain, "DEFAULT_TIERS_CONFIG", config)
    monkeypatch.setattr(cli, "_run", lambda *a: pytest.fail("stale ingest must not start decoding"))
    monkeypatch.setattr("sys.argv", ["run_ad_video.py", "--tier", "t1", "--reuse-ingest", str(e2e["ingest_json"]),
                                    "--paths", "b1,b2", "--out-dir", str(tmp_path / "out"),
                                    "--result-json", str(tmp_path / "result.json")])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert not ad_video_chain.chain_gates(e2e["ingest"], {}, (), ())["gates"]["bag_rollup_current"]
    errors = check_golden(_contract(), extract_observed(run, _contract(), root="/"))
    assert any("bag_rollup_current" in e for e in errors), errors


def _route_runs(tmp_path=None, **overrides):
    """同一形状的 PyAV 与引擎两次运行；tmp_path 给出时写真实结果表，engine_sha 决定引擎的像素。"""
    b = _run("r1", paths=("b2",))
    e = _run("r1", paths=("e",))
    cfg = {"runner": "ray", "partitions": 1, "udf_concurrency": 1, "udf_batch_size": 64, "batches_per_query": 1,
           "thread_tier": "default", "udf_lifecycle": "per_query_window_cold"}
    b.update(request_rollup_sha256="req", rounds=2, exec_config={**cfg, "lance_version": "8.0.1"},
             media_engine_generation=None)
    e.update(request_rollup_sha256="req", rounds=2, exec_config={**cfg, "lance_version": "8.0.1-beta.0"},
             media_engine_generation="current")
    if tmp_path is not None:
        import lance
        import pyarrow as pa
        engine_sha = overrides.get("engine_sha", "aa")
        for run, path, sha in ((b, "b2", "aa"), (e, "e", engine_sha)):
            uri = tmp_path / f"{path}.lance"
            lance.write_dataset(pa.table({"path": [path], "batch_id": ["r1-0"], "slot": pa.array([0], pa.int32()),
                                          "status": ["ok"], "failure_code": pa.array([None], pa.string()),
                                          "rgb_sha256": [sha]}), str(uri), mode="overwrite")
            run["lance_outputs"] = {"ad_video_target_results": str(uri)}
            run["lance_output_versions"] = {"ad_video_target_results": lance.dataset(str(uri)).version}
    return b, e


def test_route_gates_each_violation_fails():
    from runner.ad_video_chain import ROUTE_GATES, chain_gates

    def failed(mutate=lambda b, e: None):
        b, e = _route_runs()
        mutate(b, e)
        gates = chain_gates(INGEST, {"r1/pyav": b, "r1/engine": e}, ("r1",), ("b2", "e"))["gates"]
        return {k for k, v in gates.items() if not v}

    assert failed() == set()
    assert failed(lambda b, e: e.update(request_rollup_sha256="other")) == {"routes_same_requests"}
    assert failed(lambda b, e: b.update(request_rollup_sha256=None, ) or e.update(request_rollup_sha256=None)) == {"routes_same_requests"}
    assert failed(lambda b, e: e["exec_config"].update(partitions=4)) == {"routes_same_exec"}
    assert failed(lambda b, e: b["exec_config"].update(lance_version="8.0.1-beta.0")) == {"b_routes_open_source_lance"}
    assert failed(lambda b, e: e.update(media_engine_generation="legacy")) == {"e_route_current_engine"}
    assert failed(lambda b, e: e["scope"].update(paths=["b2"])) == {"required_paths_present", "b_routes_open_source_lance"}
    # 合同不要求引擎时这组门不适用，但门本身仍存在，golden 不会漏项
    b, e = _route_runs()
    b["exec_config"]["lance_version"] = "9"
    gates = chain_gates(INGEST, {"r1": b}, ("r1",), ("b2",))["gates"]
    assert all(gates[g] for g in ROUTE_GATES)


def test_route_agreement_compares_pixels_from_tables(tmp_path):
    from runner.ad_video_chain import route_agreement

    b, e = _route_runs(tmp_path)
    same = route_agreement({"r1/pyav": b, "r1/engine": e}, ("b2", "e"))
    assert same["all_ok"] and same["by_shape"]["r1"] == {"targets": 1, "identical_ok": 1, "missing_paths": []}
    b, e = _route_runs(tmp_path, engine_sha="bb")
    differ = route_agreement({"r1/pyav": b, "r1/engine": e}, ("b2", "e"))
    assert not differ["all_ok"] and differ["diffs"]
    assert not route_agreement({"r1/pyav": b}, ("b2", "e"))["all_ok"]              # 引擎结果缺失
    e["lance_outputs"] = {}
    assert not route_agreement({"r1/pyav": b, "r1/engine": e}, ("b2", "e"))["all_ok"]
    assert route_agreement({"r1": b}, ("b1", "b2")) == {"applicable": False, "all_ok": True, "by_shape": {}, "diffs": []}


def _cli_args(tmp_path, source, *extra):
    return ["run_ad_video.py", "--tier", "s10", "--reuse-ingest", str(source), "--out-dir", str(tmp_path / "out"),
            "--result-json", str(tmp_path / "result.json"), *extra]


def _reusable_ingest(tmp_path):
    ingest = {**INGEST, "frozen_output": {**INGEST["frozen_output"], "frames_uri": "frames", "streams_uri": "streams"}}
    source = tmp_path / "ingest.json"
    source.write_text(json.dumps({"run_result": ingest}), encoding="utf-8")
    return source


def test_cli_engine_route_requires_fork_env_before_any_work(tmp_path, monkeypatch):
    from scripts.pipelines import run_ad_video as cli
    monkeypatch.setattr(cli, "_run", lambda *a, **k: pytest.fail("不得启动任何子任务"))
    monkeypatch.setattr("sys.argv", _cli_args(tmp_path, _reusable_ingest(tmp_path)))
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def _media_dir(tmp_path, frames_uri="frames"):
    media = tmp_path / "media"
    media.mkdir()
    (media / "ad_video_media.lance").mkdir()
    (media / "media_fork_build_record.json").write_text(json.dumps({"engine_path": "/fork/engine.so"}), encoding="utf-8")
    (media / "media_reference_manifest.json").write_text(json.dumps(
        {"frames_uri": frames_uri, "streams_uri": "streams", "frames_version": 1, "streams_version": 1}), encoding="utf-8")
    return media


def test_cli_rejects_media_built_from_another_ingest(tmp_path, monkeypatch):
    from scripts.pipelines import run_ad_video as cli
    media = _media_dir(tmp_path, frames_uri="elsewhere")
    monkeypatch.setattr(cli, "_run", lambda *a, **k: pytest.fail("不得启动取帧"))
    monkeypatch.setattr("sys.argv", _cli_args(tmp_path, _reusable_ingest(tmp_path), "--media-python", "/x/bin/python",
                                              "--media-fork-root", "/fork", "--reuse-media", str(media)))
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_cli_runs_pyav_and_engine_in_their_own_environments(tmp_path, monkeypatch):
    from scripts.pipelines import run_ad_video as cli
    media = _media_dir(tmp_path)
    calls = []

    def fake_run(name, argv, log, env, python=None):
        calls.append({"paths": argv[argv.index("--paths") + 1], "shape": argv[argv.index("--shape") + 1], "python": python,
                      "ld": env.get("LD_LIBRARY_PATH"), "argv": argv})
        run = _run(argv[argv.index("--shape") + 1], paths=argv[argv.index("--paths") + 1].split(","))
        Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps(run), encoding="utf-8")
        return True

    monkeypatch.setattr(cli, "_run", fake_run)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/b/lib")
    monkeypatch.setattr("sys.argv", _cli_args(tmp_path, _reusable_ingest(tmp_path), "--media-python", "/x/bin/python",
                                              "--media-fork-root", "/fork", "--reuse-media", str(media)))
    assert cli.main() == 1                                                          # 假运行没有结果表，routes_identical 不过
    assert [(c["shape"], c["paths"], c["python"], c["ld"]) for c in calls] == [
        ("r1", "b2", None, "/b/lib"), ("r1", "e", "/x/bin/python", "/x/lib"),
        ("r2g", "b2", None, "/b/lib"), ("r2g", "e", "/x/bin/python", "/x/lib")]
    engine = next(c for c in calls if c["paths"] == "e")["argv"]
    assert engine[engine.index("--media-engine-path") + 1] == "/fork/engine.so"
    assert {c["argv"][c["argv"].index("--batches-per-query") + 1] for c in calls} == {"1"}   # 默认逐批
    chain = json.loads((tmp_path / "result.json").read_text())[PID]
    assert chain["scope"]["shapes"] == ["r1", "r2g"] and chain["scope"]["paths"] == ["b2", "e"]
    assert {s["label"] for s in chain["steps"] if "label" in s} == {"r1/pyav", "r1/engine", "r2g/pyav", "r2g/engine"}
    assert chain["formal_perf"] is False


def test_cli_forwards_batches_per_query_to_both_routes(tmp_path, monkeypatch):
    from scripts.pipelines import run_ad_video as cli
    media = _media_dir(tmp_path)
    calls = []

    def fake_run(name, argv, log, env, python=None):
        calls.append(argv)
        run = _run(argv[argv.index("--shape") + 1], paths=argv[argv.index("--paths") + 1].split(","))
        Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps(run), encoding="utf-8")
        return True

    monkeypatch.setattr(cli, "_run", fake_run)
    monkeypatch.setattr("sys.argv", _cli_args(tmp_path, _reusable_ingest(tmp_path), "--media-python", "/x/bin/python",
                                              "--media-fork-root", "/fork", "--reuse-media", str(media),
                                              "--batches-per-query", "16"))
    cli.main()
    assert len(calls) == 4
    assert {argv[argv.index("--batches-per-query") + 1] for argv in calls} == {"16"}


def test_e2e_ingest_records_actual_runner_and_local_chain_is_not_formal(e2e):
    from runner.ad_video_chain import build_chain_result
    assert e2e["ingest"]["exec_runner"] == "local"
    chain = build_chain_result(e2e["ingest_json"], e2e["results"], required_shapes=("r1", "r2g"), required_paths=("b1", "b2"))
    assert chain["status"] == "ok" and not chain["formal"] and chain["gates"]["gates"]["ray_runner"] is False
    assert chain["gates"]["details"]["runners"] == {"ingest": "local", "dataloaders": {"r1": "local", "r2g": "local"}}


def test_real_contract_rejects_local_e2e(e2e):
    """反向：真实 golden 合同对本地执行器结果必须报 ray_runner，不能因执行成功而通过。"""
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    golden = json.loads((ROOT / "configs/golden_acceptance.json").read_text(encoding="utf-8"))
    contract = {**golden["defaults"], **golden["pipelines"][PID], "pipeline_id": PID, "video_chain_required_paths": ["b1", "b2"]}
    errors = check_golden(contract, extract_observed(_chain(e2e), contract, root="/"))
    assert any("ray_runner" in e for e in errors), errors


def test_cli_without_use_ray_is_local_debug_and_not_formal(tmp_path, monkeypatch, capsys):
    from scripts.pipelines import run_ad_video as cli

    def fake_run(name, argv, log, env, python=None):
        assert "--use-ray" not in argv
        run = _run(argv[argv.index("--shape") + 1], runner="native")
        Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps(run), encoding="utf-8")
        return True

    monkeypatch.setattr(cli, "_run", fake_run)
    monkeypatch.setattr("sys.argv", _cli_args(tmp_path, _reusable_ingest(tmp_path), "--paths", "b1,b2"))
    assert cli.main() == 0                       # 本地调试执行成功
    assert "本地执行器调试模式" in capsys.readouterr().out
    chain = json.loads((tmp_path / "result.json").read_text())[PID]
    assert chain["status"] == "ok" and chain["formal"] is False and chain["formal_blockers"] == ["ray_runner"]


def test_cli_local_debug_still_fails_on_real_errors(tmp_path, monkeypatch):
    """本地调试的 rc=0 只代表执行成功；其他门禁失败（如子任务非 formal）仍 rc=1、status=failed。"""
    from scripts.pipelines import run_ad_video as cli

    def fake_run(name, argv, log, env, python=None):
        run = _run(argv[argv.index("--shape") + 1], runner="native", formal=False)
        Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps(run), encoding="utf-8")
        return True

    monkeypatch.setattr(cli, "_run", fake_run)
    monkeypatch.setattr("sys.argv", _cli_args(tmp_path, _reusable_ingest(tmp_path), "--paths", "b1,b2"))
    assert cli.main() == 1
    chain = json.loads((tmp_path / "result.json").read_text())[PID]
    assert chain["status"] == "failed" and chain["formal"] is False


def test_t10_requests_pick_real_frames_nearest_to_minus_0p1_and_0p2_s(e2e):
    """t10：当前帧 + 前 0.1 / 0.2 s，按真实时间戳取同一路相机更早的最近帧；批顺序按固定种子打乱、可复现。"""
    import lance

    from runner.ad_video_gop_dataloader import (TIME_HISTORY_TOL_NS, build_requests, camera_order,
                                                request_time_offsets)
    frames = lance.dataset(e2e["frames"]).to_table().to_pylist()
    ts = {(r["stream_id"], int(r["frame_seq_id"])): int(r["timestamp_ns"]) for r in frames}
    cams = camera_order(r["camera_id"] for r in frames)
    rows = build_requests(e2e["frames"], shape="t10")
    assert rows and rows == build_requests(e2e["frames"], shape="t10")       # 固定种子，可复现
    by_batch = defaultdict(list)
    for r in rows:
        by_batch[r["batch_id"]].append(r)
    order = list(dict.fromkeys(r["batch_id"] for r in rows))
    assert order != sorted(order)                                              # 确实打乱了 clip 访问顺序
    for reqs in by_batch.values():
        assert [r["slot"] for r in reqs] == list(range(3 * len(cams)))
        assert [(r["history_index"], r["camera_id"]) for r in reqs] == [(h, c) for h in range(3) for c in cams]
        for cam in cams:
            seq = [r for r in reqs if r["camera_id"] == cam]
            t0 = ts[(seq[0]["target_stream_id"], seq[0]["target_frame_seq_id"])]
            assert seq[0]["target_stream_id"] == seq[1]["target_stream_id"] == seq[2]["target_stream_id"]
            assert seq[0]["target_frame_seq_id"] > seq[1]["target_frame_seq_id"] > seq[2]["target_frame_seq_id"]
            for h, off_ns in ((1, 100_000_000), (2, 200_000_000)):
                got = t0 - ts[(seq[h]["target_stream_id"], seq[h]["target_frame_seq_id"])]
                assert abs(got - off_ns) <= TIME_HISTORY_TOL_NS
    report = request_time_offsets(e2e["frames"], rows)
    assert report["requested_offsets_ms"] == [0.0, 100.0, 200.0]
    assert report["actual_offsets_ms"]["0"]["max"] == 0
    assert 50 <= report["actual_offsets_ms"]["1"]["min"] <= report["actual_offsets_ms"]["1"]["max"] <= 150
    assert 150 <= report["actual_offsets_ms"]["2"]["min"] <= report["actual_offsets_ms"]["2"]["max"] <= 250
    limited = build_requests(e2e["frames"], shape="t10", batch_limit=1)
    assert {r["batch_id"] for r in limited} == {order[0]}                     # 限批取打乱后的前几批
    assert request_time_offsets(e2e["frames"], build_requests(e2e["frames"], shape="r1")) is None


def test_t10_skips_anchor_without_real_history_instead_of_padding(e2e):
    """反向：锚点之前没有满足 0.1 / 0.2 s 的真实帧（如流的第一个关键帧）就不进清单，不补帧、不复用当前帧。"""
    import lance

    from runner.ad_video_gop_dataloader import build_requests
    frames = lance.dataset(e2e["frames"]).to_table().to_pylist()
    first_tokens = {r["sample_token"] for r in frames if r.get("sample_token") and int(r["frame_seq_id"]) == 0}
    rows = build_requests(e2e["frames"], shape="t10")
    assert first_tokens and not first_tokens & {r["requested_sample_token"] for r in rows}


def test_t10_dataloader_run_is_formal_and_records_offsets(e2e, tmp_path):
    from runner.ad_video_gop_dataloader import run_ad_video_gop_dataloader
    frozen = e2e["ingest"]["frozen_output"]
    run = run_ad_video_gop_dataloader(frozen["frames_uri"], frozen["streams_uri"], tmp_path / "t10",
                                      ingest_result=e2e["ingest"], shape="t10", paths=("b1", "b2"),
                                      batch_limit=None)["run_result"]
    assert run["formal"], run["gates"]
    assert run["gates"]["gates"]["standard_shape_all_ok"] and run["gates"]["gates"]["targets_match_oracle"]
    offsets = run["scope"]["time_offsets"]
    assert offsets["shape"] == "t10" and set(offsets["actual_offsets_ms"]) == {"0", "1", "2"}


def _fake_build_and_ingest(calls, frozen_rollup):
    """构建段写 bag_manifest，入湖写可复用的入湖结果，取帧写 Ray 子结果；只核对入口的编排与记录，不代表真实执行。"""
    def fake_run(name, argv, log, env, python=None):
        calls.append((name, argv))
        if argv[0].endswith("build_nusc_h265_rosbag.py"):
            out, tier = Path(argv[argv.index("--out") + 1]), argv[argv.index("--tier") + 1]
            (out / tier).mkdir(parents=True, exist_ok=True)
            (out / tier / "bag_manifest.json").write_text(json.dumps(
                {"bag_rollup_sha256": frozen_rollup, "bags": [{"name": "b"}], "n_frames": 30, "n_key_frames": 6,
                 "encode_seconds": 1.5, "encoder": {"codec": "libx265"}, "tools": {}}), encoding="utf-8")
        elif argv[0].endswith("run_ad_video_ingest.py"):
            bag_root, tier = Path(argv[argv.index("--bag-root") + 1]), argv[argv.index("--tier") + 1]
            rollup = json.loads((bag_root / tier / "bag_manifest.json").read_text())["bag_rollup_sha256"]
            ingest = {**INGEST, "scope": {"tier": "s10"}, "fingerprints": {"bag_rollup_sha256": rollup},
                      "frozen_output": {**INGEST["frozen_output"], "frames_uri": "frames", "streams_uri": "streams"}}
            Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps({"run_result": ingest}), encoding="utf-8")
        else:
            run = _run(argv[argv.index("--shape") + 1])
            Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps(run), encoding="utf-8")
        return True
    return fake_run


def test_cli_build_stage_is_timed_separately_and_feeds_ingest(tmp_path, monkeypatch, current_bag_config):
    from scripts.pipelines import run_ad_video as cli
    frozen = json.loads(current_bag_config.read_text())["tiers"]["s10"]["bag_rollup_sha256"]
    calls = []
    monkeypatch.setattr(cli, "_run", _fake_build_and_ingest(calls, frozen))
    monkeypatch.setattr("scripts.pipelines.run_ad_video_ingest._resolve_tables_dir", lambda arg: tmp_path / "tables")
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["run_ad_video.py", "--tier", "s10", "--build-nusc-root", str(tmp_path / "nusc"),
                                    "--paths", "b1,b2", "--use-ray", "--out-dir", str(out),
                                    "--result-json", str(tmp_path / "result.json")])
    assert cli.main() == 0
    names = [n for n, _ in calls]
    assert names[:2] == ["构建", "入湖"]
    ingest_argv = calls[1][1]
    assert ingest_argv[ingest_argv.index("--bag-root") + 1] == str(out / "build")
    build = json.loads((tmp_path / "result.json").read_text())[PID]["build"]
    assert build["stage"] == "build" and build["build_s"] >= 0 and build["matches_frozen"] is True
    assert build["bag_rollup_sha256"] == frozen and build["n_frames"] == 30


def test_cli_build_stage_reports_rollup_mismatch_and_is_exclusive(tmp_path, monkeypatch):
    from scripts.pipelines import run_ad_video as cli
    calls = []
    monkeypatch.setattr(cli, "_run", _fake_build_and_ingest(calls, "other-rollup"))
    monkeypatch.setattr("scripts.pipelines.run_ad_video_ingest._resolve_tables_dir", lambda arg: tmp_path / "tables")
    monkeypatch.setattr("sys.argv", ["run_ad_video.py", "--tier", "s10", "--build-nusc-root", str(tmp_path / "nusc"),
                                    "--paths", "b1,b2", "--use-ray", "--out-dir", str(tmp_path / "out"),
                                    "--result-json", str(tmp_path / "result.json")])
    # 重新构建的 bag 与冻结值不同：构建记录如实写明，入口按原有规则拒绝复用这次入湖（rc=2），不启动取帧
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert not any(a[0].endswith("run_ad_video_gop_dataloader.py") for _, a in calls)
    build = json.loads((tmp_path / "out" / "build_result.json").read_text())
    assert build["matches_frozen"] is False and build["bag_rollup_sha256"] == "other-rollup"
    for extra in (["--bag-root", "x"], ["--reuse-ingest", "y"]):
        monkeypatch.setattr("sys.argv", ["run_ad_video.py", "--tier", "s10", "--build-nusc-root", "n", *extra,
                                        "--paths", "b1,b2", "--out-dir", str(tmp_path / "o2"), "--result-json", "r.json"])
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2


def test_t10_plan_reports_requested_accepted_rejected_with_reasons(e2e, tmp_path):
    """拒绝门不能静默减少工作量：请求 = 接受 + 拒绝，每个拒绝有原因与证据；逐目标记录目标 / 实际时间与偏差。"""
    import lance

    from runner.ad_video_gop_dataloader import (TIME_HISTORY_TOL_NS, _time_history_plan, build_requests,
                                                camera_order, request_time_offsets)
    frames = lance.dataset(e2e["frames"]).to_table().to_pylist()
    cams = camera_order(r["camera_id"] for r in frames)
    plan = _time_history_plan(frames, "t10", cams)
    assert plan["requested"] == len(plan["accepted"]) + len(plan["rejected"]) and plan["rejected"]
    assert all(x["reason"] in {"missing_camera", "no_frame_within_tolerance", "duplicate_frame"} for x in plan["rejected"])
    rows = build_requests(e2e["frames"], shape="t10")
    out = tmp_path / "targets.jsonl"
    rep = request_time_offsets(e2e["frames"], rows, out)
    a = rep["anchors"]
    assert a["requested"] == a["accepted"] + a["rejected"] and a["emitted_batches"] == a["accepted"]
    assert sum(a["rejected_by_reason"].values()) == a["rejected"]
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(recs) == len(rows)
    for r in recs:
        assert r["deviation_ms"] == (r["actual_ns"] - r["want_ns"]) / 1e6
        assert abs(r["deviation_ms"]) <= TIME_HISTORY_TOL_NS / 1e6 and r["actual_ns"] <= r["current_ns"]
    # 去掉一路相机的所有帧：该相机缺失的锚点必须被记为 missing_camera，不能补造
    drop = cams[-1]
    plan2 = _time_history_plan([f for f in frames if f["camera_id"] != drop], "t10", cams)
    assert not plan2["accepted"] and {x["reason"] for x in plan2["rejected"]} == {"missing_camera"}
    # 时间戳整体拉开到 > 容差：必须整批拒绝 no_frame_within_tolerance，附目标与最近帧时间
    sparse = [{**f, "timestamp_ns": int(f["timestamp_ns"]) * 3} for f in frames]
    plan3 = _time_history_plan(sparse, "t10", cams)
    reasons = {x["reason"] for x in plan3["rejected"]}
    assert "no_frame_within_tolerance" in reasons
    ex = next(x for x in plan3["rejected"] if x["reason"] == "no_frame_within_tolerance")
    assert abs(ex["nearest_ns"] - ex["want_ns"]) > TIME_HISTORY_TOL_NS


def test_shared_resize_is_the_prior_swscale_bilinear_path_without_shared_storage():
    """公共缩放 = 既有已交付后处理的 libswscale BILINEAR（RGB24→RGB24，threads=1），不是自写算法；
    复用上下文与每次新建逐字节相同；每次返回独立存储，后一次调用不会覆盖前一次的结果。"""
    import av
    import numpy as np

    from runner.ad_video_common import CAMERA_TENSOR_SIZE, SharedResizer, parse_tensor_size, resize_identity, resize_rgb
    assert CAMERA_TENSOR_SIZE["pinhole"] == (1280, 704) and CAMERA_TENSOR_SIZE["fisheye"] == (768, 512)
    assert parse_tensor_size("1280x704") == (1280, 704)
    with pytest.raises(ValueError):
        parse_tensor_size("1280*704")
    rng = np.random.default_rng(7)
    a, b = (rng.integers(0, 256, size=(90, 160, 3), dtype=np.uint8) for _ in range(2))
    prior = av.VideoFrame.from_ndarray(a, format="rgb24").reformat(
        width=128, height=70, format="rgb24", interpolation="BILINEAR", threads=1).to_ndarray()
    assert np.array_equal(resize_rgb(a, 128, 70), prior)
    shared = SharedResizer()
    ra = shared(a, 128, 70)
    rb = shared(b, 128, 70)
    assert np.array_equal(ra, prior) and ra.shape == (70, 128, 3) and ra.dtype == np.uint8
    assert not np.shares_memory(ra, rb)
    keep = ra.copy()
    shared(b, 128, 70)
    assert np.array_equal(ra, keep)                                   # 后续调用不覆盖已返回的数组
    same = resize_rgb(a, 160, 90)
    assert np.array_equal(same, a) and not np.shares_memory(same, a)
    ident = resize_identity()
    assert ident["interpolation"] == "BILINEAR" and ident["threads"] == 1 and ident["pyav"] == av.__version__


def test_assemble_resized_keeps_failed_targets_masked():
    """组装保留失败目标：位置填 0、valid=False、meta 保留失败码且无 sha，不从张量里丢行。"""
    import numpy as np

    from runner.ad_video_gop_dataloader import assemble_resized
    rgb = np.full((9, 16, 3), 200, dtype=np.uint8).tobytes()
    base = {"batch_id": "b", "shape": "t10", "requested_sample_token": "s", "stream_id": "x", "gop_id": 0,
            "frame_seq_id": 1, "width": 16, "height": 9}
    items = [{**base, "slot": 1, "history_index": 0, "camera_id": "CAM_FRONT_RIGHT", "status": "failed",
              "failure_code": "decode_error", "rgb": None},
             {**base, "slot": 0, "history_index": 0, "camera_id": "CAM_FRONT", "status": "ok", "failure_code": None, "rgb": rgb}]
    out = assemble_resized(items, 8, 4)
    assert out["tensor"].shape == (1, 2, 4, 8, 3) and out["valid"].tolist() == [True, False]
    assert (out["tensor"][0, 1] == 0).all() and (out["tensor"][0, 0] == 200).all()
    assert [m["slot"] for m in out["meta"]] == [0, 1]
    assert out["meta"][1]["failure_code"] == "decode_error" and out["meta"][1]["rgb_sha256"] is None


def test_worker_tensor_window_resizes_in_udf_and_matches_resized_oracle(e2e, tmp_path):
    """worker 内公共缩放 + 组装：张量形状 / dtype / 组装位置写进结果；oracle 用同一缩放后逐目标一致；B2 读取计划仍对账。"""
    from runner.ad_video_gop_dataloader import ExecConfig, dataloader_gates, run_ad_video_gop_dataloader
    frozen = e2e["ingest"]["frozen_output"]
    cfg = ExecConfig(worker_tensor_size="40x24")
    res = run_ad_video_gop_dataloader(frozen["frames_uri"], frozen["streams_uri"], tmp_path / "wt",
                                      ingest_result=e2e["ingest"], shape="t10", paths=("b1", "b2"),
                                      batch_limit=None, exec_config=cfg)
    run = res["run_result"]
    assert run["formal"], [k for k, v in run["gates"]["gates"].items() if not v]
    g = run["gates"]["gates"]
    assert g["targets_match_oracle"] and g["standard_shape_all_ok"] and g["range_plan"]
    spec = run["tensor_spec"]
    assert spec["assembled_in"] == "daft_udf" and spec["worker_tensor_size"] == "40x24"
    assert spec["example_batch_shape"][-3:] == [24, 40, 3] and spec["example_batch_shape"][0] == 3
    assert spec["dtype"] == "uint8" and spec["source_sizes"] and "40x24" not in spec["source_sizes"]
    assert spec["resize_identity"]["interpolation"] == "BILINEAR"
    from runner.ad_video_gop_dataloader import TIMING_BOUNDARY_WORKER
    assert run["timing_boundary"] == TIMING_BOUNDARY_WORKER and g["timing_boundary_declared"]
    for path in ("b1", "b2"):
        pm = run["path_metrics"][path]
        assert pm["tensor_worker_pids"]
        assert "daft_fgh_s_total" not in pm and "i_assemble_share" not in pm   # worker 模式不冒用纯 F/G/H 与 I 组装
        assert pm["daft_query_incl_worker_postprocess_s_total"] > 0 and pm["driver_arrow_view_s_total"] >= 0
        assert all("daft_query_incl_worker_postprocess_s" in w and "daft_fgh_s" not in w for w in pm["windows"])
    # 反向：golden 若不按同一缩放合同重算 oracle（丢掉 worker_tensor_size），逐目标像素必须对不上
    out = tmp_path / "wt"
    facts = {"paths": ["b1", "b2"], "path_metrics": run["path_metrics"], "rounds_consistent": run["rounds_consistent"],
             "timing_boundary": run["timing_boundary"],
             "exec_config": {k: v for k, v in run["exec_config"].items() if k != "worker_tensor_size"}}
    bad = dataloader_gates(out, frozen["frames_uri"], frozen["streams_uri"], frozen, facts)
    assert not bad["gates"]["targets_match_oracle"]
    good = dataloader_gates(out, frozen["frames_uri"], frozen["streams_uri"], frozen, {**facts, "exec_config": run["exec_config"]})
    assert good["gates"]["targets_match_oracle"]


B1_OFFICIAL = os.environ.get("VOLC_B1_OFFICIAL_PY")


def test_b1c_build_copy_remux_keeps_cfr_contract_and_records_time_mapping(e2e, tmp_path):
    """B1 容器候选构建段：只封装不重编码，CFR 合同（帧数、pts=帧号、time_base=1/fps）逐流核对，记录存储与名义 / 真实时间偏差。"""
    import lance

    from runner.ad_video_b1_container import B1C_MEDIA_TABLE, build_b1c_media, time_mapping
    from runner.ad_video_common import default_stream_root
    frozen = e2e["ingest"]["frozen_output"]
    sids = sorted({r["stream_id"] for r in lance.dataset(frozen["streams_uri"]).to_table(columns=["stream_id"]).to_pylist()})
    rec = build_b1c_media(frozen["streams_uri"], default_stream_root(frozen["streams_uri"]), tmp_path, sids, 12)
    assert rec["cfr_contract_ok"] and rec["streams"] == len(sids) and rec["mp4_bytes_total"] > 0
    assert all(c["pts_is_index"] and c["time_base"] == "1/12" for c in rec["per_stream"].values())
    tbl = lance.dataset(str(tmp_path / B1C_MEDIA_TABLE)).to_table(columns=["stream_id", "n_frames"]).to_pylist()
    assert sorted(r["stream_id"] for r in tbl) == sids
    tm = time_mapping(frozen["frames_uri"], sids, 12)
    assert set(tm["per_stream"]) == set(sids) and tm["max_abs_ms"] is not None
    # 反向：帧率与码流不符时 CFR 合同不成立（容器 time_base 与 1/fps 不一致）→ 整路拒绝，不进 Lance 表
    bad = build_b1c_media(frozen["streams_uri"], default_stream_root(frozen["streams_uri"]), tmp_path / "bad", sids[:1], 12)
    assert bad["cfr_contract_ok"]
    from runner.ad_video_b1_container import _check_cfr
    mp4 = next((tmp_path / "bad" / "b1c_mp4").glob("*.mp4"))
    assert not _check_cfr(mp4, bad["per_stream"][sids[0]]["n_frames"], 25)["ok"]


def test_b1c_refuses_official_with_wrong_sha(tmp_path):
    from runner.ad_video_b1_container import load_official
    fake = tmp_path / "official.py"
    fake.write_text("def read_frames_batch_b1(ds, requests, origin_us=0):\n    return []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        load_official(fake)


@pytest.mark.skipif(not B1_OFFICIAL, reason="需要维护者冻结的 official.py：设 VOLC_B1_OFFICIAL_PY 指向它（按 SHA256 校验）")
def test_b1c_candidate_runs_frozen_b1_and_matches_oracle_and_b2(e2e, tmp_path):
    """端到端（本地执行器）：原样调用 read_frames_batch_b1，worker 内同一缩放与组装，逐目标 = 独立 oracle = B2。"""
    from runner.ad_video_b1_container import run_b1c_candidate
    from runner.ad_video_gop_dataloader import ExecConfig, build_requests, run_ad_video_gop_dataloader
    frozen = e2e["ingest"]["frozen_output"]
    cfg = ExecConfig(worker_tensor_size="40x24")
    b2 = run_ad_video_gop_dataloader(frozen["frames_uri"], frozen["streams_uri"], tmp_path / "b2", ingest_result=e2e["ingest"],
                                     shape="t10", paths=("b2",), batch_limit=None, exec_config=cfg)["run_result"]
    reqs = build_requests(frozen["frames_uri"], shape="t10")
    rep = run_b1c_candidate(frozen["frames_uri"], frozen["streams_uri"], tmp_path / "b1c", ingest_result=e2e["ingest"],
                            requests=reqs, official_path=B1_OFFICIAL, exec_config=ExecConfig(worker_tensor_size="40x24"),
                            fps=12, warmup=1, compare_results={"b2": b2["lance_outputs"]["ad_video_target_results"]})
    assert rep["formal"] is False and rep["status"] == "ok", rep["results"]
    assert rep["warmup_rounds"] == 1 and {w["round"] for w in rep["timing"]["windows"]} == {0}   # 预热轮不计时
    assert rep["experimental"] is True and rep["formal_blockers"] == ["b1_container_contract_unapproved"]
    assert rep["results"]["ok"] == rep["requests"]["targets"] == rep["results"]["oracle_match"]
    assert rep["compare_routes"]["b2"]["identical"] == rep["requests"]["targets"]
    assert rep["tensor"]["example_batch_shape"][-3:] == [24, 40, 3] and rep["build"]["cfr_contract_ok"]


@pytest.mark.skipif(not B1_OFFICIAL, reason="需要维护者冻结的 official.py：设 VOLC_B1_OFFICIAL_PY")
def test_b1c_flags_wrong_frame_instead_of_accepting_neighbour(e2e, tmp_path, monkeypatch):
    """反向：B1 若返回的不是目标帧（pts 对不上），必须记 b1_wrong_frame，不能把相邻帧当成功。"""
    from runner import ad_video_b1_container as m
    from runner.ad_video_gop_dataloader import ExecConfig, build_requests
    real = m.load_official

    def shifted(path, *args, **kwargs):
        mod = real(path, *args, **kwargs)
        orig = mod.read_frames_batch_b1
        mod.read_frames_batch_b1 = lambda ds, rq, origin_us=0: [
            [(f[0] + 1, f[1], f[2], f[3]) if f is not None else None for f in row] for row in orig(ds, rq, origin_us)]
        return mod
    monkeypatch.setattr(m, "load_official", shifted)
    frozen = e2e["ingest"]["frozen_output"]
    reqs = build_requests(frozen["frames_uri"], shape="t10", batch_limit=1)
    rep = m.run_b1c_candidate(frozen["frames_uri"], frozen["streams_uri"], tmp_path / "w", ingest_result=e2e["ingest"],
                              requests=reqs, official_path=B1_OFFICIAL, exec_config=ExecConfig(worker_tensor_size="40x24"),
                              fps=12)
    assert rep["status"] == "failed" and rep["results"]["failed_by_code"] == {m.FAIL_WRONG_FRAME: len(reqs)}


def test_fresh_b1_accepts_only_its_own_verified_ingest(tmp_path):
    import json
    from runner.ad_video_chain import validate_current_b1_ingest

    manifest = tmp_path / "bag_manifest.json"
    manifest.write_text(json.dumps({"bag_rollup_sha256": "bag", "names_sha256": "scenes"}))
    receipt = {
        "status": "ok", "formal": False, "bag_manifest": str(manifest),
        "scope": {"tier": "s0", "scene_names_sha256": "scenes", "freeze_state": "unfrozen"},
        "bag_verify": {"mode": "sha", "verified": True, "frozen_rollup_sha256": None},
        "fingerprints": {"bag_rollup_sha256": "bag"},
        "gates": {"all_ok": True, "gates": {"conservation": {"failures": 0, "frames": 18}}},
        "frozen_output": {"streams_version": 1},
    }
    validate_current_b1_ingest(receipt, "s0", manifest)
    assert receipt["formal"] is False
    receipt["fingerprints"]["bag_rollup_sha256"] = "other"
    with pytest.raises(ValueError):
        validate_current_b1_ingest(receipt, "s0", manifest)
    receipt["fingerprints"]["bag_rollup_sha256"] = "bag"
    receipt["gates"]["gates"]["conservation"]["failures"] = 1
    with pytest.raises(ValueError):
        validate_current_b1_ingest(receipt, "s0", manifest)
