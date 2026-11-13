"""联合产线 pipeline_ad_hardcase_video（S1 hc_events → S2 冻结请求 → S3 视频取帧 → 跨路线对拍）单测。

登记与门禁逻辑用纯数据测；端到端用合成 nuScenes（3 个 sample）+ 真 x265 码流 + 真 dataloader（B1/B2/SEQ，native）。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PID = "pipeline_ad_hardcase_video"


# ---------------------------------------------------------------- 登记
def test_task_registered_as_deep_extension_with_golden_contract():
    from runner.golden_acceptance import validate_contract
    from runner.op_source_policy import OP_SOURCE_POLICY, find_stub_ops

    task = json.loads((ROOT / "tasks" / f"{PID}.json").read_text(encoding="utf-8"))
    assert task["task_id"] == f"{PID}@v1"
    assert task["display_name"] == "AD 难例挖掘与视频按需取帧联合产线"
    cls = json.loads((ROOT / "configs/pipeline_classification.json").read_text(encoding="utf-8"))
    assert PID in cls["deep_extension"]
    assert all(PID not in cls[k] for k in ("core_business", "framework_parity", "engine_best"))
    ops = [s["dj_ops"] for s in task["pipeline"]]
    assert sorted(set(ops) - set(OP_SOURCE_POLICY)) == [] and find_stub_ops(ops) == []
    assert "camera_frame_thumbnail" not in ops          # J 阶段在联合产线关闭
    golden = json.loads((ROOT / "configs/golden_acceptance.json").read_text(encoding="utf-8"))
    contract = {**golden["defaults"], **golden["pipelines"][PID], "pipeline_id": PID}
    assert validate_contract(contract) == []
    assert set(contract["hardcase_video_required_paths"]) == {"b1", "b2", "e", "seq"}
    assert set(contract["hardcase_video_required_runners"]) == {"native", "ray"}


def test_contract_rejects_empty_route_lists():
    from runner.golden_acceptance import validate_contract
    errs = validate_contract({"pipeline_id": PID, "hardcase_video_output": "m",
                              "hardcase_video_required_gates": ["x"], "hardcase_video_required_paths": [],
                              "hardcase_video_required_runners": ["native"]})
    assert any("hardcase_video_required_paths" in e for e in errs)


# ---------------------------------------------------------------- S2 门禁（纯数据）
CAMS2 = ["CAM_FRONT", "CAM_BACK"]


def _req(batch, token, targets):
    return [{"batch_id": batch, "slot": i, "shape": "r1", "requested_sample_token": token, "history_index": h,
             "camera_id": cam, "target_stream_id": sid, "target_frame_seq_id": seq}
            for i, (h, cam, sid, seq) in enumerate(targets)]


def _targets(base):
    return [(h, cam, f"c/{cam}", base - 6 * h) for h in range(3) for cam in CAMS2]


def test_request_gates_pass_and_each_violation_fails():
    from runner.ad_hardcase_video import request_gates
    exp = {"t2": _targets(12), "t3": _targets(18)}
    good = _req("r1-000000", "t2", exp["t2"]) + _req("r1-000001", "t3", exp["t3"])
    tokens = ["t0", "t2", "t3"]
    ok = request_gates(good, tokens, exp, {"t0": "missing_history"}, CAMS2)
    assert ok["all_ok"], ok

    dup = good + _req("r1-000002", "t2", exp["t2"])                    # 同一 token 两批
    assert not request_gates(dup, tokens, exp, {"t0": "missing_history"}, CAMS2)["gates"]["one_token_per_batch"]
    swapped = _req("r1-000000", "t2", [exp["t2"][1], exp["t2"][0]] + exp["t2"][2:])   # 相机顺序错
    g = request_gates(swapped + _req("r1-000001", "t3", exp["t3"]), tokens, exp, {"t0": "missing_history"}, CAMS2)
    assert not g["gates"]["r1_shape"] and not g["gates"]["requests_match_independent"]
    wrong = [dict(r) for r in good]
    wrong[3]["target_frame_seq_id"] += 1                              # 目标帧与独立重算不同
    assert not request_gates(wrong, tokens, exp, {"t0": "missing_history"}, CAMS2)["gates"]["requests_match_independent"]
    silent = request_gates(good, tokens, exp, {}, CAMS2)                # t0 没进清单也没说明原因
    assert not silent["gates"]["token_coverage_explained"]


# ---------------------------------------------------------------- 端到端（合成 3 个 sample）
@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    tvi = pytest.importorskip("test_ad_video_ingest")
    if not tvi._have_x265():
        pytest.skip("需要 ffmpeg + libx265")
    from scripts.data.build_nusc_h265_rosbag import build

    base = tmp_path_factory.mktemp("hcv")
    root = base / "nusc"
    saved = tvi.N_FRAMES
    tvi.N_FRAMES = 18                     # 3 个 sample：只有 s2 有完整 2 帧历史
    try:
        tvi._write_nusc(root)
    finally:
        tvi.N_FRAMES = saved
    tables = tvi._tables(base, root)
    man = build(tables, root, "t1", base / "bags", workers=2, tiers_cfg=tvi._tiers_cfg(base / "tiers0.json"))
    cfg = tvi._tiers_cfg(base / "tiers.json", rollup=man["bag_rollup_sha256"])
    from runner.ad_video_gop_dataloader import freeze_input
    from runner.ad_video_rosbag_ingest import run_ad_video_ingest
    ingest = run_ad_video_ingest(str(tables), str(base / "bags"), str(base / "ingest"), tier="t1",
                                 tiers_config=cfg)["run_result"]
    assert ingest["formal"], ingest["gates"]
    fo = dict(ingest["frozen_output"])
    fo.update(freeze_input(fo["frames_uri"], fo["streams_uri"]))
    ingest = {**ingest, "frozen_output": fo}

    import lance
    import pyarrow as pa
    events = base / "s1" / "hc_events.lance"     # S1 替身：三个事件、两个落在同一 sample，s0 无历史
    lance.write_dataset(pa.table({"sample_token": ["s2", "s2", "s0"], "ann_token": ["a1", "a2", "a3"]}), str(events))
    manifest = json.loads((tables / "_manifest.json").read_text(encoding="utf-8"))
    hc = {"pipeline_ad_hardcase_nuscenes": {
        "status": "ok", "lance_outputs": {"hc_events": str(events)},
        "fingerprints": {"input_fingerprint": "s1fp", "metadata_fingerprint": manifest["fingerprint"],
                         "sensor_manifest_fingerprint": "sm"},
        "scope": {"frozen": True, "tier": "t1", "scene_names_sha256": ingest["scope"]["scene_names_sha256"]},
        "sensor_manifest": {"formal": True, "verified": True, "n_missing": 0},
        "model_chain": True, "image_scope": "none", "stages_run": ["a_read", "i_query"]}}
    return {"base": base, "tables": tables, "ingest": ingest, "hc": hc}


@pytest.fixture(scope="module")
def frozen(e2e):
    from runner.ad_hardcase_video import freeze_hardcase_video_requests
    out = e2e["base"] / "s2"
    freeze = freeze_hardcase_video_requests(e2e["hc"], e2e["ingest"], e2e["tables"], out, cameras=CAMS2)
    return {"out": out, "freeze": freeze}


def test_s2_dedups_tokens_and_matches_independent_prev_chain(frozen):
    fz = frozen["freeze"]
    assert fz["gates"]["all_ok"], fz["gates"]
    assert fz["s1"]["n_events"] == 3 and fz["s1"]["n_tokens"] == 2
    assert fz["n_batches"] == 1 and fz["n_targets"] == 3 * len(CAMS2)
    assert fz["token_coverage"]["dropped"] == ["s0"]
    assert fz["gates"]["details"]["dropped"] == {"s0": "missing_history"}
    rows = [json.loads(x) for x in (frozen["out"] / fz["request_file"]).read_text().splitlines()]
    assert [(r["history_index"], r["camera_id"]) for r in rows] == [(h, c) for h in range(3) for c in CAMS2]
    assert {r["requested_sample_token"] for r in rows} == {"s2"}


def test_s2_rejects_j_enabled_and_mismatched_metadata(e2e, tmp_path):
    from runner.ad_hardcase_video import freeze_hardcase_video_requests
    hc = json.loads(json.dumps(e2e["hc"]))
    hc["pipeline_ad_hardcase_nuscenes"]["image_scope"] = "keyframes"
    hc["pipeline_ad_hardcase_nuscenes"]["fingerprints"]["metadata_fingerprint"] = "other"
    g = freeze_hardcase_video_requests(hc, e2e["ingest"], e2e["tables"], tmp_path, cameras=CAMS2)["gates"]
    assert not g["all_ok"] and not g["gates"]["s1_j_disabled"] and not g["gates"]["same_metadata"]


def test_frozen_request_file_tamper_is_refused(frozen, tmp_path):
    from runner.ad_hardcase_video import load_frozen_requests
    shutil.copy(frozen["out"] / frozen["freeze"]["request_file"], tmp_path / frozen["freeze"]["request_file"])
    p = tmp_path / frozen["freeze"]["request_file"]
    p.write_text(p.read_text().replace('"slot": 0', '"slot": 9', 1))
    with pytest.raises(ValueError, match="rollup"):
        load_frozen_requests(frozen["freeze"], tmp_path)


@pytest.fixture(scope="module")
def s3(e2e, frozen):
    from runner.ad_hardcase_video import load_frozen_requests
    from runner.ad_video_gop_dataloader import run_ad_video_gop_dataloader
    fo = e2e["ingest"]["frozen_output"]
    out = e2e["base"] / "s3_native"
    m = run_ad_video_gop_dataloader(fo["frames_uri"], fo["streams_uri"], out, ingest_result=e2e["ingest"],
                                    paths=("b1", "b2", "seq"),
                                    request_rows=load_frozen_requests(frozen["freeze"], frozen["out"]))
    return m["run_result"]


S1_GATES = {"s2_same_source", "s1_a_to_i_golden", "s1_j_off", "s1_devkit_oracle", "s1_oracle_same_run",
            "s1_events_match_freeze"}


def _s3_ok(gates):
    """S1 用的是替身（没有 A–I 产出表），S1 A–I golden 必然不过；S3 与对拍层的门禁必须全过。"""
    return all(v for k, v in gates["gates"].items() if k not in S1_GATES)


@pytest.fixture(scope="module")
def oracle_report(e2e):
    """devkit oracle 报告替身：s1_run 指向同一次 S1。"""
    from runner.ad_hardcase_video import hc_event_tokens
    hc = e2e["hc"]["pipeline_ad_hardcase_nuscenes"]
    ev = hc_event_tokens(hc["lance_outputs"]["hc_events"])
    return {"tier": "t1", "passed": True, "checks": {"b_index": {"checked": 3, "mismatches": 0, "passed": True}},
            "s1_run": {"hc_events_uri": hc["lance_outputs"]["hc_events"], "input_fingerprint": "s1fp",
                       "hc_events_identity_sha256": ev["events_identity_sha256"], "image_scope": "none"}}


def _check(frozen, runs, **kw):
    import lance
    from runner.ad_hardcase_video import cross_route_check
    kw.setdefault("require_paths", ("b1", "b2", "seq"))
    kw.setdefault("require_runners", ("native",))
    kw.setdefault("b_lance_version", lance.__version__)
    return cross_route_check(frozen["freeze"], frozen["out"], runs, **kw)


def test_s1_j_off_contract_is_derived_without_touching_original():
    from runner.ad_hardcase_video import s1_contract_j_off
    golden = json.loads((ROOT / "configs/golden_acceptance.json").read_text(encoding="utf-8"))
    orig = golden["pipelines"]["pipeline_ad_hardcase_nuscenes"]
    assert orig["require_camera_frames"] is True and "j_camera" in orig["required_stages"]   # 原合同不变
    c = s1_contract_j_off(golden)
    assert set(orig["required_stages"]) - set(c["required_stages"]) == {"j_camera"}
    assert set(orig["hardcase_required_columns"]) - set(c["hardcase_required_columns"]) == {"hc_camera_frames"}
    assert "require_camera_frames" not in c and "camera_frames_output" not in c
    assert "camera_sweep_manifest_fingerprint" not in c["required_fingerprints"]
    assert "require_formal_camera_sweep_freeze" not in c
    # A–I 的其余要求原样保留
    assert c["require_model_chain"] and c["require_formal_sensor_freeze"] and c["hardcase_output"]


def test_s1_gates_bind_devkit_report_and_events_to_freeze(e2e, frozen, oracle_report):
    from runner.ad_hardcase_video import s1_gates
    g = s1_gates(e2e["hc"], oracle_report, frozen["freeze"])["gates"]
    assert g["s2_same_source"] and g["s1_j_off"] and g["s1_devkit_oracle"]
    assert g["s1_oracle_same_run"] and g["s1_events_match_freeze"]
    assert not g["s1_a_to_i_golden"]                       # 替身 S1 没有 A–I 产出表
    other = json.loads(json.dumps(oracle_report))
    other["s1_run"]["hc_events_identity_sha256"] = "0" * 64   # 报告核的不是这一次 S1
    assert not s1_gates(e2e["hc"], other, frozen["freeze"])["gates"]["s1_oracle_same_run"]
    failed = json.loads(json.dumps(oracle_report))
    failed["checks"]["b_index"].update(passed=False, mismatches=1)
    assert not s1_gates(e2e["hc"], failed, frozen["freeze"])["gates"]["s1_devkit_oracle"]
    hc = json.loads(json.dumps(e2e["hc"]))
    hc["pipeline_ad_hardcase_nuscenes"]["image_scope"] = "keyframes"
    hc["pipeline_ad_hardcase_nuscenes"]["fingerprints"]["input_fingerprint"] = "another-s1"
    g2 = s1_gates(hc, oracle_report, frozen["freeze"])["gates"]
    assert not g2["s1_j_off"] and not g2["s1_events_match_freeze"] and not g2["s1_oracle_same_run"]
    missing = s1_gates(None, None, frozen["freeze"])["gates"]
    assert not any(v for k, v in missing.items() if k != "s2_same_source")


@pytest.fixture(scope="module")
def joint(e2e, frozen, s3, oracle_report):
    """联合 run_result + 落盘证据（golden 按记录重新对拍）。"""
    base = e2e["base"]
    r = _check(frozen, [("b_native", s3)], hardcase_result=e2e["hc"], s1_oracle_report=oracle_report,
               out_dir=base / "cmp")
    (base / "b_native.json").write_text(json.dumps({"pipeline_ad_video_gop_dataloader": s3}, default=str))
    (base / "s1_result.json").write_text(json.dumps(e2e["hc"]))
    (base / "s1_oracle.json").write_text(json.dumps(oracle_report))
    r["request_freeze"]["freeze_json"] = str(frozen["out"] / "ad_hcv_request_freeze.json")
    r["runs"][0]["result_json"] = str(base / "b_native.json")
    r["s1"].update({"result_json": str(base / "s1_result.json"), "oracle_report_json": str(base / "s1_oracle.json")})
    return r


def _contract(**over):
    import lance
    golden = json.loads((ROOT / "configs/golden_acceptance.json").read_text(encoding="utf-8"))
    return {**golden["defaults"], **golden["pipelines"][PID], "pipeline_id": PID,
            "hardcase_video_required_paths": ["b1", "b2", "seq"], "hardcase_video_required_runners": ["native"],
            "hardcase_video_b_lance_version": lance.__version__, **over}


def _golden(run_result, contract):
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    return check_golden(contract, extract_observed(run_result, contract, root="/"))


def test_cross_route_all_routes_match_oracle_and_golden(frozen, joint):
    assert _s3_ok(joint["gates"]), joint["gates"]
    assert joint["cross_route"]["targets_identical"] == joint["cross_route"]["targets_compared"] == 3 * 6
    assert joint["fingerprints"]["request_rollup_sha256"] == frozen["freeze"]["request_rollup_sha256"]
    assert not joint["formal"]                              # S1 A–I 不过 → 联合结果不是正式结果
    # golden 只剩 S1 替身没有 A–I 产出表这一项
    assert _golden(joint, _contract()) == [f"[{PID}] 联合门禁 s1_a_to_i_golden 不过"]
    # 正式合同要求的 E / Ray 没跑 → golden 不过
    errs = _golden(joint, _contract(hardcase_video_required_paths=["b1", "b2", "e", "seq"],
                                    hardcase_video_required_runners=["native", "ray"]))
    assert any("required_routes_present" in e for e in errs) and any("缺路线" in e for e in errs), errs


def test_golden_binds_stored_matrix_to_recomputed_rows(joint, tmp_path):
    """把 matrix 某行的 rgb_sha256 与 oracle_rgb_sha256 同时改成同一个错值、删掉一行、或只改 camera_id /
    frame_seq_id：同行相等仍成立，但与本次独立重算逐键全列不符，golden 必须报错。"""
    import lance
    import pyarrow as pa
    src = joint["lance_outputs"]["ad_hcv_target_matrix"]
    ds = lance.dataset(src, version=joint["lance_output_versions"]["ad_hcv_target_matrix"])
    rows = ds.to_table().to_pylist()

    def tampered(name, new_rows):
        uri = tmp_path / f"{name}.lance"
        lance.write_dataset(pa.Table.from_pylist(new_rows, schema=ds.schema), str(uri))
        r = json.loads(json.dumps(joint, default=str))
        r["lance_outputs"]["ad_hcv_target_matrix"] = str(uri)
        r["lance_output_versions"]["ad_hcv_target_matrix"] = lance.dataset(str(uri)).version
        return _golden(r, _contract())

    both = [dict(x) for x in rows]
    both[4]["rgb_sha256"] = both[4]["oracle_rgb_sha256"] = "f" * 64
    errs = tampered("both_sha", both)
    assert any("逐键" in e for e in errs), errs
    assert all("matrix 表逐目标与 oracle 不一致" not in e for e in errs)   # 同行相等检查本身拦不住，靠逐键绑定
    errs = tampered("dropped_row", rows[1:])
    assert any("逐键" in e for e in errs), errs
    # 只改目标身份列（状态与 sha 都不动）：同样必须与重算结果不符
    for col, value in (("camera_id", "CAM_NOT_THIS"), ("frame_seq_id", 9999)):
        ident = [dict(x) for x in rows]
        ident[2][col] = value
        errs = tampered(f"ident_{col}", ident)
        assert any("逐键" in e for e in errs), (col, errs)
    assert all("逐键" not in e for e in _golden(joint, _contract()))         # 未篡改时这一项通过


def test_golden_reads_matrix_columns_at_recorded_version(joint, tmp_path):
    """matrix 表之后被追加了一个缺列的新版本：golden 仍按 run_result 记录的版本核对行与列。"""
    import lance
    import pyarrow as pa
    src = Path(joint["lance_outputs"]["ad_hcv_target_matrix"])
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    r = json.loads(json.dumps(joint, default=str))
    r["lance_outputs"]["ad_hcv_target_matrix"] = str(dst)
    lance.write_dataset(pa.table({"run_label": ["x"]}), str(dst), mode="overwrite")   # 新的最新版本，只剩一列
    assert lance.dataset(str(dst)).version > r["lance_output_versions"]["ad_hcv_target_matrix"]
    errs = _golden(r, _contract())
    assert all("缺列" not in e and "逐键" not in e for e in errs), errs
    assert errs == [f"[{PID}] 联合门禁 s1_a_to_i_golden 不过"]


def test_cross_route_fails_on_missing_route_and_tampered_target(e2e, frozen, s3, tmp_path):
    import lance
    r = _check(frozen, [("b_native", s3)], require_paths=("b1", "b2", "e", "seq"))
    assert not r["gates"]["gates"]["required_routes_present"] and ("native", "e") in \
        [tuple(x) for x in r["gates"]["details"]["missing_routes"]]
    # 改一个目标的 RGB sha：逐目标对拍与路线两两比较都必须报错
    src = s3["lance_outputs"]["ad_video_target_results"]
    rows = lance.dataset(src).to_table().to_pylist()
    victim = next(i for i, x in enumerate(rows) if x["path"] == "b2")
    rows[victim]["rgb_sha256"] = "0" * 64
    import pyarrow as pa
    bad_uri = tmp_path / "bad_results.lance"
    lance.write_dataset(pa.Table.from_pylist(rows, schema=lance.dataset(src).schema), str(bad_uri))
    bad = json.loads(json.dumps(s3, default=str))
    bad["lance_outputs"]["ad_video_target_results"] = str(bad_uri)
    bad["lance_output_versions"]["ad_video_target_results"] = None
    g = _check(frozen, [("b_native", bad)])["gates"]
    assert not g["gates"]["targets_match_oracle_all_routes"] and not g["gates"]["routes_identical"]
    assert g["details"]["differences"][0][1] == "b2"


def test_cross_route_rejects_other_request_list_and_wrong_lance(frozen, s3):
    other = json.loads(json.dumps(s3, default=str))
    other["request_rollup_sha256"] = "x" * 64
    g = _check(frozen, [("b_native", other)])["gates"]["gates"]
    assert not g["runs_same_requests"]
    g = _check(frozen, [("b_native", s3)], b_lance_version="0.0.0-not-this")["gates"]["gates"]
    assert not g["b_routes_open_source_lance"]
    twice = _check(frozen, [("a", s3), ("b", s3)])["gates"]["gates"]
    assert not twice["routes_unique"]
