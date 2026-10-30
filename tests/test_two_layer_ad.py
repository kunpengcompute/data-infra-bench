"""AD 深度 Golden 合同（C3）runner + checker 单测。

合同：configs/golden_acceptance.json。纯逻辑/assemble 不依赖 nuScenes；端到端用
合成对齐记录写真实 Lance 七表 + ad_index，过 check_golden；checker 强制性用手搓 observed 验，
证明门禁真拒违规。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from runner import two_layer_ad as A


def _rec(sd, s, cal, sen, pose, ch="CAM_FRONT", mod="camera"):
    return {"filename": f"samples/{ch}/{sd}.jpg", "sample_data_token": sd, "sample_token": s,
            "calibrated_sensor_token": cal, "sensor_token": sen, "ego_pose_token": pose,
            "channel": ch, "modality": mod, "timestamp": 123, "fileformat": "jpg",
            "calib_translation": [1, 2, 3], "calib_rotation": [1, 0, 0, 0],
            "camera_intrinsic": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "ego_timestamp": 123, "ego_translation": [4, 5, 6], "ego_rotation": [1, 0, 0, 0]}


def _inputs():
    return [
        {"source_id": "f1", "file_path": "/n/samples/CAM_FRONT/sd1.jpg", "exists": True,
         "rec": _rec("sd1", "sampA", "cal1", "sen1", "pose1")},
        {"source_id": "f2", "file_path": "/n/samples/CAM_BACK/sd2.jpg", "exists": True,
         "rec": _rec("sd2", "sampA", "cal2", "sen2", "pose2", ch="CAM_BACK")},  # 同 sampA 不同传感器
        {"source_id": "f3", "file_path": "/n/x.jpg", "exists": True, "rec": None},          # unmatched
        {"source_id": "f4", "file_path": "/n/gone.jpg", "exists": False, "rec": None},      # missing_file
        {"source_id": "f5", "file_path": "/n/samples/CAM_FRONT/sd5.jpg", "exists": True,
         "rec": {**_rec("sd5", "sampB", "cal1", "sen1", "pose5"), "ego_pose_token": None}},  # incomplete
    ]


# ------------------------------- 纯逻辑 -------------------------------
def test_deep_id_deterministic_and_scoped():
    assert A.deep_id("ad-sample-v1", "v1", "tok") == A.deep_id("ad-sample-v1", "v1", "tok")
    assert A.deep_id("ad-sample-v1", "v1", "tok") != A.deep_id("ad-sensor-v1", "v1", "tok")   # namespace
    assert A.deep_id("ad-sample-v1", "v1", "tok") != A.deep_id("ad-sample-v1", "v2", "tok")   # version
    with pytest.raises(ValueError):
        A.deep_id("ad-sample-v1", "v1", "")


def test_classify_input_branches():
    assert A.classify_input(False, None) == ("failure", "file_missing")
    assert A.classify_input(True, None) == ("failure", "metadata_unmatched")
    inc = {"sample_data_token": "x", "sample_token": "s", "calibrated_sensor_token": "c",
           "sensor_token": "se", "ego_pose_token": None}
    assert A.classify_input(True, inc) == ("failure", "metadata_incomplete")
    full = {**inc, "ego_pose_token": "p"}
    assert A.classify_input(True, full) == ("indexed", None)


def test_min_index_status():
    assert A.min_index_status(False, True, "s") == "missing_file"
    assert A.min_index_status(True, True, "s") == "indexed"
    assert A.min_index_status(True, False, None) == "unmatched"


# ------------------------------- assemble 七表 -------------------------------
def test_assemble_seven_tables_and_conservation():
    t = A.assemble_ad_deep(_inputs(), dataset_version="v1.0-mini", metadata_fingerprint="fp")
    assert len(t["media_objects"]) == 5 and len(t["ad_index"]) == 5      # 每输入一条
    assert len(t["ad_sensor_frames"]) == 2                              # f1,f2 indexed
    assert len(t["ad_samples"]) == 1                                    # sampA 去重
    assert len(t["ad_sensors"]) == 2 and len(t["ad_calibrations"]) == 2 and len(t["ad_ego_poses"]) == 2
    assert {f["failure_code"] for f in t["ad_failures"]} == {
        "file_missing", "metadata_unmatched", "metadata_incomplete"}
    # XOR 守恒
    objs = {m["object_id"] for m in t["media_objects"]}
    fr = {f["root_object_id"] for f in t["ad_sensor_frames"]}
    fl = {f["root_object_id"] for f in t["ad_failures"]}
    assert fr.isdisjoint(fl) and (fr | fl) == objs
    # 关系不断链
    sids = {s["sample_id"] for s in t["ad_samples"]}
    senids = {s["sensor_id"] for s in t["ad_sensors"]}
    assert all(f["parent_id"] in sids for f in t["ad_sensor_frames"])
    assert all(f["sensor_id"] in senids for f in t["ad_sensor_frames"])
    assert all(c["parent_id"] in senids for c in t["ad_calibrations"])


def test_assemble_incomplete_writes_no_frame():
    # f5 metadata 不全 → 无 frame（不悬空引用），一条对象级失败
    t = A.assemble_ad_deep(_inputs(), dataset_version="v", metadata_fingerprint="fp")
    f5_obj = A.object_id_from_source("f5", "v")
    assert f5_obj not in {f["root_object_id"] for f in t["ad_sensor_frames"]}
    f5_fail = [f for f in t["ad_failures"] if f["root_object_id"] == f5_obj]
    assert len(f5_fail) == 1 and f5_fail[0]["failure_code"] == "metadata_incomplete"
    assert f5_fail[0]["scope"] == "object"


# ------------------------------- 端到端 golden（真实 Lance）-------------------------------
def _contract():
    g = json.loads((Path(__file__).resolve().parents[1] / "configs" / "golden_acceptance.json").read_text())
    c = dict(g.get("defaults") or {})
    c.update(g["pipelines"]["pipeline_ad_nuscenes_deep"])
    c["pipeline_id"] = "pipeline_ad_nuscenes_deep"
    return c


def test_end_to_end_golden_pass(tmp_path):
    pytest.importorskip("lance")
    from runner.golden_acceptance import check_golden, validate_contract
    from runner.golden_extract import extract_observed

    t = A.assemble_ad_deep(_inputs(), dataset_version="v1.0-mini", metadata_fingerprint="fp")
    tables = ("media_objects", "ad_samples", "ad_sensor_frames", "ad_sensors",
              "ad_calibrations", "ad_ego_poses", "ad_failures", "ad_index")
    uris = {tb: str(tmp_path / f"{tb}.lance") for tb in tables}
    for tb in tables:
        A.write_ad_table(t[tb], uris[tb], tb)

    run_result = {
        "status": "ok", "fingerprints": {"input_fingerprint": "x"},
        "lance_outputs": uris, "primary_output": "ad_index",
        "parent_links": [
            {"name": n, "child": c, "child_key": ck, "parent": p, "parent_key": pk} for n, c, ck, p, pk in [
                ("ad_sensor_frames.parent_id->ad_samples.sample_id", "ad_sensor_frames", "parent_id", "ad_samples", "sample_id"),
                ("ad_sensor_frames.root_object_id->media_objects.object_id", "ad_sensor_frames", "root_object_id", "media_objects", "object_id"),
                ("ad_sensor_frames.sensor_id->ad_sensors.sensor_id", "ad_sensor_frames", "sensor_id", "ad_sensors", "sensor_id"),
                ("ad_sensor_frames.calibration_id->ad_calibrations.calibration_id", "ad_sensor_frames", "calibration_id", "ad_calibrations", "calibration_id"),
                ("ad_sensor_frames.ego_pose_id->ad_ego_poses.ego_pose_id", "ad_sensor_frames", "ego_pose_id", "ad_ego_poses", "ego_pose_id"),
                ("ad_calibrations.parent_id->ad_sensors.sensor_id", "ad_calibrations", "parent_id", "ad_sensors", "sensor_id"),
                ("ad_failures.root_object_id->media_objects.object_id", "ad_failures", "root_object_id", "media_objects", "object_id"),
            ]],
    }
    contract = _contract()
    assert validate_contract(contract) == []
    obs = extract_observed(run_result, contract)
    assert obs["ad_deep"]["readable"]
    assert obs["ad_deep"]["object_frame_xor_failure_ok"]
    assert check_golden(contract, obs) == []            # 全合同门禁通过
    # ad_index 八键三态回归（并列锚）
    idx_statuses = obs["json_columns"]["ad_index_json"]
    assert "index_status" in idx_statuses["enum_values"]


# ------------------------------- checker 强制性 -------------------------------
def _good_ad_deep():
    cols = {
        "objects_columns": ["object_id", "file_path", "dataset_version", "metadata_fingerprint"],
        "samples_columns": ["sample_id", "sample_token", "dataset_version"],
        "frames_columns": ["sensor_frame_id", "parent_id", "root_object_id", "sample_data_token",
                           "sensor_id", "calibration_id", "ego_pose_id", "timestamp", "file_path", "fileformat"],
        "sensors_columns": ["sensor_id", "sensor_token", "channel", "modality"],
        "calibrations_columns": ["calibration_id", "parent_id", "calibrated_sensor_token",
                                 "translation_json", "rotation_json", "camera_intrinsic_json"],
        "ego_poses_columns": ["ego_pose_id", "ego_pose_token", "timestamp", "translation_json", "rotation_json"],
        "failures_columns": ["failure_id", "root_object_id", "scope", "stage", "failure_code", "detail"],
    }
    return {"readable": True, **cols,
            "channel_values": ["CAM_FRONT", "CAM_BACK"], "modality_values": ["camera"],
            "failure_codes": ["file_missing", "metadata_unmatched", "metadata_incomplete"],
            "failure_scopes": ["object"], "object_frame_xor_failure_ok": True,
            "natural_key_unique_ok": True, "json_structure_parse_ok": True}


def test_check_golden_ad_deep_passes_on_good():
    from runner.golden_acceptance import check_golden
    contract = _contract()
    result = {"status": "ok", "output_rows": 5, "lance_readable": True,
              "fingerprints_ok": {"input_fingerprint": True},
              "parent_link_ok": {k: True for k in contract["parent_link_checks"]},
              "json_columns": {"ad_index_json": {"readable": True, "parse_ok": True,
                  "common_keys": contract["json_columns"]["ad_index_json"]["required_keys"],
                  "enum_values": {"index_status": ["indexed", "unmatched", "missing_file"]}}},
              "ad_deep": _good_ad_deep()}
    assert check_golden(contract, result) == []


@pytest.mark.parametrize("mutate,needle", [
    (lambda o: o.__setitem__("object_frame_xor_failure_ok", False), "输入守恒破坏"),
    (lambda o: o.__setitem__("channel_values", ["CAM_FRONT", "BOGUS"]), "channel 非法枚举"),
    (lambda o: o.__setitem__("failure_codes", ["file_missing", "weird"]), "failure_code 非法枚举"),
    (lambda o: o.__setitem__("natural_key_unique_ok", False), "自然键"),
    (lambda o: o.__setitem__("json_structure_parse_ok", False), "无法解析的 JSON 结构列"),
    (lambda o: o.__setitem__("frames_columns", ["sensor_frame_id"]), "ad_sensor_frames 缺列"),
    (lambda o: o.__setitem__("failure_scopes", ["object", "frame"]), "failure.scope 非法枚举"),
])
def test_check_golden_ad_deep_catches_violations(mutate, needle):
    from runner.golden_acceptance import check_golden
    contract = _contract()
    obs = _good_ad_deep()
    mutate(obs)
    result = {"status": "ok", "output_rows": 5, "lance_readable": True,
              "fingerprints_ok": {"input_fingerprint": True},
              "parent_link_ok": {k: True for k in contract["parent_link_checks"]},
              "json_columns": {"ad_index_json": {"readable": True, "parse_ok": True,
                  "common_keys": contract["json_columns"]["ad_index_json"]["required_keys"],
                  "enum_values": {"index_status": ["indexed"]}}},
              "ad_deep": obs}
    errs = check_golden(contract, result)
    assert any(needle in e for e in errs), f"未捕获违规 {needle!r}: {errs}"


def test_check_golden_ad_deep_unreadable_fails():
    from runner.golden_acceptance import check_golden
    contract = _contract()
    result = {"status": "ok", "output_rows": 5, "lance_readable": True,
              "fingerprints_ok": {"input_fingerprint": True},
              "parent_link_ok": {k: True for k in contract["parent_link_checks"]},
              "ad_deep": {"readable": False}}
    assert any("7 表不可回读" in e for e in check_golden(contract, result))
