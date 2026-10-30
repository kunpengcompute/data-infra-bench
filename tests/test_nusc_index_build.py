"""nuScenes Lance 索引表构建的记录抽取回归（P-4 AD 反扩展修复·数据侧）。

验证 iter_nusc_index_records 与 build_table 的解析口径：basename join 键 + 对齐字段正确、
逐行不堆 dict。真实全量建表/join A/B 由集成运行验证；本地用合成 metadata 守解析正确性。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ops.ad_ops import iter_nusc_index_records


def _write_min_nusc(root: Path) -> None:
    (root / "sample_data.json").write_text(json.dumps([
        {"filename": "samples/CAM_FRONT/a.jpg", "sample_token": "s1",
         "calibrated_sensor_token": "c1", "ego_pose_token": "e1", "timestamp": 100, "fileformat": "jpg"},
        {"filename": "sweeps/LIDAR_TOP/b.pcd", "sample_token": "s2",
         "calibrated_sensor_token": "c2", "ego_pose_token": "e2", "timestamp": 200, "fileformat": "pcd"},
        {"filename": "", "sample_token": "skip"},  # 无 filename → 跳过
    ]))
    (root / "calibrated_sensor.json").write_text(json.dumps([
        {"token": "c1", "sensor_token": "sen1"}, {"token": "c2", "sensor_token": "sen2"}]))
    (root / "sensor.json").write_text(json.dumps([
        {"token": "sen1", "channel": "CAM_FRONT", "modality": "camera"},
        {"token": "sen2", "channel": "LIDAR_TOP", "modality": "lidar"}]))
    (root / "ego_pose.json").write_text(json.dumps([
        {"token": "e1", "translation": [1.0, 2.0, 3.0], "timestamp": 100},
        {"token": "e2", "translation": [4.0, 5.0, 6.0], "timestamp": 200}]))


def test_iter_records_filename_key_and_fields(tmp_path):
    _write_min_nusc(tmp_path)
    recs = {r["filename"]: r for r in iter_nusc_index_records(str(tmp_path))}
    assert set(recs) == {"samples/CAM_FRONT/a.jpg", "sweeps/LIDAR_TOP/b.pcd"}, \
        "filename(相对路径) 为 join 键；无 filename 行须跳过"
    a = recs["samples/CAM_FRONT/a.jpg"]
    assert a["basename"] == "a.jpg"  # basename 仅参考
    assert a["sample_token"] == "s1" and a["channel"] == "CAM_FRONT" and a["modality"] == "camera"
    assert a["timestamp"] == 100 and a["fileformat"] == "jpg"
    assert json.loads(a["ego_translation_json"]) == [1.0, 2.0, 3.0]


def test_iter_records_empty_when_no_metadata(tmp_path):
    assert list(iter_nusc_index_records(str(tmp_path / "nope"))) == []


def test_build_table_schema_and_rows(tmp_path):
    pytest.importorskip("pyarrow")
    from scripts.data.build_nusc_index_lance import build_table

    _write_min_nusc(tmp_path)
    table, n = build_table(str(tmp_path))
    assert n == 2
    assert table.num_rows == 2
    assert table.column_names == ["filename", "basename", "sample_token", "channel", "modality",
                                  "timestamp", "ego_translation_json", "fileformat",
                                  "sample_data_token", "is_key_frame"]


def test_build_table_raises_on_empty(tmp_path):
    pytest.importorskip("pyarrow")
    from scripts.data.build_nusc_index_lance import build_table

    with pytest.raises(RuntimeError):
        build_table(str(tmp_path / "nope"))


def _write_two(tmp_path, fn1, fn2):
    (tmp_path / "sample_data.json").write_text(json.dumps([
        {"filename": fn1, "sample_token": "s1", "calibrated_sensor_token": "c1", "ego_pose_token": "e1", "timestamp": 1},
        {"filename": fn2, "sample_token": "s2", "calibrated_sensor_token": "c1", "ego_pose_token": "e1", "timestamp": 2}]))
    (tmp_path / "calibrated_sensor.json").write_text(json.dumps([{"token": "c1", "sensor_token": "sen1"}]))
    (tmp_path / "sensor.json").write_text(json.dumps([{"token": "sen1", "channel": "CAM_FRONT", "modality": "camera"}]))
    (tmp_path / "ego_pose.json").write_text(json.dumps([{"token": "e1", "translation": [0, 0, 0], "timestamp": 1}]))


def test_samples_sweeps_same_basename_builds_ok(tmp_path):
    # 全量 nuScenes 实况:samples/ 与 sweeps/ 有同名 basename(实测 10 处)。
    # 用相对路径 filename 作 join 键 → 二者 filename 不同 → 建表**成功**(不再误报冲突)。
    pytest.importorskip("pyarrow")
    from scripts.data.build_nusc_index_lance import build_table

    _write_two(tmp_path, "samples/CAM_FRONT/dup.jpg", "sweeps/CAM_FRONT/dup.jpg")
    table, n = build_table(str(tmp_path))
    assert n == 2 and table.num_rows == 2


def test_build_table_dedups_duplicate_filename(tmp_path):
    # 全量 nuScenes 的 sample_data 有极少数重复 filename 记录(实测 10/2.6M,RADAR)。
    # 建表按 filename 去重(keep-first)→ 保证 join 键唯一(left-join 不放大行数)。
    pytest.importorskip("pyarrow")
    from scripts.data.build_nusc_index_lance import build_table

    _write_two(tmp_path, "samples/CAM_FRONT/x.jpg", "samples/CAM_FRONT/x.jpg")
    table, n = build_table(str(tmp_path))
    assert n == 1, "重复 filename 须去重为 1 行"
    assert table.num_rows == 1
    assert len(set(table.column("filename").to_pylist())) == 1
