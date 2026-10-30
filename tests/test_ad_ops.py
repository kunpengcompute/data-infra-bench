"""P3 AD 真算子:门控路由 + 真实 nuScenes metadata 对齐/索引契约测试。

用合成最小 nuScenes metadata（sample_data/calibrated_sensor/sensor/ego_pose），纯 python，
可本地直接运行，不依赖 daft。
"""
from __future__ import annotations

import json

import pytest


def test_real_ad_ops_routing(monkeypatch):
    registry = pytest.importorskip("registry")  # 缺 cv2 等依赖时跳过

    # D2 收口：ad_* policy=udf → **默认走真实现**（policy-driven，不再需 opt-in env）
    monkeypatch.delenv("VOLC_REAL_AD_OPS", raising=False)
    for op, real_name in [
        ("ad_sensor_align_mapper", "dj_ad_sensor_align_real"),
        ("ad_index_mapper", "dj_ad_index_real"),
    ]:
        assert registry.resolve_mapper_fn(op).__name__ == real_name

    # env=0 强制占位（smoke 逃生口）
    monkeypatch.setenv("VOLC_REAL_AD_OPS", "0")
    assert registry.resolve_mapper_fn("ad_sensor_align_mapper").__name__ != "dj_ad_sensor_align_real"


def _write_mini_nusc(root) -> str:
    meta = root / "v1.0-mini"
    meta.mkdir(parents=True)
    (meta / "sensor.json").write_text(
        json.dumps([{"token": "S1", "channel": "CAM_FRONT", "modality": "camera"}])
    )
    (meta / "calibrated_sensor.json").write_text(
        json.dumps([{"token": "C1", "sensor_token": "S1"}])
    )
    (meta / "ego_pose.json").write_text(
        json.dumps([{"token": "E1", "timestamp": 1533151603512404, "translation": [1.0, 2.0, 3.0]}])
    )
    samples = root / "samples" / "CAM_FRONT"
    samples.mkdir(parents=True)
    fpath = samples / "n008-CAM_FRONT-001.jpg"
    fpath.write_bytes(b"\xff\xd8\xff")
    (meta / "sample_data.json").write_text(
        json.dumps([{
            "token": "SD1", "sample_token": "SAMP1", "calibrated_sensor_token": "C1",
            "ego_pose_token": "E1", "timestamp": 1533151603512404, "fileformat": "jpg",
            "filename": "samples/CAM_FRONT/n008-CAM_FRONT-001.jpg",
        }])
    )
    return str(fpath)


def test_ad_align_index_real(tmp_path, monkeypatch):
    fpath = _write_mini_nusc(tmp_path)
    monkeypatch.setenv("VOLC_NUSC_ROOT", str(tmp_path))

    from ops.ad_ops import dj_ad_sensor_align_real, dj_ad_index_real, _load_nusc_index
    _load_nusc_index.cache_clear()

    rec = json.loads(dj_ad_sensor_align_real(fpath))
    assert rec["sample_token"] == "SAMP1"
    assert rec["channel"] == "CAM_FRONT"
    assert rec["aligned"] is True

    out = json.loads(dj_ad_index_real(json.dumps(rec)))
    assert out["index_status"] == "indexed"
    assert out["file_exists"] is True
    for k in ["sample_token", "channel", "timestamp", "file_path", "index_status"]:
        assert k in out
    blob = json.dumps(out)
    assert "ad_aligned_stub" not in blob and "ad_index_stub" not in blob


def test_ad_empty_metadata_loud_fails(tmp_path, monkeypatch):
    # D2：整表 nuScenes metadata 缺失=配置缺 → loud fail（不再静默 aligned=False）
    monkeypatch.setenv("VOLC_NUSC_ROOT", str(tmp_path))  # 空目录,无 metadata
    from ops.ad_ops import dj_ad_sensor_align_real, _load_nusc_index
    _load_nusc_index.cache_clear()
    with pytest.raises(RuntimeError):
        dj_ad_sensor_align_real("/no/such/file.jpg")
