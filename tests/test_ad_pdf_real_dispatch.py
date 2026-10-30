"""D2 收口②·AD 真实算子 + PDF/AD 策略驱动 dispatch（纯 CPU，不依赖 daft/pdfplumber/nuScenes 真数据）。

- AD：合成 nuScenes metadata（tmpdir）验真实对齐/索引；缺 metadata loud fail（不静默 aligned=False）。
- dispatch：真实算子生效跟随 op_source_policy（非 stub→真），env 可覆盖；pdf_ocr/table 仍 stub。
真 pdfplumber 抽正文 + Lance 由集成运行验证。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ops.ad_ops import _load_nusc_index, dj_ad_index_real, dj_ad_sensor_align_real


def _make_nusc(tmp: Path) -> Path:
    meta = tmp / "raw" / "extracted" / "nuscenes" / "v1.0-mini"
    meta.mkdir(parents=True)
    (meta / "sample_data.json").write_text(json.dumps([
        {"filename": "samples/CAM_FRONT/x.jpg", "sample_token": "S1",
         "calibrated_sensor_token": "C1", "ego_pose_token": "E1", "timestamp": 1000, "fileformat": "jpg"},
    ]))
    (meta / "calibrated_sensor.json").write_text(json.dumps([{"token": "C1", "sensor_token": "SEN1"}]))
    (meta / "sensor.json").write_text(json.dumps([{"token": "SEN1", "channel": "CAM_FRONT", "modality": "camera"}]))
    (meta / "ego_pose.json").write_text(json.dumps([{"token": "E1", "timestamp": 1000, "translation": [1, 2, 3]}]))
    return tmp


def test_ad_align_real_matches_metadata(tmp_path):
    root = str(_make_nusc(tmp_path))
    _load_nusc_index.cache_clear()
    # 真实存在的 sensor 文件（basename 须匹配索引键 x.jpg）
    f = tmp_path / "x.jpg"
    f.write_bytes(b"\xff\xd8\xff")
    aligned = json.loads(dj_ad_sensor_align_real(str(f), nusc_root=root))
    assert aligned["aligned"] is True
    assert aligned["sample_token"] == "S1"
    assert aligned["channel"] == "CAM_FRONT"
    indexed = json.loads(dj_ad_index_real(json.dumps(aligned)))
    assert indexed["file_exists"] is True
    assert indexed["index_status"] == "indexed"


def test_ad_missing_metadata_loud_fails(tmp_path):
    _load_nusc_index.cache_clear()
    with pytest.raises(RuntimeError):
        dj_ad_sensor_align_real("x.jpg", nusc_root=str(tmp_path / "no_nusc_here"))


def test_ad_unmatched_file_marked_not_indexed(tmp_path):
    root = str(_make_nusc(tmp_path))
    _load_nusc_index.cache_clear()
    aligned = json.loads(dj_ad_sensor_align_real("/de/not_in_index.jpg", nusc_root=root))
    assert aligned["aligned"] is False   # 非空索引里找不到该文件 = 合法 unmatched（非 loud fail）
    indexed = json.loads(dj_ad_index_real(json.dumps(aligned)))
    assert indexed["index_status"] in ("missing_file", "unmatched")


class TestDispatch:
    """策略驱动：真实算子生效跟随 op_source_policy，env 覆盖。"""

    def test_policy_driven_active(self, monkeypatch):
        from registry import _real_op_active
        monkeypatch.delenv("VOLC_REAL_AD_OPS", raising=False)
        monkeypatch.delenv("VOLC_REAL_PDF_OPS", raising=False)
        assert _real_op_active("ad_sensor_align_mapper", "VOLC_REAL_AD_OPS") is True   # policy udf
        assert _real_op_active("pdf_parse_mapper", "VOLC_REAL_PDF_OPS") is True         # policy udf(收口)
        assert _real_op_active("pdf_ocr_mapper", "VOLC_REAL_PDF_OPS") is True           # policy udf(已收口)
        assert _real_op_active("image_aesthetics_filter", "VOLC_REAL_IMAGE_OPS") is False  # GPU stub(engine_best,非 core)

    def test_env_override(self, monkeypatch):
        from registry import _real_op_active
        monkeypatch.setenv("VOLC_REAL_AD_OPS", "0")
        assert _real_op_active("ad_sensor_align_mapper", "VOLC_REAL_AD_OPS") is False   # 强制占位
        monkeypatch.setenv("VOLC_REAL_PDF_OPS", "1")
        assert _real_op_active("pdf_ocr_mapper", "VOLC_REAL_PDF_OPS") is True            # 强制真


def test_all_pdf_ad_ops_cleared_from_stub():
    from runner.op_source_policy import find_stub_ops
    stubs = find_stub_ops(["ad_sensor_align_mapper", "ad_index_mapper", "pdf_parse_mapper",
                           "pdf_ocr_mapper", "pdf_table_extract_mapper"])
    assert stubs == []  # AD + PDF(parse/ocr/table) 全收口


def test_pdf_ops_route_real_by_policy(monkeypatch):
    from registry import _real_op_active
    monkeypatch.delenv("VOLC_REAL_PDF_OPS", raising=False)
    assert _real_op_active("pdf_table_extract_mapper", "VOLC_REAL_PDF_OPS") is True   # policy udf(收口)
    assert _real_op_active("pdf_ocr_mapper", "VOLC_REAL_PDF_OPS") is True             # policy udf(已收口)
