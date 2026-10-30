"""AD 样本索引第一版真实产物合同（设计裁定 2026-07-22 裁定②）。

覆盖三层，全部本地纯 Python（不 import daft）：
1. 算子回归：dj_ad_index_real 三种 index_status(indexed/unmatched/missing_file) + 稳定全键；
2. 合同一致性：task sink field=ad_index_json ↔ golden required_columns/lance_outputs；
3. checker 扩展：check_golden 能抓 JSON 列缺必需键 / 非法枚举，合法产物放行。

真实 Lance 回读（解析真实产物列内 JSON）由集成运行验证。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from ops.ad_ops import AD_INDEX_REQUIRED_KEYS, AD_INDEX_STATUS_ENUM, dj_ad_index_real
from runner.golden_acceptance import check_golden, validate_contract

_REPO = Path(__file__).resolve().parents[1]
_PID = "pipeline_ad_nuscenes_min"
_TASK = json.loads((_REPO / "tasks" / f"{_PID}.json").read_text())
_GOLDEN = json.loads((_REPO / "configs" / "golden_acceptance.json").read_text())["pipelines"][_PID]
_REQ_KEYS = _GOLDEN["json_columns"]["ad_index_json"]["required_keys"]


def _index(payload: dict) -> dict:
    return json.loads(dj_ad_index_real(json.dumps(payload)))


# ---- 1. 算子回归：三种 index_status ----

def test_status_indexed():
    with tempfile.NamedTemporaryFile() as f:
        rec = _index({"file_path": f.name, "sample_token": "t", "channel": "CAM",
                      "modality": "camera", "timestamp": 1, "aligned": True})
    assert rec["index_status"] == "indexed"
    assert rec["file_exists"] is True


def test_status_unmatched_and_fills_missing_modality():
    # 对齐未命中的 payload 本身缺 modality 键 → 算子须补 None（稳定 schema）
    with tempfile.NamedTemporaryFile() as f:
        rec = _index({"file_path": f.name, "sample_token": None, "channel": None,
                      "timestamp": None, "aligned": False})
    assert rec["index_status"] == "unmatched"
    assert "modality" in rec and rec["modality"] is None


def test_status_missing_file():
    rec = _index({"file_path": "/definitely/no/such/ad_file.bin", "sample_token": "t",
                  "channel": "CAM", "modality": "camera", "timestamp": 1, "aligned": True})
    assert rec["index_status"] == "missing_file"


def test_all_required_keys_present_every_status():
    with tempfile.NamedTemporaryFile() as f:
        cases = [
            {"file_path": f.name, "sample_token": "t", "channel": "C", "modality": "camera",
             "timestamp": 1, "aligned": True},                                  # indexed
            {"file_path": f.name, "sample_token": None, "aligned": False},      # unmatched(缺多键)
            {"file_path": "/no/such/x", "sample_token": "t", "aligned": True},  # missing_file
        ]
        for payload in cases:
            rec = _index(payload)
            for k in AD_INDEX_REQUIRED_KEYS:
                assert k in rec, f"{rec.get('index_status')} 缺键 {k}"
            assert rec["index_status"] in AD_INDEX_STATUS_ENUM


# ---- 2. 合同一致性 ----

def test_sink_named_ad_index_json_and_matches_golden():
    sinks = [s for s in _TASK["pipeline"] if s.get("dj_ops") == "write_lance"]
    assert len(sinks) == 1
    params = sinks[0].get("params") or {}
    assert params.get("field") == "ad_index_json"
    assert "ad_index_json" in _GOLDEN.get("required_columns", [])
    assert params.get("output_uri") in _GOLDEN.get("lance_outputs", [])


def test_golden_contract_wellformed():
    contract = {"pipeline_id": _PID, **_GOLDEN}
    assert validate_contract(contract) == []


# ---- 3. checker 扩展：JSON 列必需键 + 枚举 ----

def _observed(common_keys, enum_values):
    return {
        "status": "ok", "output_rows": 2, "lance_readable": True,
        "columns": {"ad_index_json": "string"},
        "json_columns": {"ad_index_json": {
            "readable": True, "parse_ok": True,
            "common_keys": common_keys, "enum_values": {"index_status": enum_values},
        }},
    }


def test_checker_flags_missing_required_key():
    contract = {"pipeline_id": _PID, **_GOLDEN}
    errs = check_golden(contract, _observed(["file_path", "index_status"], ["indexed"]))
    assert any("缺必需键" in e for e in errs), errs


def test_checker_flags_illegal_enum():
    contract = {"pipeline_id": _PID, **_GOLDEN}
    errs = check_golden(contract, _observed(_REQ_KEYS, ["indexed", "BOGUS"]))
    assert any("非法枚举" in e for e in errs), errs


def test_checker_passes_valid_json_column():
    contract = {"pipeline_id": _PID, **_GOLDEN}
    errs = check_golden(contract, _observed(_REQ_KEYS, list(AD_INDEX_STATUS_ENUM)))
    assert errs == [], errs


def test_checker_flags_unreadable_json_column():
    contract = {"pipeline_id": _PID, **_GOLDEN}
    observed = {"status": "ok", "output_rows": 2, "lance_readable": True,
                "columns": {"ad_index_json": "string"},
                "json_columns": {"ad_index_json": {"readable": False}}}
    errs = check_golden(contract, observed)
    assert any("不可回读" in e for e in errs), errs
