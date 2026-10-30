"""image 两条 pipeline 的第一版真实产物合同一致性（设计裁定 2026-07-22 裁定②）。

裁定：LAION 增稳定 file_path Lance sink；COCO sink 显式 field=file_path；两条 golden 合同
声明 required_columns=[file_path] + lance_outputs。真实 Lance 回读（schema/行数/样例）由集成运行
执行，本地守住 **task sink 与 golden 合同不漂移**：sink 输出列/路径必须和合同声明一致。

纯 JSON 断言，不 import daft，可 .venv 跑。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_GOLDEN = json.loads((_REPO / "configs" / "golden_acceptance.json").read_text())

_IMAGE_TASKS = ["image_laion_clean_canonical", "image_coco_audit"]


def _task(pid: str) -> dict:
    return json.loads((_REPO / "tasks" / f"{pid}.json").read_text())


def _sink_step(task: dict) -> dict:
    sinks = [s for s in task["pipeline"] if s.get("dj_ops") == "write_lance"]
    assert len(sinks) == 1, f"应恰有 1 个 write_lance sink，实际 {len(sinks)}"
    return sinks[0]


@pytest.mark.parametrize("pid", _IMAGE_TASKS)
def test_sink_field_is_file_path(pid: str):
    params = _sink_step(_task(pid)).get("params") or {}
    assert params.get("field") == "file_path", f"{pid} sink 须显式 field=file_path"


@pytest.mark.parametrize("pid", _IMAGE_TASKS)
def test_golden_requires_file_path_column(pid: str):
    contract = _GOLDEN["pipelines"][pid]
    assert "file_path" in contract.get("required_columns", []), f"{pid} 合同须要求 file_path 列"


@pytest.mark.parametrize("pid", _IMAGE_TASKS)
def test_sink_output_uri_matches_golden_lance_outputs(pid: str):
    # 漂移守卫：task 写到哪个 Lance，golden 就回读哪个，二者路径必须一致。
    sink_uri = (_sink_step(_task(pid)).get("params") or {}).get("output_uri")
    lance_outputs = _GOLDEN["pipelines"][pid].get("lance_outputs", [])
    assert sink_uri in lance_outputs, f"{pid} sink output_uri={sink_uri} 不在 golden lance_outputs={lance_outputs}"


@pytest.mark.parametrize("pid", _IMAGE_TASKS)
def test_no_fabricated_filter_effect(pid: str):
    # 只有 fixture 确实含保留+剔除才声明 has_kept_and_dropped；未经回读确认前保持 none/不声明。
    eff = _GOLDEN["pipelines"][pid].get("expected_filter_effect", "none")
    assert eff in ("none", "has_kept_and_dropped")
    # 第一版尚未回读确认剔除，故不得为 has_kept_and_dropped
    assert eff == "none", f"{pid}：回读确认剔除样本前不得声明 has_kept_and_dropped"
