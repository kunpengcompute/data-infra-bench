"""pipeline_pdf_full_min 深度产物合同（设计 8082981 定稿，取代第一版单 embedding 表）。

合同：configs/golden_acceptance.json（T0+T1）。本文件守 **golden 配置** 不漂移：
5 表结构 + 父链 + 枚举 + 向量维度一致。runner/checker 行为在 tests/test_two_layer_pdf.py。

纯 JSON 断言，可 .venv 跑。
"""
from __future__ import annotations

import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_PID = "pipeline_pdf_full_min"
_TASK = json.loads((_REPO / "tasks" / f"{_PID}.json").read_text())
_GOLDEN = json.loads((_REPO / "configs" / "golden_acceptance.json").read_text())["pipelines"][_PID]

_DIM = 384


def _step(op: str) -> dict:
    steps = [s for s in _TASK["pipeline"] if s.get("dj_ops") == op]
    assert len(steps) == 1, f"应恰有 1 个 {op}，实际 {len(steps)}"
    return steps[0]


def test_bge_emits_real_384_vector():
    p = _step("bge_vectorize_mapper").get("params") or {}
    assert p.get("emit_vector") is True, "须 emit_vector 才产真实向量列(否则是 dim=N 字符串)"
    assert p.get("dim") == _DIM, f"BGE dim 须 {_DIM}"


def test_deep_contract_declares_tables():
    # T0+T1+T2：六张深度表输出名 + 向量列
    for k in ("documents_output", "pages_output", "blocks_output", "tables_output",
              "chunks_output", "failures_output"):
        assert isinstance(_GOLDEN.get(k), str) and _GOLDEN[k], f"深度合同缺输出表名 {k}"
    assert _GOLDEN.get("vector_columns", {}).get("embedding") == _DIM


def test_deep_contract_t2_tables():
    # T2 已启用：pdf_tables 父链 + 必需列 + table_extract_failed 失败码
    assert "pdf_tables.parent_id->pdf_pages.page_id" in _GOLDEN.get("parent_link_checks", [])
    assert set(_GOLDEN.get("required_table_columns", [])) == {
        "table_id", "parent_id", "table_index", "bbox", "n_rows", "n_cols", "cells_json"}
    assert "table_extract_failed" in _GOLDEN.get("allowed_failure_codes", [])


def test_deep_contract_parent_links_and_key():
    assert _GOLDEN.get("parent_key") == "object_id", "父键须稳定 object_id，禁 file_path"
    links = _GOLDEN.get("parent_link_checks", [])
    assert "pdf_pages.parent_id->media_objects.object_id" in links
    assert "pdf_blocks.parent_id->pdf_pages.page_id" in links
    assert "pdf_chunks.parent_id->media_objects.object_id" in links


def test_deep_contract_enums_and_failure_codes():
    assert set(_GOLDEN.get("text_source_enum", [])) == {"text_layer", "ocr", "none"}
    assert set(_GOLDEN.get("ocr_status_enum", [])) == {
        "not_needed", "success", "empty", "unavailable", "render_failed"}
    # 终态失败码（ocr unavailable/render_failed 是观察状态，非终态码）；T2 加 table_extract_failed
    assert set(_GOLDEN.get("allowed_failure_codes", [])) == {
        "file_missing", "pdf_open_failed", "no_text_extractable", "embedding_failed", "table_extract_failed"}
    assert set(_GOLDEN.get("failure_scope_enum", [])) == {"document", "page", "chunk"}


def test_deep_contract_source_provenance_not_char_offset():
    # 溯源用 source_block_ids（合同 §12.2：char_start/end 暂不纳入）
    chunk_cols = set(_GOLDEN.get("required_chunk_columns", []))
    assert "source_block_ids" in chunk_cols
    assert not ({"char_start", "char_end"} & chunk_cols), "第一版深度合同不纳入 char offset"
