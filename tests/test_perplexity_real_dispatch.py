"""D2 收口③b·perplexity：filter 策略驱动路由到真实 KenLM 实现（不调用，故不需 data_juicer/模型）。

真 sentencepiece+KenLM 困惑度 + 缺模型 loud fail → 在装有 data-juicer 与 kenlm 模型的环境验证。
本处只验 dispatch：policy 收口后默认路由到 dj_official_perplexity（非 stub），env 可覆盖。
"""
from __future__ import annotations

import pytest

from runner.op_source_policy import find_stub_ops, is_stub_op


def test_perplexity_cleared_from_stub():
    assert is_stub_op("perplexity_filter") is False        # D2 收口回归守卫
    assert find_stub_ops(["perplexity_filter"]) == []


def test_perplexity_routes_to_real_by_policy(monkeypatch):
    registry = pytest.importorskip("registry")
    monkeypatch.delenv("VOLC_REAL_TEXT_OPS", raising=False)
    # 空 params → _bind_params 直接返回底层函数（不包装），可查 __name__；不调用 → 不触发模型加载
    fn = registry.resolve_filter_fn("perplexity_filter", None)
    name = getattr(fn, "__name__", "")
    assert name == "dj_official_perplexity", f"未路由到真实 KenLM 实现: {name}"


def test_perplexity_env_override_forces_stub(monkeypatch):
    registry = pytest.importorskip("registry")
    monkeypatch.setenv("VOLC_REAL_TEXT_OPS", "0")           # smoke 逃生口 → 占位
    fn = registry.resolve_filter_fn("perplexity_filter", {})
    assert getattr(fn, "__name__", "") != "dj_official_perplexity"


def test_all_core_ops_cleared_from_stub():
    # D2 收口完成：全部 core 算子非 stub（含 pdf_ocr，poppler/tesseract 已装）
    stubs = find_stub_ops(["perplexity_filter", "bge_vectorize_mapper", "pdf_parse_mapper",
                           "pdf_table_extract_mapper", "ad_sensor_align_mapper", "ad_index_mapper",
                           "pdf_ocr_mapper"])
    assert stubs == []
