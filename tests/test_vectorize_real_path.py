"""D2 收口·bge_vectorize 真实路径纯单测（不依赖 sentence-transformers/daft）。

用空串短路（`dj_bge_vectorize_vec` 空串前于 model 载入返回定长零向量）验证：
emit_vector 的文本向量恒走**真实现**（非 sha256 stub），且维度契约=声明 dim。
真 model.encode 384 维 + Lance fixed_size_list 在完整环境验证（见 test_pipeline_builder_policy）。
"""
from __future__ import annotations

import pytest

from ops.vectorize_ops import (
    DEFAULT_BGE_DIM,
    _REAL_TEXT_VECTOR_OPS,
    _stub_vector,
    dj_bge_vectorize_vec,
    resolve_vector_fn,
)


def test_bge_empty_string_zero_vector_of_declared_dim():
    # 空串短路，不载模型 → 定长零向量（与非空同 dim，防 Lance 维度漂移）
    assert dj_bge_vectorize_vec("", dim=384) == [0.0] * 384
    assert dj_bge_vectorize_vec("", dim=16) == [0.0] * 16


def test_resolve_bge_is_real_not_stub():
    fn = resolve_vector_fn("bge_vectorize_mapper", {"dim": 384})
    # 真实现空串=全零；stub 空串=sha256 非零 → 用全零区分，证明走了真路径
    out = fn("")
    assert out == [0.0] * 384
    assert out != _stub_vector("", 384)


def test_default_dim_is_model_dim():
    assert DEFAULT_BGE_DIM == 384
    assert "bge_vectorize_mapper" in _REAL_TEXT_VECTOR_OPS
    assert "vectorize_mapper" in _REAL_TEXT_VECTOR_OPS


def test_non_text_vector_op_stays_placeholder():
    # image_clip（GPU、engine_best、非 core）仍走占位向量（非零）——不误接文本模型
    fn = resolve_vector_fn("image_clip_vectorize_mapper", {"dim": 16})
    assert fn("") == _stub_vector("", 16)


def test_dim_mismatch_would_loud_fail(monkeypatch):
    # 模型输出维度 != 声明 dim → loud fail（强制 sink.vector_dim 与模型一致，不截断/填充伪造）
    class _FakeModel:
        def encode(self, *a, **k):
            return [0.1, 0.2, 0.3]  # 3 维

    monkeypatch.setattr("ops.vectorize_ops._load_model", lambda *a, **k: _FakeModel())
    with pytest.raises(ValueError):
        dj_bge_vectorize_vec("hello", dim=384)
