"""build_dedup_fixture.inject_exact_dups 纯逻辑单测（不 import lance）。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "build_dedup_fixture", _REPO / "scripts" / "data" / "build_dedup_fixture.py")
bdf = importlib.util.module_from_spec(_spec)
sys.modules["build_dedup_fixture"] = bdf
_spec.loader.exec_module(bdf)


def _rows(n, field="text"):
    return [{"id": f"r{i}", field: f"real document number {i} with enough words here"} for i in range(n)]


def test_inject_creates_exact_dups_at_front():
    rows = _rows(100)
    out, injected = bdf.inject_exact_dups(rows, 10, field="text")
    assert injected == 10
    assert len(out) == 100  # 10 复制 + 90 尾部唯一 = 100
    # 前 20 行 = 10 个文档各两次（背靠背）
    for i in range(10):
        assert out[2 * i]["text"] == out[2 * i + 1]["text"]
    # dedup 应删 10 行（按 text 唯一）
    unique_texts = {r["text"] for r in out}
    assert len(unique_texts) == len(out) - 10


def test_dup_ids_unique_but_text_identical():
    rows = _rows(20)
    out, _ = bdf.inject_exact_dups(rows, 5, field="text")
    ids = [r["id"] for r in out]
    assert len(ids) == len(set(ids))  # id 全唯一（复制体加 __dup 后缀）
    # 复制对 text 逐字相同
    assert out[0]["text"] == out[1]["text"]
    assert out[0]["id"] != out[1]["id"]
    assert out[1]["id"].endswith("__dup0")


def test_determinism():
    rows = _rows(50)
    a, _ = bdf.inject_exact_dups(rows, 8)
    b, _ = bdf.inject_exact_dups(rows, 8)
    assert a == b


def test_zero_dups_passthrough():
    rows = _rows(30)
    out, injected = bdf.inject_exact_dups(rows, 0)
    assert injected == 0
    assert len(out) == 30
    assert {r["text"] for r in out} == {r["text"] for r in rows}


def test_skips_empty_field_rows():
    rows = _rows(10) + [{"id": "blank", "text": "  "}, {"id": "none", "text": None}]
    out, injected = bdf.inject_exact_dups(rows, 3)
    assert injected == 3
    assert all(str(r.get("text") or "").strip() for r in out)


def test_insufficient_rows_loud_fail():
    with pytest.raises(ValueError):
        bdf.inject_exact_dups(_rows(5), 3)  # 需 >= 2*3=6 可用行


def test_id_key_detection():
    assert bdf._id_key({"sample_id": 1, "text": "x"}) == "sample_id"
    assert bdf._id_key({"text": "x"}) is None
