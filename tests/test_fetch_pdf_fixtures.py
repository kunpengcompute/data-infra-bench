"""fetch_pdf_fixtures 判类 + 贪心补类单测（真读 PDF，不信文件名；缺 pdfplumber/reportlab skip）。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_spec = importlib.util.spec_from_file_location(
    "fetch_pdf_fixtures", _REPO / "scripts" / "data" / "fetch_pdf_fixtures.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def test_assign_class_greedy_prefers_hard():
    # 一份能满足 text_layer + tables，缺 tables → 优先补 tables（更难）
    caps = {"text_layer": True, "scanned_ocr": False, "tables": True}
    assert F._assign_class(caps, ["text_layer", "tables"]) == "tables"
    # 只缺 text_layer → 补 text_layer
    assert F._assign_class(caps, ["text_layer"]) == "text_layer"
    # 能满足的类都已覆盖 → None（不硬凑）
    assert F._assign_class(caps, ["scanned_ocr"]) is None


def test_classify_text_layer_vs_scanned(tmp_path):
    pytest.importorskip("pdfplumber")
    pytest.importorskip("reportlab")
    from reportlab.pdfgen import canvas

    txt = tmp_path / "t.pdf"
    c = canvas.Canvas(str(txt))
    for i in range(30):
        c.drawString(72, 740 - i * 20, f"Real text layer line {i} with several words here.")
    c.save()
    info = F.classify_pdf(str(txt))
    assert info["ok"] and info["char_count"] > F._TEXT_MIN
    assert info["caps"]["text_layer"] and not info["caps"]["scanned_ocr"]

    scan = tmp_path / "s.pdf"                       # 无文本层 → 扫描件特征
    c = canvas.Canvas(str(scan))
    c.rect(80, 80, 300, 300, stroke=1, fill=0)
    c.save()
    info = F.classify_pdf(str(scan))
    assert info["ok"] and info["caps"]["scanned_ocr"] and not info["caps"]["text_layer"]


def test_classify_rejects_non_pdf(tmp_path):
    pytest.importorskip("pdfplumber")
    bad = tmp_path / "x.pdf"
    bad.write_bytes(b"not a real pdf")
    info = F.classify_pdf(str(bad))
    assert info["ok"] is False   # 损坏/非 PDF → 不 ok（不会被误登记）
