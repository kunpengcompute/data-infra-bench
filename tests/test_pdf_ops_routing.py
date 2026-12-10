"""P2 PDF 真算子:门控路由 + 真实抽取契约测试。

缺 cv2/pdfplumber 时相关用例自动 skip;装齐依赖的环境真跑。
"""
from __future__ import annotations

import pytest


def test_real_pdf_ops_routing(monkeypatch):
    """VOLC_REAL_PDF_OPS=1 时 dispatch 返回真实 pdf 算子,否则走 stub。"""
    registry = pytest.importorskip("registry")  # 缺 cv2 等依赖时跳过(dev)

    # D2 policy-driven：pdf parse/ocr/table 全收口(policy udf) → 默认真（无需 opt-in env）
    monkeypatch.delenv("VOLC_REAL_PDF_OPS", raising=False)
    for op, real_name in [
        ("pdf_parse_mapper", "dj_pdf_parse_real"),
        ("pdf_ocr_mapper", "dj_pdf_ocr_real"),
        ("pdf_table_extract_mapper", "dj_pdf_table_real"),
    ]:
        fn = registry.resolve_mapper_fn(op)
        assert fn.__name__ == real_name, f"{op} 未路由到真实算子: {fn.__name__}"

    # env=0 强制占位（smoke 逃生口）
    monkeypatch.setenv("VOLC_REAL_PDF_OPS", "0")
    assert registry.resolve_mapper_fn("pdf_parse_mapper").__name__ != "dj_pdf_parse_real"


def test_pdf_parse_carries_body_table_emits_text(tmp_path):
    """真实抽取契约:parse 把正文存入 envelope(不丢弃);table 输出真实文本且不含 stub 串。"""
    pdfplumber = pytest.importorskip("pdfplumber")
    reportlab = pytest.importorskip("reportlab")  # 仅用于造测试 PDF
    from reportlab.pdfgen import canvas

    pdf_path = tmp_path / "sample.pdf"
    c = canvas.Canvas(str(pdf_path))
    c.drawString(72, 720, "Hello real PDF benchmark line one.")
    c.drawString(72, 700, "Second line with some content.")
    c.save()

    from ops.pdf_ops import _load_pdf_env, dj_pdf_parse_real, dj_pdf_table_real

    # parse:正文进 envelope(不再丢弃),path 保留供下游再读
    env_str = dj_pdf_parse_real(str(pdf_path))
    env = _load_pdf_env(env_str)
    assert env["path"] == str(pdf_path)
    assert "Hello real PDF benchmark" in env["body_text"]

    # table:直接吃 parse 的 envelope → 复用正文,输出装配文本,不含任何 stub 占位串
    text = dj_pdf_table_real(env_str)
    assert "Hello real PDF benchmark" in text
    for stub in ("pdf_parse_stub", "ocr_stub", "table_stub"):
        assert stub not in text

    # table 裸路径直调(单算子)仍自抽文本层,自洽
    assert "Hello real PDF benchmark" in dj_pdf_table_real(str(pdf_path))


def test_pdf_ocr_result_not_discarded_scanned_fallback(tmp_path):
    """核心修复:扫描件(无文本层)OCR 文本必须进入装配文本,不再被丢弃。

    造一个**无文本层**的 PDF(只画矩形,pdfplumber 抽不到文本 → 模拟扫描件),
    构造带 ocr_text 的 envelope 喂给 table:装配文本必须落到 OCR 内容,而非 [pdf_no_text] 占位。
    """
    pytest.importorskip("pdfplumber")
    pytest.importorskip("reportlab")
    from reportlab.pdfgen import canvas

    from ops.pdf_ops import _dump_pdf_env, dj_pdf_table_real

    scan_pdf = tmp_path / "scanned.pdf"
    c = canvas.Canvas(str(scan_pdf))
    c.rect(100, 100, 200, 200, stroke=1, fill=0)  # 无 drawString → 无文本层
    c.save()

    # 裸路径直调(无 OCR 上下文):文本层空 → 占位符(基线:此时确实无文本)
    assert dj_pdf_table_real(str(scan_pdf)).startswith("[pdf_no_text:")

    # 带 OCR 文本的 envelope:装配必须用 OCR 兜底,内容不丢
    env = _dump_pdf_env({"path": str(scan_pdf), "body_text": "", "ocr_text": "scanned invoice total 42.00"})
    text = dj_pdf_table_real(env)
    assert "scanned invoice total 42.00" in text
    assert not text.startswith("[pdf_no_text:")


def test_pdf_ocr_honest_skip_without_poppler(tmp_path):
    """缺 poppler/tesseract 时 pdf_ocr 应 honest skip,保留 envelope 不抛崩。

    复现并堵住 P2-E 两机崩的盲区(PDFInfoNotInstalledError 未被接住)。
    poppler 在场则真 OCR(ocr_text 非空);缺依赖则 ocr_text="" —— 两种环境 path 都须保留。
    """
    pytest.importorskip("pdfplumber")
    pytest.importorskip("reportlab")
    pytest.importorskip("pdf2image")
    from reportlab.pdfgen import canvas

    pdf_path = tmp_path / "ocr.pdf"
    c = canvas.Canvas(str(pdf_path))
    c.drawString(72, 720, "ocr page content")
    c.save()

    from ops.pdf_ops import _load_pdf_env, dj_pdf_ocr_real

    env = _load_pdf_env(dj_pdf_ocr_real(str(pdf_path)))
    assert env["path"] == str(pdf_path)          # 路径必须保留(缺依赖也不丢 path)
    assert isinstance(env["ocr_text"], str)      # 真跑→非空;honest skip→""



class TestPDFDispatchPolicy:
    """策略驱动：真实算子生效跟随 op_source_policy，env 覆盖。"""

    def test_policy_driven_active(self, monkeypatch):
        from registry import _real_op_active
        monkeypatch.delenv("VOLC_REAL_PDF_OPS", raising=False)
        assert _real_op_active("pdf_parse_mapper", "VOLC_REAL_PDF_OPS") is True         # policy udf(收口)
        assert _real_op_active("pdf_ocr_mapper", "VOLC_REAL_PDF_OPS") is True           # policy udf(已收口)
        assert _real_op_active("image_aesthetics_filter", "VOLC_REAL_IMAGE_OPS") is False  # GPU stub(engine_best,非 core)

    def test_env_override(self, monkeypatch):
        from registry import _real_op_active
        monkeypatch.setenv("VOLC_REAL_PDF_OPS", "1")
        assert _real_op_active("pdf_ocr_mapper", "VOLC_REAL_PDF_OPS") is True            # 强制真


def test_real_pdf_ops_cleared_from_stub():
    from runner.op_source_policy import find_stub_ops
    stubs = find_stub_ops(["pdf_parse_mapper", "pdf_ocr_mapper", "pdf_table_extract_mapper"])
    assert stubs == []  # AD + PDF(parse/ocr/table) 全收口


def test_pdf_ops_route_real_by_policy(monkeypatch):
    from registry import _real_op_active
    monkeypatch.delenv("VOLC_REAL_PDF_OPS", raising=False)
    assert _real_op_active("pdf_table_extract_mapper", "VOLC_REAL_PDF_OPS") is True   # policy udf(收口)
    assert _real_op_active("pdf_ocr_mapper", "VOLC_REAL_PDF_OPS") is True             # policy udf(已收口)
