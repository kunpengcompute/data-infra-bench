
class TestDispatch:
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
