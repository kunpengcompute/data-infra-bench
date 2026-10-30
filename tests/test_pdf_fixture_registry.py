"""PDF fixture 登记 + 预检单测（PDF 深度 Golden §10 前置门禁）。

证明「把缺 fixture 变成可验证前置」真有效：三类齐全才 ready；缺 OCR / 非法类别 / 空许可 /
文件变化后指纹漂移 / 文件缺失 均 loud fail。纯逻辑（造真临时文件），可 .venv 跑。
"""
from __future__ import annotations

import pytest

from runner import pdf_fixture_registry as R


def _pdf(tmp_path, name: str, content: bytes = b"%PDF-1.4 real bytes"):
    p = tmp_path / name
    p.write_bytes(content)
    return p


def _entry(sample_id, path, cls, license="CC-BY-4.0", **extra):
    return {"sample_id": sample_id, "file_path": str(path), "license": license,
            "fixture_class": cls, **extra}


def _three_classes(tmp_path):
    return [
        _entry("t1", _pdf(tmp_path, "a.pdf", b"%PDF text layer"), "text_layer"),
        _entry("s1", _pdf(tmp_path, "b.pdf", b"%PDF scanned img"), "scanned_ocr"),
        _entry("k1", _pdf(tmp_path, "c.pdf", b"%PDF with tables"), "tables"),
    ]


# ------------------------------- 结构校验 -------------------------------
def test_validate_entry_required_and_class():
    assert R.validate_entry(_entry("s", "/x.pdf", "text_layer")) == []
    assert any("fixture_class" in e for e in R.validate_entry(_entry("s", "/x.pdf", "bogus")))
    assert any("license" in e for e in R.validate_entry(_entry("s", "/x.pdf", "text_layer", license="")))
    assert any("sample_id" in e for e in R.validate_entry(_entry("", "/x.pdf", "text_layer")))


def test_compute_file_facts_real(tmp_path):
    p = _pdf(tmp_path, "x.pdf", b"abc")
    f = R.compute_file_facts(str(p))
    assert f["exists"] and f["bytes"] == 3 and len(f["sha256"]) == 64
    assert R.compute_file_facts(str(tmp_path / "nope.pdf")) == {"exists": False, "bytes": 0, "sha256": None}


# ------------------------------- 三类齐全 → ready -------------------------------
def test_ready_when_three_classes_and_ocr(tmp_path):
    rd = R.build_readiness(_three_classes(tmp_path), ocr_available=True)
    assert rd["ready"] is True and rd["errors"] == []
    assert rd["classes_present"] == {"text_layer": 1, "scanned_ocr": 1, "tables": 1}
    assert len(rd["input_fingerprint"]) == 64
    assert all(fx["sha256"] and fx["bytes"] > 0 for fx in rd["fixtures"])  # 真算指纹/字节


# ------------------------------- 各种未就绪 loud fail -------------------------------
def test_not_ready_missing_class(tmp_path):
    entries = _three_classes(tmp_path)[:2]  # 缺 tables
    rd = R.build_readiness(entries, ocr_available=True)
    assert rd["ready"] is False
    assert "tables" in rd["missing_classes"]
    assert any("缺类别 fixture: tables" in e for e in rd["errors"])


def test_not_ready_missing_ocr_deps(tmp_path):
    rd = R.build_readiness(_three_classes(tmp_path), ocr_available=False)
    assert rd["ready"] is False
    assert any("OCR 依赖" in e for e in rd["errors"])   # scanned_ocr 已登记但缺 OCR


def test_not_ready_invalid_class(tmp_path):
    entries = _three_classes(tmp_path)
    entries[0]["fixture_class"] = "weird"
    rd = R.build_readiness(entries, ocr_available=True)
    assert rd["ready"] is False
    # 非法类别条目不计入覆盖 → text_layer 变缺 + 类别非法错
    assert any("非法 fixture_class" in e for e in rd["errors"])
    assert "text_layer" in rd["missing_classes"]


def test_not_ready_empty_license(tmp_path):
    entries = _three_classes(tmp_path)
    entries[1]["license"] = ""
    rd = R.build_readiness(entries, ocr_available=True)
    assert rd["ready"] is False
    assert any("license" in e for e in rd["errors"])


def test_not_ready_missing_file(tmp_path):
    entries = _three_classes(tmp_path)
    entries[2]["file_path"] = str(tmp_path / "ghost.pdf")  # 不存在
    rd = R.build_readiness(entries, ocr_available=True)
    assert rd["ready"] is False
    assert any("文件不存在" in e for e in rd["errors"])


def test_fingerprint_drift_after_file_change(tmp_path):
    entries = _three_classes(tmp_path)                    # 先建三类文件
    p = tmp_path / "a.pdf"                                # text_layer 那份的真实文件
    entries[0]["sha256"] = R.compute_file_facts(str(p))["sha256"]  # 冻结当前真实 sha256（登记锁）
    assert R.build_readiness(entries, ocr_available=True)["ready"] is True  # 未变 → 通过
    p.write_bytes(b"%PDF TAMPERED content changed")                        # 文件变化
    rd = R.build_readiness(entries, ocr_available=True)
    assert rd["ready"] is False
    assert any("指纹漂移" in e for e in rd["errors"])                       # 漂移必失败


def test_cannot_fake_hand_filled_sha256(tmp_path):
    p = _pdf(tmp_path, "a.pdf", b"%PDF real")
    entries = _three_classes(tmp_path)
    entries[0] = _entry("t1", str(p), "text_layer", sha256="deadbeef" * 8)  # 手填假指纹
    rd = R.build_readiness(entries, ocr_available=True)
    assert rd["ready"] is False
    assert any("指纹漂移" in e for e in rd["errors"])   # 实测 != 手填 → 冒充失败


def test_empty_manifest_not_ready(tmp_path):
    rd = R.build_readiness([], ocr_available=True)
    assert rd["ready"] is False
    assert set(rd["missing_classes"]) == set(R.REQUIRED_CLASSES)


def test_load_manifest_skips_comments_and_blanks(tmp_path):
    m = tmp_path / "m.jsonl"
    m.write_text('# comment\n\n{"sample_id":"s","file_path":"/x.pdf","license":"L","fixture_class":"text_layer"}\n',
                 encoding="utf-8")
    rows = R.load_manifest_jsonl(str(m))
    assert len(rows) == 1 and rows[0]["sample_id"] == "s"
    with pytest.raises(ValueError):
        bad = tmp_path / "bad.jsonl"; bad.write_text("{not json}\n", encoding="utf-8")
        R.load_manifest_jsonl(str(bad))
