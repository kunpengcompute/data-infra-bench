"""PDF 深度 Golden 合同（T0+T1）runner + checker 单测。

合同：configs/golden_acceptance.json。纯逻辑/assemble 分支不依赖 tesseract 二进制；
端到端用 reportlab 造 PDF（缺 pdfplumber/lance 自动 skip）。checker 强制性用手搓 observed 验，
证明门禁真拒违规、非空 gate。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from runner import two_layer_pdf as P


# ------------------------------- 纯逻辑 -------------------------------
def test_object_id_deterministic_and_frozen_source():
    assert P.object_id_from_source("s1") == P.object_id_from_source("s1")
    assert P.object_id_from_source("s1") != P.object_id_from_source("s2")
    with pytest.raises(ValueError):
        P.object_id_from_source("")   # 冻结键必须非空
    oid = P.object_id_from_source("s1")
    assert P.page_id_of(oid, 3) == f"{oid}:p3"
    assert P.block_id_of(P.page_id_of(oid, 3), 2) == f"{oid}:p3:b2"
    assert P.chunk_id_of(oid, 5) == f"{oid}:c5"


def test_classify_text_source_all_branches():
    assert P.classify_text_source("body", "x") == ("text_layer", "not_needed", "body")
    assert P.classify_text_source("", "ocrtext") == ("ocr", "success", "ocrtext")
    assert P.classify_text_source("", "") == ("none", "empty", "")
    assert P.classify_text_source("", "", ocr_available=False) == ("none", "unavailable", "")
    assert P.classify_text_source("", "", render_ok=False) == ("none", "render_failed", "")


def test_ocr_bbox_to_points_scale_and_bounds():
    # 1000x1500 px → 500x750 pt：scale 0.5
    assert P.ocr_bbox_to_points([100, 50, 200, 80], 1000, 1500, 500, 750) == [50.0, 25.0, 100.0, 40.0]
    with pytest.raises(ValueError):
        P.ocr_bbox_to_points([0, 0, 1, 1], 0, 100, 10, 10)
    assert P.bbox_within_page([0, 0, 500, 750], 500, 750)
    assert not P.bbox_within_page([0, 0, 999, 750], 500, 750)


def test_reading_order_deterministic():
    blocks = [
        {"bbox": [300, 100, 400, 112], "text": "right-top"},
        {"bbox": [50, 100.4, 150, 112], "text": "left-top"},   # 同带(band 3)→ 按 x0
        {"bbox": [50, 200, 150, 212], "text": "bottom"},
    ]
    order = [b["text"] for b in P.sort_blocks_reading_order(blocks)]
    assert order == ["left-top", "right-top", "bottom"]


def test_chunk_blocks_provenance_covers_all_blocks():
    blocks = [{"block_id": f"b{i}", "text": "x" * 100} for i in range(3)]
    chunks = P.chunk_blocks(blocks, chunk_size=256)
    got = [i for c in chunks for i in c["source_block_ids"]]
    assert got == ["b0", "b1", "b2"]                    # 每块恰归一 chunk，无丢无重
    assert all(c["source_block_ids"] for c in chunks)   # 无空溯源


def test_document_status_rule():
    assert P.document_status_of(doc_level_failure=True, n_chunks=0, has_entity_failure=True) == "failed"
    assert P.document_status_of(doc_level_failure=False, n_chunks=0, has_entity_failure=False) == "failed"
    assert P.document_status_of(doc_level_failure=False, n_chunks=2, has_entity_failure=True) == "partial"
    assert P.document_status_of(doc_level_failure=False, n_chunks=2, has_entity_failure=False) == "complete"


# ------------------------------- assemble 分支 -------------------------------
def _emb(_t):  # 确定性假 384 向量（结构验，不测语义）
    return [0.01] * P.DEFAULT_EMBED_DIM


def test_assemble_text_layer_complete():
    oid = P.object_id_from_source("s")
    pe = [{"page_index": 0, "width": 600, "height": 800, "body_text": "line a\nline b",
           "ocr_text": "", "blocks": [{"bbox": [72, 700, 300, 712], "text": "line a"},
                                       {"bbox": [72, 680, 300, 692], "text": "line b"}]}]
    doc = P.assemble_document(object_id=oid, file_path="/x.pdf", page_extractions=pe,
                              doc_failure=None, embedder=_emb)
    assert doc["media_objects"][0]["document_status"] == "complete"
    assert doc["pdf_pages"][0]["text_source"] == "text_layer"
    assert doc["pdf_pages"][0]["ocr_status"] == "not_needed"
    assert len(doc["pdf_blocks"]) == 2 and len(doc["pdf_chunks"]) == 1
    assert doc["pdf_chunks"][0]["source_block_ids"] == [b["block_id"] for b in doc["pdf_blocks"]]
    assert len(doc["pdf_chunks"][0]["embedding"]) == 384 and not doc["pdf_failures"]


def test_assemble_ocr_page_adopted():
    oid = P.object_id_from_source("s")
    pe = [{"page_index": 0, "width": 600, "height": 800, "body_text": "", "ocr_text": "scanned words",
           "ocr_available": True, "render_ok": True,
           "blocks": [{"bbox": [10, 20, 100, 32], "text": "scanned words"}]}]
    doc = P.assemble_document(object_id=oid, file_path="/x.pdf", page_extractions=pe,
                              doc_failure=None, embedder=_emb)
    pg = doc["pdf_pages"][0]
    assert pg["text_source"] == "ocr" and pg["ocr_status"] == "success" and pg["char_count"] > 0
    assert len(doc["pdf_blocks"]) == 1 and len(doc["pdf_chunks"]) == 1 and not doc["pdf_failures"]


def test_assemble_none_page_zero_chunk_one_failure():
    oid = P.object_id_from_source("s")
    pe = [{"page_index": 0, "width": 600, "height": 800, "body_text": "", "ocr_text": "",
           "ocr_available": False, "render_ok": True, "blocks": []}]
    doc = P.assemble_document(object_id=oid, file_path="/x.pdf", page_extractions=pe,
                              doc_failure=None, embedder=_emb)
    pg = doc["pdf_pages"][0]
    assert pg["text_source"] == "none" and pg["ocr_status"] == "unavailable" and pg["block_count"] == 0
    assert doc["pdf_chunks"] == []                              # 红线：none 页零 chunk
    fails = doc["pdf_failures"]
    assert len(fails) == 1 and fails[0]["failure_code"] == "no_text_extractable"
    assert fails[0]["scope"] == "page" and fails[0]["entity_id"] == pg["page_id"]
    assert doc["media_objects"][0]["document_status"] == "failed"  # 零 chunk


def test_assemble_document_open_failure_zero_pages():
    oid = P.object_id_from_source("s")
    doc = P.assemble_document(object_id=oid, file_path="/missing.pdf", page_extractions=None,
                              doc_failure={"failure_code": "file_missing", "stage": "open", "detail": "x"},
                              embedder=_emb)
    assert doc["pdf_pages"] == [] and doc["pdf_blocks"] == [] and doc["pdf_chunks"] == []
    assert len(doc["pdf_failures"]) == 1 and doc["pdf_failures"][0]["scope"] == "document"
    assert doc["pdf_failures"][0]["page_id"] is None
    assert doc["media_objects"][0]["document_status"] == "failed"


def test_assemble_embedding_failed_routes_to_failure():
    oid = P.object_id_from_source("s")
    pe = [{"page_index": 0, "width": 600, "height": 800, "body_text": "line a", "ocr_text": "",
           "blocks": [{"bbox": [72, 700, 300, 712], "text": "line a"}]}]

    def bad_emb(_t):
        raise RuntimeError("model missing")

    doc = P.assemble_document(object_id=oid, file_path="/x.pdf", page_extractions=pe,
                              doc_failure=None, embedder=bad_emb)
    assert doc["pdf_chunks"] == []                              # 向量失败 → 不伪造 chunk 行
    assert any(f["failure_code"] == "embedding_failed" and f["scope"] == "chunk" for f in doc["pdf_failures"])


def test_assemble_tables_null_preserved():
    # T2：pdf_tables 一行一表；cells 原始 None 保为 JSON null，不转空串/不扁平
    oid = P.object_id_from_source("s")
    pe = [{"page_index": 0, "width": 600, "height": 800, "body_text": "line a", "ocr_text": "",
           "blocks": [{"bbox": [72, 700, 300, 712], "text": "line a"}],
           "tables": [{"bbox": [10, 20, 300, 400], "cells": [["h1", "h2"], ["a", None]]}]}]
    doc = P.assemble_document(object_id=oid, file_path="/x.pdf", page_extractions=pe,
                             doc_failure=None, embedder=_emb)
    assert len(doc["pdf_tables"]) == 1
    t = doc["pdf_tables"][0]
    assert t["parent_id"] == P.page_id_of(oid, 0) and t["n_rows"] == 2 and t["n_cols"] == 2
    assert json.loads(t["cells_json"])[1][1] is None        # null 保留
    assert not any(f["failure_code"] == "table_extract_failed" for f in doc["pdf_failures"])


def test_assemble_no_table_page_zero_rows_no_failure():
    # 无表页 = 正常零行，不写 failure（设计 C4 约束）
    oid = P.object_id_from_source("s")
    pe = [{"page_index": 0, "width": 600, "height": 800, "body_text": "line a", "ocr_text": "",
           "blocks": [{"bbox": [72, 700, 300, 712], "text": "line a"}], "tables": []}]
    doc = P.assemble_document(object_id=oid, file_path="/x.pdf", page_extractions=pe,
                             doc_failure=None, embedder=_emb)
    assert doc["pdf_tables"] == [] and not doc["pdf_failures"]


def test_assemble_table_error_routes_page_failure():
    # 检测/解析异常 → page 级 table_extract_failed，不影响文本/块/chunk
    oid = P.object_id_from_source("s")
    pe = [{"page_index": 0, "width": 600, "height": 800, "body_text": "line a", "ocr_text": "",
           "blocks": [{"bbox": [72, 700, 300, 712], "text": "line a"}],
           "tables": [], "table_error": "ValueError: boom"}]
    doc = P.assemble_document(object_id=oid, file_path="/x.pdf", page_extractions=pe,
                             doc_failure=None, embedder=_emb)
    tf = [f for f in doc["pdf_failures"] if f["failure_code"] == "table_extract_failed"]
    assert len(tf) == 1 and tf[0]["scope"] == "page" and tf[0]["page_id"] == P.page_id_of(oid, 0)
    assert len(doc["pdf_chunks"]) == 1                       # 文本/chunk 不受影响


def test_assemble_wrong_dim_embedding_rejected():
    oid = P.object_id_from_source("s")
    pe = [{"page_index": 0, "width": 600, "height": 800, "body_text": "line a", "ocr_text": "",
           "blocks": [{"bbox": [72, 700, 300, 712], "text": "line a"}]}]
    doc = P.assemble_document(object_id=oid, file_path="/x.pdf", page_extractions=pe,
                              doc_failure=None, embedder=lambda t: [0.0] * 128)  # 错维
    assert doc["pdf_chunks"] == []
    assert any(f["failure_code"] == "embedding_failed" for f in doc["pdf_failures"])


# ------------------------------- 端到端 golden -------------------------------
def _contract():
    import pathlib
    g = json.loads(pathlib.Path("configs/golden_acceptance.json").read_text())
    c = dict(g.get("defaults") or {})
    c.update(g["pipelines"]["pipeline_pdf_full_min_v1"])
    c["pipeline_id"] = "pipeline_pdf_full_min_v1"
    return c


def test_end_to_end_golden_pass(tmp_path):
    pytest.importorskip("pdfplumber")
    pytest.importorskip("reportlab")
    pytest.importorskip("lance")
    from reportlab.pdfgen import canvas
    from runner.golden_acceptance import check_golden, validate_contract
    from runner.golden_extract import extract_observed

    doc = tmp_path / "doc.pdf"
    c = canvas.Canvas(str(doc))
    c.drawString(72, 720, "Hello deep PDF contract line one.")
    c.drawString(72, 700, "Second line content here.")
    c.save()
    blank = tmp_path / "blank.pdf"                     # 无文本层 → 扫描件路径(dev 无 tesseract → none)
    c = canvas.Canvas(str(blank))
    c.rect(100, 100, 200, 200, stroke=1, fill=0)
    c.save()

    metrics = P.run_two_layer_pdf(
        [{"sample_id": "doc1", "file_path": str(doc)},
         {"sample_id": "blank1", "file_path": str(blank)},
         {"sample_id": "missing1", "file_path": str(tmp_path / "nope.pdf")}],
        str(tmp_path / "out"), embedder=_emb)

    contract = _contract()
    assert validate_contract(contract) == []
    obs = extract_observed(metrics["run_result"], contract)
    assert obs["pdf_deep"]["readable"]
    assert check_golden(contract, obs) == []           # 全合同门禁通过
    # 守恒证据：missing 文档零页、blank 页触发 none/失败、doc 有 chunk
    assert metrics["document_status_breakdown"].get("failed", 0) == 2
    assert metrics["failure_breakdown"].get("file_missing") == 1
    assert metrics["failure_breakdown"].get("no_text_extractable") == 1
    assert metrics["n_chunks"] == 1


def test_end_to_end_tables_golden_pass(tmp_path):
    # T2：真实带网格表 PDF → ≥1 张表 + golden 全过（含 T0+T1 回归）
    pytest.importorskip("pdfplumber")
    reportlab = pytest.importorskip("reportlab")
    pytest.importorskip("lance")
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed

    tbl = tmp_path / "grid.pdf"
    doc = SimpleDocTemplate(str(tbl))
    t = Table([["Name", "Age", "City"], ["Alice", "30", "NYC"], ["Bob", "", "LA"]])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black)]))
    doc.build([t])

    metrics = P.run_two_layer_pdf(
        [{"sample_id": "grid1", "file_path": str(tbl)}], str(tmp_path / "out"), embedder=_emb)
    assert metrics["n_tables"] >= 1                         # 至少产一张表

    contract = _contract()
    obs = extract_observed(metrics["run_result"], contract)
    assert obs["pdf_deep"]["readable"] and obs["pdf_deep"]["tables_parent_link_ok"]
    assert obs["pdf_deep"]["cells_json_parse_ok"]
    assert check_golden(contract, obs) == []               # T0+T1+T2 全过


# ------------------------------- checker 强制性（证明非空 gate）-------------------------------
def _good_pdf_deep():
    return {
        "readable": True,
        "document_columns": ["object_id", "file_path", "modality", "document_status"],
        "page_columns": ["page_id", "parent_id", "page_index", "width", "height", "text_source", "ocr_status", "char_count"],
        "block_columns": ["block_id", "parent_id", "block_index", "bbox", "text", "text_source"],
        "table_columns": ["table_id", "parent_id", "table_index", "bbox", "n_rows", "n_cols", "cells_json"],
        "chunk_columns": ["chunk_id", "parent_id", "chunk_index", "text", "source_block_ids", "embedding"],
        "failure_columns": ["failure_id", "scope", "entity_id", "page_id", "parent_id", "stage", "failure_code", "detail"],
        "text_source_values": ["none", "text_layer"], "ocr_status_values": ["not_needed", "unavailable"],
        "document_status_values": ["complete", "failed"], "failure_scope_values": ["document", "page"],
        "failure_codes": ["file_missing", "no_text_extractable", "table_extract_failed"],
        "pages_unique": True, "ocr_pages_char_ok": True, "none_pages_no_block_ok": True,
        "none_pages_one_failure_ok": True, "chunk_block_provenance_ok": True,
        "doc_open_failure_zero_pages_ok": True,
        "cells_json_parse_ok": True, "tables_parent_link_ok": True, "cells_json_has_null": True,
    }


def test_check_golden_pdf_deep_passes_on_good():
    from runner.golden_acceptance import check_golden
    contract = _contract()
    result = {"status": "ok", "output_rows": 1, "lance_readable": True,
              "fingerprints_ok": {"input_fingerprint": True},
              "vector_columns": {"embedding": {"dim": 384, "is_fixed_size_list": True}},
              "parent_link_ok": {k: True for k in contract["parent_link_checks"]},
              "pdf_deep": _good_pdf_deep()}
    assert check_golden(contract, result) == []


@pytest.mark.parametrize("mutate,needle", [
    (lambda o: o.__setitem__("text_source_values", ["none", "text_layer", "bogus"]), "text_source 非法枚举"),
    (lambda o: o.__setitem__("failure_codes", ["file_missing", "weird_code"]), "failure_code 非法枚举"),
    (lambda o: o.__setitem__("none_pages_no_block_ok", False), "none 的页仍产块"),
    (lambda o: o.__setitem__("none_pages_one_failure_ok", False), "未恰有一条 no_text_extractable"),
    (lambda o: o.__setitem__("chunk_block_provenance_ok", False), "孤儿 id"),
    (lambda o: o.__setitem__("pages_unique", False), "page_id 不唯一"),
    (lambda o: o.__setitem__("doc_open_failure_zero_pages_ok", False), "仍有页"),
    (lambda o: o.__setitem__("page_columns", ["page_id"]), "pdf_pages 缺列"),
    (lambda o: o.__setitem__("ocr_pages_char_ok", False), "char_count<=0"),
    (lambda o: o.__setitem__("table_columns", ["table_id"]), "pdf_tables 缺列"),
    (lambda o: o.__setitem__("cells_json_parse_ok", False), "cells_json 存在无法解析"),
    (lambda o: o.__setitem__("tables_parent_link_ok", False), "pdf_tables.parent_id 存在不指向"),
])
def test_check_golden_pdf_deep_catches_violations(mutate, needle):
    from runner.golden_acceptance import check_golden
    contract = _contract()
    obs = _good_pdf_deep()
    mutate(obs)
    result = {"status": "ok", "output_rows": 1, "lance_readable": True,
              "fingerprints_ok": {"input_fingerprint": True},
              "vector_columns": {"embedding": {"dim": 384, "is_fixed_size_list": True}},
              "parent_link_ok": {k: True for k in contract["parent_link_checks"]},
              "pdf_deep": obs}
    errs = check_golden(contract, result)
    assert any(needle in e for e in errs), f"未捕获违规 {needle!r}: {errs}"


def test_check_golden_pdf_deep_unreadable_fails():
    from runner.golden_acceptance import check_golden
    contract = _contract()
    result = {"status": "ok", "output_rows": 1, "lance_readable": True,
              "fingerprints_ok": {"input_fingerprint": True},
              "vector_columns": {"embedding": {"dim": 384, "is_fixed_size_list": True}},
              "parent_link_ok": {k: True for k in contract["parent_link_checks"]},
              "pdf_deep": {"readable": False}}
    assert any("5 表不可回读" in e for e in check_golden(contract, result))


@pytest.mark.parametrize("udf_mode,document_order",
                         [("actor_pool", "input"), ("process", "input"), ("process", "largest_first")])
def test_ray_output_matches_serial(tmp_path, udf_mode, document_order):
    pytest.importorskip("pdfplumber"); pytest.importorskip("lance"); pytest.importorskip("reportlab")
    pytest.importorskip("daft"); pytest.importorskip("ray")
    import lance
    from reportlab.pdfgen import canvas

    rows = [{"sample_id": "missing", "file_path": str(tmp_path / "nope.pdf")}]
    for i in range(4):
        path = tmp_path / f"doc{i}.pdf"
        c = canvas.Canvas(str(path))
        for page in range(i + 1):  # different page counts, so largest_first really reorders dispatch
            c.drawString(72, 720, f"document {i} page {page} body text"); c.showPage()
        c.save()
        rows.append({"sample_id": f"doc{i}", "file_path": str(path)})

    # Daft 同一进程只能设一次 runner，其他测试可能已经用过，所以 Ray 路径放到子进程。
    script = """
import json, sys
import daft, ray
from runner import two_layer_pdf as P
rows, out, mode, order = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
def embed(_text):
    return [0.01] * 384
ray.init(address="local", num_cpus=2, include_dashboard=False, ignore_reinit_error=True)
daft.set_runner_ray()
metrics = P.run_two_layer_pdf(rows, out, embedder=embed, enable_ocr=False, use_ray=True,
                              object_partitions=3, udf_concurrency=2, udf_mode=mode,
                              document_order=order)
print("RESULT " + json.dumps({"execution": metrics["execution"], "uris": metrics["lance_outputs"]}))
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    done = subprocess.run([sys.executable, "-c", script, json.dumps(rows), str(tmp_path / "ray"), udf_mode,
                           document_order],
                          capture_output=True, text=True, timeout=300, env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    parallel = json.loads(next(l for l in done.stdout.splitlines() if l.startswith("RESULT "))[7:])

    serial = P.run_two_layer_pdf(rows, str(tmp_path / "serial"), embedder=_emb, enable_ocr=False)
    assert serial["execution"] == {"runner": "python"}
    assert parallel["execution"] == {"runner": "daft_ray", "object_partitions": 3, "udf_mode": udf_mode,
                                     "udf_concurrency": 2 if udf_mode == "actor_pool" else None,
                                     "document_order": document_order}
    for table, uri in serial["lance_outputs"].items():
        assert (lance.dataset(uri).to_table().to_pylist()
                == lance.dataset(parallel["uris"][table]).to_table().to_pylist()), table


def test_balanced_dispatch_order_matches_daft_chunks():
    """Packed into Daft's ceil(N/P) contiguous chunks: a permutation, balanced, heaviest chunk first, short chunk last."""
    import math
    costs = [400, 290, 260, 220, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    order = P._balanced_dispatch_order(costs, 4)
    assert sorted(order) == list(range(len(costs)))
    size = math.ceil(len(costs) / 4)
    chunks = [order[k:k + size] for k in range(0, len(order), size)]
    assert [len(c) for c in chunks] == [6, 6, 6, 3]
    loads = [sum(costs[i] for i in c) for c in chunks]
    assert loads[:3] == sorted(loads[:3], reverse=True)
    assert {costs[c[0]] for c in chunks[:3]} | {costs[chunks[3][0]]} == {400, 290, 260, 220}  # one big doc per chunk
    assert P._balanced_dispatch_order([], 4) == []
    assert P._balanced_dispatch_order([3.0], 4) == [0]


def test_pdf_page_count_reads_page_tree_and_zero_on_error(tmp_path):
    pytest.importorskip("pypdfium2"); pytest.importorskip("reportlab")
    from reportlab.pdfgen import canvas
    path = tmp_path / "three.pdf"
    c = canvas.Canvas(str(path))
    for _ in range(3):
        c.drawString(72, 720, "x"); c.showPage()
    c.save()
    assert P._pdf_page_count(str(path)) == 3
    assert P._pdf_page_count(str(tmp_path / "missing.pdf")) == 0


def test_document_order_rejects_unknown_value():
    with pytest.raises(ValueError, match="document_order"):
        P._process_documents_on_ray([{"sample_id": "a"}], {}, 1, 1, "process", "smallest_first")


def _pdf_without_mediabox(path: Path) -> Path:
    """One page with no MediaBox on the page or its parent: pdfplumber cannot build the page."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>", b"<< /Length 0 >>\nstream\n\nendstream"]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(bytes(out))
    return path


def test_page_tree_failure_is_document_open_failure_not_batch_abort(tmp_path):
    """某页缺 MediaBox，pdfplumber 建页树抛 TypeError 拖垮整批；现记为文档打不开（零页、一条失败）。"""
    pytest.importorskip("pdfplumber")
    path = _pdf_without_mediabox(tmp_path / "no_mediabox.pdf")
    pages, failure = P.extract_pdf_document(str(path), enable_ocr=False)
    assert pages is None
    assert failure["failure_code"] == "pdf_open_failed" and failure["stage"] == "open"
    assert "TypeError" in failure["detail"]
    doc = P.assemble_document(object_id=P.object_id_from_source("s"), file_path=str(path), page_extractions=pages,
                              doc_failure=failure, embedder=_emb)
    assert [f["failure_code"] for f in doc["pdf_failures"]] == ["pdf_open_failed"]
    assert doc["pdf_pages"] == [] and doc["media_objects"][0]["document_status"] == "failed"
