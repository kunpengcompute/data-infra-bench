"""两层 PDF pipeline —— 深度 Golden 合同（T0+T1）产物 runner。

定稿合同：configs/golden_acceptance.json。把 PDF 从单列字符串
链升级为**文档对象层 + 多物理表**：

    media_objects → pdf_pages → pdf_blocks
                 → pdf_chunks（向量表, embedding[384]）
                 ⟂ pdf_failures（失败路由）

设计对齐 audio/video 两层：**纯逻辑**（id 派生 / text_source·ocr_status 分类 / 坐标换算 /
阅读顺序 / 带溯源分块 / 行组装 / schema / 守恒）不 import daft/pdfplumber，可本地单测；
**真实抽取**（pdfplumber 行级块 + tesseract 带坐标 OCR）与 **embedding** 延迟导入。

硬红线（合同 §7.2）：无可抽取文本页 → 零 chunk + 路由到 pdf_failures，**禁止**再输出
`[pdf_no_text:...]` 后继续 embedding；`status=ok` ≠ 实体成功（实体状态看 pages/doc + failures）。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

# ---- 枚举/常量（与 configs/golden_acceptance.json §9 一致）----
MODALITY = "pdf"
OBJECT_ID_PREFIX = "pdf-object-v1"

TEXT_SOURCE_ENUM = ("text_layer", "ocr", "none")
OCR_STATUS_ENUM = ("not_needed", "success", "empty", "unavailable", "render_failed")
DOCUMENT_STATUS_ENUM = ("complete", "partial", "failed")
FAILURE_SCOPE_ENUM = ("document", "page", "chunk")
ALLOWED_FAILURE_CODES = ("file_missing", "pdf_open_failed", "no_text_extractable", "embedding_failed")

DEFAULT_EMBED_DIM = 384
DEFAULT_CHUNK_SIZE = 256
_BBOX_EPS = 1.0  # 坐标换算后允许落在页边界外的小容差（pt）


# ============================================================================
# 纯逻辑：稳定 ID 派生（合同 §3；禁止用运行时绝对路径）
# ============================================================================
def object_id_from_source(source_id: str) -> str:
    """由**冻结的 source_id** 生成稳定 object_id = sha256("pdf-object-v1\\0" + source_id)。

    source_id 必须来自 manifest 稳定记录（sample_id 或 rel_path+manifest_entry_sha256），
    **不得**取运行时绝对 file_path（合同 §3）。
    """
    if not source_id:
        raise ValueError("object_id_from_source 需要非空 source_id（冻结稳定键）")
    h = hashlib.sha256(f"{OBJECT_ID_PREFIX}\0{source_id}".encode("utf-8")).hexdigest()
    return f"pdfobj_{h[:24]}"


def page_id_of(object_id: str, page_index: int) -> str:
    return f"{object_id}:p{int(page_index)}"


def block_id_of(page_id: str, block_index: int) -> str:
    return f"{page_id}:b{int(block_index)}"


def table_id_of(page_id: str, table_index: int) -> str:
    return f"{page_id}:t{int(table_index)}"


def chunk_id_of(object_id: str, chunk_index: int) -> str:
    return f"{object_id}:c{int(chunk_index)}"


def failure_id_of(scope: str, entity_id: str, failure_code: str) -> str:
    """失败主键：(scope, entity_id, failure_code) 唯一——保证「恰一条」可验证（合同 §7.2）。"""
    h = hashlib.sha256(f"{scope}\0{entity_id}\0{failure_code}".encode("utf-8")).hexdigest()
    return f"fail_{h[:20]}"


# ============================================================================
# 纯逻辑：text_source / ocr_status 分类（PDF golden 合同）
# ============================================================================
def classify_text_source(
    body_text: str,
    ocr_text: str,
    *,
    ocr_available: bool = True,
    render_ok: bool = True,
) -> tuple[str, str, str]:
    """返回 (text_source, ocr_status, adopted_text)。

    优先级：① 文本层非空 → text_layer（OCR 未采纳 → ocr_status=not_needed）；
    ② 文本层空且 OCR 抽到非空 → ocr（success）；
    ③ 否则 none —— ocr_status 记具体原因：unavailable/render_failed/empty。
    """
    body = (body_text or "").strip()
    ocr = (ocr_text or "").strip()
    if body:
        return "text_layer", "not_needed", body
    if not render_ok:
        return "none", "render_failed", ""
    if not ocr_available:
        return "none", "unavailable", ""
    if ocr:
        return "ocr", "success", ocr
    return "none", "empty", ""


# ============================================================================
# 纯逻辑：OCR 像素 bbox → PDF points（合同 §6，实际渲染图比例 + top 基点）
# ============================================================================
def ocr_bbox_to_points(
    px_bbox: Sequence[float],
    image_w: float,
    image_h: float,
    page_w: float,
    page_h: float,
) -> list[float]:
    """[x0,top,x1,bottom] 像素 → PDF points：scale_x=page_w/image_w, scale_y=page_h/image_h。

    与 pdfplumber 的 top 基点对齐（原点左上、y 向下）；不做 y 翻转（tesseract 与 pdfplumber
    同为 top 基点）。禁止像素与 points 混用（本函数是唯一换算入口）。
    """
    if image_w <= 0 or image_h <= 0:
        raise ValueError(f"OCR 图像尺寸非法: {image_w}x{image_h}")
    sx, sy = float(page_w) / float(image_w), float(page_h) / float(image_h)
    x0, top, x1, bottom = (float(v) for v in px_bbox)
    return [x0 * sx, top * sy, x1 * sx, bottom * sy]


def bbox_within_page(bbox: Sequence[float], page_w: float, page_h: float, eps: float = _BBOX_EPS) -> bool:
    x0, top, x1, bottom = (float(v) for v in bbox)
    return (-eps <= x0 <= page_w + eps and -eps <= x1 <= page_w + eps
            and -eps <= top <= page_h + eps and -eps <= bottom <= page_h + eps)


# ============================================================================
# 纯逻辑：确定性阅读顺序（合同 §6，top→bottom / left→right，阈值化去抖）
# ============================================================================
def sort_blocks_reading_order(blocks: list[Mapping[str, Any]], *, band: float = 3.0) -> list[dict]:
    """按 bbox 稳定排序：top 分带（band pt）避免浮点抖动，同带按 x0；band 内保留原次序。"""
    def key(b: Mapping[str, Any]):
        x0, top = float(b["bbox"][0]), float(b["bbox"][1])
        return (round(top / band), round(x0, 1))
    return [dict(b) for b in sorted(blocks, key=key)]


# ============================================================================
# 纯逻辑：带 block 溯源的分块（整块粒度 → source_block_ids 干净可溯源，合同 §4.3）
# ============================================================================
def chunk_blocks(blocks: list[Mapping[str, Any]], chunk_size: int = DEFAULT_CHUNK_SIZE) -> list[dict]:
    """把（已按文档阅读顺序排好的）块拼成 chunk：整块归属，累计字符达 chunk_size 即断。

    每 chunk 记 source_block_ids（覆盖的 block），不切断块 → 无需 char_start/end（合同 §12.2）。
    """
    chunks: list[dict] = []
    cur_txt: list[str] = []
    cur_ids: list[str] = []
    cur_len = 0
    for b in blocks:
        t = str(b.get("text") or "")
        if not t:
            continue
        cur_txt.append(t)
        cur_ids.append(str(b["block_id"]))
        cur_len += len(t) + 1
        if cur_len >= int(chunk_size):
            chunks.append({"text": "\n".join(cur_txt).strip(), "source_block_ids": list(cur_ids)})
            cur_txt, cur_ids, cur_len = [], [], 0
    if cur_txt:
        chunks.append({"text": "\n".join(cur_txt).strip(), "source_block_ids": list(cur_ids)})
    return chunks


# ============================================================================
# 纯逻辑：document_status 归约（合同 §3）
# ============================================================================
def document_status_of(*, doc_level_failure: bool, n_chunks: int, has_entity_failure: bool) -> str:
    """complete=无失败；partial=有失败但至少一个 chunk 入湖；failed=文档级失败或零成功 chunk。"""
    if doc_level_failure or int(n_chunks) <= 0:
        return "failed"
    if has_entity_failure:
        return "partial"
    return "complete"


# ============================================================================
# 纯逻辑：单文档产物组装（extract 结果 → 6 表行；不做 IO）
# ============================================================================
def assemble_document(
    *,
    object_id: str,
    file_path: str,
    page_extractions: list[Mapping[str, Any]] | None,
    doc_failure: Mapping[str, Any] | None,
    embedder: Callable[[str], list[float]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunker: Callable[..., list[dict]] | None = None,
) -> dict[str, list[dict]]:
    """把一份 PDF 的抽取结果组装成 6 表行。

    page_extractions: 每页 {page_index,width,height,body_text,ocr_text,ocr_available,render_ok,blocks}
      blocks: [{bbox:[4], text, (可选)text_source}]（文本层或已换算 points 的 OCR 块）。
    doc_failure: 文档级失败 {failure_code, stage, detail}（file_missing/pdf_open_failed）→ 零页。
    """
    pages: list[dict] = []
    blocks: list[dict] = []
    tables: list[dict] = []
    failures: list[dict] = []

    if doc_failure is not None:
        failures.append({
            "failure_id": failure_id_of("document", object_id, doc_failure["failure_code"]),
            "scope": "document", "entity_id": object_id, "page_id": None,
            "parent_id": object_id, "stage": str(doc_failure.get("stage", "open")),
            "failure_code": doc_failure["failure_code"], "detail": str(doc_failure.get("detail", "")),
        })
        doc_row = {"object_id": object_id, "file_path": file_path, "modality": MODALITY,
                   "document_status": document_status_of(doc_level_failure=True, n_chunks=0, has_entity_failure=True),
                   "n_pages": 0}
        return {"media_objects": [doc_row], "pdf_pages": [], "pdf_blocks": [],
                "pdf_tables": [], "pdf_chunks": [], "pdf_failures": failures}

    doc_ordered_blocks: list[dict] = []  # 跨页按 (page_index, 页内阅读顺序) 供分块
    for pe in (page_extractions or []):
        pidx = int(pe["page_index"])
        pw, ph = float(pe["width"]), float(pe["height"])
        page_id = page_id_of(object_id, pidx)
        body = str(pe.get("body_text") or "")
        text_source, ocr_status, _adopted = classify_text_source(
            body, str(pe.get("ocr_text") or ""),
            ocr_available=bool(pe.get("ocr_available", True)),
            render_ok=bool(pe.get("render_ok", True)))

        page_blocks: list[dict] = []
        if text_source in ("text_layer", "ocr"):
            raw = sort_blocks_reading_order(list(pe.get("blocks") or []))
            for bi, b in enumerate(raw):
                block_id = block_id_of(page_id, bi)
                txt = str(b.get("text") or "")
                row = {"block_id": block_id, "parent_id": page_id, "block_index": bi,
                       "bbox": [float(x) for x in b["bbox"]], "text": txt,
                       "text_source": text_source, "char_count": len(txt)}
                page_blocks.append(row)
                doc_ordered_blocks.append({"block_id": block_id, "text": txt, "_p": pidx, "_b": bi})
        else:  # none：零块 + 恰一条 page 级失败（no_text_extractable，原因入 detail）
            failures.append({
                "failure_id": failure_id_of("page", page_id, "no_text_extractable"),
                "scope": "page", "entity_id": page_id, "page_id": page_id, "parent_id": object_id,
                "stage": "extract", "failure_code": "no_text_extractable",
                "detail": f"no extractable text (ocr_status={ocr_status})"})

        char_count = sum(b["char_count"] for b in page_blocks)
        pages.append({"page_id": page_id, "parent_id": object_id, "page_index": pidx,
                      "width": pw, "height": ph, "text_source": text_source,
                      "ocr_status": ocr_status, "char_count": char_count,
                      "block_count": len(page_blocks)})
        blocks.extend(page_blocks)

        # T2：pdf_tables（每张表一行，cells_json 保原始 null；无表页零行不失败）。
        # 检测/解析异常 → page 级 table_extract_failed（C4 口径），不影响文本/块/chunk。
        if pe.get("table_error"):
            failures.append({
                "failure_id": failure_id_of("page", page_id, "table_extract_failed"),
                "scope": "page", "entity_id": page_id, "page_id": page_id, "parent_id": object_id,
                "stage": "table", "failure_code": "table_extract_failed",
                "detail": f"table extract error: {pe['table_error']}"})
        for ti, tb in enumerate(pe.get("tables") or []):
            cells = tb.get("cells")            # list<list<str|None>>，None 保为 JSON null
            n_rows = len(cells) if cells else 0
            n_cols = max((len(r) for r in cells), default=0) if cells else 0
            tables.append({
                "table_id": table_id_of(page_id, ti), "parent_id": page_id, "table_index": ti,
                "bbox": [float(x) for x in tb["bbox"]], "n_rows": n_rows, "n_cols": n_cols,
                "cells_json": json.dumps(cells, ensure_ascii=False)})

    # chunk：跨页按文档阅读顺序（page_index → 页内 block_index）
    doc_ordered_blocks.sort(key=lambda x: (x["_p"], x["_b"]))
    chunks: list[dict] = []
    for ci, ch in enumerate((chunker or chunk_blocks)(doc_ordered_blocks, chunk_size)):
        chunk_id = chunk_id_of(object_id, ci)
        try:
            vec = embedder(ch["text"])
        except Exception as ex:  # 向量化失败 → 路由 chunk 级失败，不出该 chunk 行（红线：不伪造向量）
            failures.append({
                "failure_id": failure_id_of("chunk", chunk_id, "embedding_failed"),
                "scope": "chunk", "entity_id": chunk_id, "page_id": None, "parent_id": object_id,
                "stage": "embed", "failure_code": "embedding_failed",
                "detail": f"{type(ex).__name__}: {ex}"})
            continue
        vec = [float(x) for x in vec]
        if len(vec) != DEFAULT_EMBED_DIM:
            failures.append({
                "failure_id": failure_id_of("chunk", chunk_id, "embedding_failed"),
                "scope": "chunk", "entity_id": chunk_id, "page_id": None, "parent_id": object_id,
                "stage": "embed", "failure_code": "embedding_failed",
                "detail": f"dim {len(vec)} != {DEFAULT_EMBED_DIM}"})
            continue
        chunks.append({"chunk_id": chunk_id, "parent_id": object_id, "chunk_index": ci,
                       "text": ch["text"], "source_block_ids": ch["source_block_ids"], "embedding": vec})

    has_entity_failure = bool(failures)
    doc_status = document_status_of(doc_level_failure=False, n_chunks=len(chunks),
                                    has_entity_failure=has_entity_failure)
    doc_row = {"object_id": object_id, "file_path": file_path, "modality": MODALITY,
               "document_status": doc_status, "n_pages": len(pages)}
    return {"media_objects": [doc_row], "pdf_pages": pages, "pdf_blocks": blocks,
            "pdf_tables": tables, "pdf_chunks": chunks, "pdf_failures": failures}


# ============================================================================
# 真实抽取（延迟导入 pdfplumber / pdf2image / pytesseract）
# ============================================================================
def _extract_text_layer_blocks(page) -> list[dict]:
    """pdfplumber 行级块：extract_text_lines() → [{bbox:[x0,top,x1,bottom], text}]（原生 points）。"""
    out: list[dict] = []
    try:
        lines = page.extract_text_lines()
    except Exception:
        lines = []
    for ln in lines or []:
        txt = str(ln.get("text") or "").strip()
        if not txt:
            continue
        out.append({"bbox": [float(ln["x0"]), float(ln["top"]), float(ln["x1"]), float(ln["bottom"])],
                    "text": txt})
    return out


def _ocr_page_blocks(pdf_path: str, page_index: int, page_w: float, page_h: float,
                     *, dpi: int = 150, lang: str = "eng") -> tuple[list[dict], str]:
    """栅格化第 page_index 页 + tesseract 带坐标 OCR → (行级块[points], ocr_status)。

    honest skip：缺 poppler/tesseract 返回 ([], "unavailable")；渲染失败 ([], "render_failed")。
    """
    try:
        from pdf2image import convert_from_path
        import pytesseract
        from pytesseract import Output
    except ImportError:
        return [], "unavailable"
    try:
        images = convert_from_path(pdf_path, dpi=int(dpi),
                                   first_page=page_index + 1, last_page=page_index + 1)
    except Exception as ex:
        name = type(ex).__name__
        msg = str(ex).lower()
        if name in {"PDFInfoNotInstalledError", "PDFPageCountError"} or "poppler" in msg:
            return [], "unavailable"
        return [], "render_failed"
    if not images:
        return [], "render_failed"
    img = images[0]
    img_w, img_h = img.size
    try:
        data = pytesseract.image_to_data(img, lang=lang, output_type=Output.DICT)
    except Exception as ex:
        name = type(ex).__name__
        if name == "TesseractNotFoundError" or "tesseract" in str(ex).lower():
            return [], "unavailable"
        raise  # 真实 OCR bug 不掩盖
    # 按 (block,par,line) 聚成行；每行像素 bbox → points
    lines: dict[tuple, dict] = {}
    n = len(data.get("text", []))
    for i in range(n):
        word = str(data["text"][i]).strip()
        if not word:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        L, T = float(data["left"][i]), float(data["top"][i])
        R, B = L + float(data["width"][i]), T + float(data["height"][i])
        e = lines.get(key)
        if e is None:
            lines[key] = {"px": [L, T, R, B], "words": [word]}
        else:
            e["px"][0] = min(e["px"][0], L); e["px"][1] = min(e["px"][1], T)
            e["px"][2] = max(e["px"][2], R); e["px"][3] = max(e["px"][3], B)
            e["words"].append(word)
    out: list[dict] = []
    for key in sorted(lines):
        e = lines[key]
        pts = ocr_bbox_to_points(e["px"], img_w, img_h, page_w, page_h)
        out.append({"bbox": pts, "text": " ".join(e["words"]).strip()})
    return out, ("success" if out else "empty")


def _extract_page_tables(page) -> tuple[list[dict], str | None]:
    """页级表格检测+抽取（T2，返回 bbox 的接口）→ ([{bbox:[x0,top,x1,bottom], cells}], error|None)。

    用 pdfplumber `find_tables()`（带 .bbox）+ `.extract()`（cells 保原始 None，不填空串/不扁平）。
    无表页 → ([], None)（正常零行，不算失败）；检测/解析异常 → ([], detail)（上游写 table_extract_failed）。
    """
    try:
        found = page.find_tables()
    except Exception as ex:
        return [], f"{type(ex).__name__}: {ex}"
    out: list[dict] = []
    try:
        for tb in found or []:
            bbox = tb.bbox  # (x0, top, x1, bottom) — PDF points，与 block/page 同坐标系
            cells = tb.extract()  # list<list<str|None>>；空单元格为 None
            out.append({"bbox": [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                        "cells": cells})
    except Exception as ex:
        return [], f"{type(ex).__name__}: {ex}"
    return out, None


def _close_quietly(pdf) -> None:
    """close() rebuilds the page list and raises again on the same page; release the file handle regardless."""
    try:
        pdf.close()
    except Exception:  # noqa: BLE001 - the document's failure is already recorded
        stream = getattr(pdf, "stream", None)
        if stream is not None and not getattr(pdf, "stream_is_external", False):
            stream.close()


def extract_pdf_document(pdf_path: str, *, ocr_dpi: int = 150, ocr_lang: str = "eng",
                         enable_ocr: bool = True, ops: "PdfOps | None" = None,
                         ) -> tuple[list[dict] | None, dict | None]:
    """真实抽取一份 PDF → (page_extractions, doc_failure)。

    doc_failure 非 None 时 page_extractions=None（file_missing/pdf_open_failed，零页）。
    每页：先文本层；文本层空且 enable_ocr → OCR 带坐标块兜底。
    页级三个算子（文本层 / 表格 / OCR）取自 ops（由 bind_pdf_pipeline 从注册表绑定）；不给时用默认实现。
    """
    ops = ops or PdfOps()
    if not pdf_path or not os.path.exists(pdf_path):
        return None, {"failure_code": "file_missing", "stage": "open", "detail": f"path not found: {pdf_path}"}
    try:
        import pdfplumber
    except ImportError as ex:  # 缺依赖当作打不开的一种（loud detail）
        return None, {"failure_code": "pdf_open_failed", "stage": "open",
                      "detail": f"pdfplumber import failed: {ex}"}
    try:
        pdf = pdfplumber.open(pdf_path)
    except Exception as ex:
        return None, {"failure_code": "pdf_open_failed", "stage": "open", "detail": f"{type(ex).__name__}: {ex}"}
    try:
        # pdfplumber builds every Page when .pages is first read; a page it cannot build (e.g. MediaBox missing
        # and not inherited: TypeError in _normalize_box) leaves no page to process,
        # so the document cannot be opened and is recorded as such instead of failing the whole batch.
        pages = list(pdf.pages)
    except Exception as ex:
        _close_quietly(pdf)
        return None, {"failure_code": "pdf_open_failed", "stage": "open",
                      "detail": f"page tree: {type(ex).__name__}: {ex}"}
    page_exts: list[dict] = []
    try:
        for pidx, page in enumerate(pages):
            pw, ph = float(page.width), float(page.height)
            body_blocks = ops.page_text(page)
            body_text = "\n".join(b["text"] for b in body_blocks).strip()
            page_tables, table_error = ops.page_tables(page)
            pe: dict[str, Any] = {"page_index": pidx, "width": pw, "height": ph,
                                  "body_text": body_text, "ocr_text": "", "ocr_available": True,
                                  "render_ok": True, "blocks": body_blocks,
                                  "tables": page_tables, "table_error": table_error}
            if not body_text and enable_ocr:  # 扫描件：OCR 兜底
                ocr_blocks, ocr_status = ops.page_ocr(pdf_path, pidx, pw, ph, dpi=ocr_dpi, lang=ocr_lang)
                pe["ocr_text"] = "\n".join(b["text"] for b in ocr_blocks).strip()
                pe["blocks"] = ocr_blocks
                pe["ocr_available"] = ocr_status != "unavailable"
                pe["render_ok"] = ocr_status != "render_failed"
            page_exts.append(pe)
    finally:
        pdf.close()
    return page_exts, None


# ============================================================================
# Arrow schema + 写盘（延迟导入 pyarrow / lance）
# ============================================================================
def _schemas():
    import pyarrow as pa
    return {
        "media_objects": pa.schema([
            ("object_id", pa.large_string()), ("file_path", pa.large_string()),
            ("modality", pa.large_string()), ("document_status", pa.large_string()),
            ("n_pages", pa.int64())]),
        "pdf_pages": pa.schema([
            ("page_id", pa.large_string()), ("parent_id", pa.large_string()),
            ("page_index", pa.int64()), ("width", pa.float64()), ("height", pa.float64()),
            ("text_source", pa.large_string()), ("ocr_status", pa.large_string()),
            ("char_count", pa.int64()), ("block_count", pa.int64())]),
        "pdf_blocks": pa.schema([
            ("block_id", pa.large_string()), ("parent_id", pa.large_string()),
            ("block_index", pa.int64()), ("bbox", pa.list_(pa.float64(), 4)),
            ("text", pa.large_string()), ("text_source", pa.large_string()),
            ("char_count", pa.int64())]),
        "pdf_tables": pa.schema([
            ("table_id", pa.large_string()), ("parent_id", pa.large_string()),
            ("table_index", pa.int64()), ("bbox", pa.list_(pa.float64(), 4)),
            ("n_rows", pa.int64()), ("n_cols", pa.int64()), ("cells_json", pa.large_string())]),
        "pdf_chunks": pa.schema([
            ("chunk_id", pa.large_string()), ("parent_id", pa.large_string()),
            ("chunk_index", pa.int64()), ("text", pa.large_string()),
            ("source_block_ids", pa.list_(pa.large_string())),
            ("embedding", pa.list_(pa.float32(), DEFAULT_EMBED_DIM))]),
        "pdf_failures": pa.schema([
            ("failure_id", pa.large_string()), ("scope", pa.large_string()),
            ("entity_id", pa.large_string()), ("page_id", pa.large_string()),
            ("parent_id", pa.large_string()), ("stage", pa.large_string()),
            ("failure_code", pa.large_string()), ("detail", pa.large_string())]),
    }


def _clean_lance_for_overwrite(uri: str) -> None:
    import shutil
    p = Path(uri)
    if p.exists():
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def _project(rows: list[Mapping[str, Any]], schema) -> list[dict]:
    names = [f.name for f in schema]
    return [{k: r.get(k) for k in names} for r in rows]


def write_pdf_table(rows: list[Mapping[str, Any]], uri: str, table: str, *, mode: str = "overwrite") -> None:
    """写一张 PDF 派生 Lance（真替换 overwrite；空表也写带 schema，供 golden 回读）。"""
    import lance
    import pyarrow as pa
    schema = _schemas()[table]
    if mode not in {"overwrite", "append"}:
        raise ValueError(f"unsupported PDF table mode: {mode}")
    if mode == "overwrite":
        _clean_lance_for_overwrite(uri)
    Path(uri).parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.Table.from_pylist(_project(list(rows or []), schema), schema=schema)
    lance.write_dataset(tbl, uri, mode=mode)


# ============================================================================
# 编排：run_two_layer_pdf —— 产 6 表 + golden run_result
# ============================================================================
# ============================================================================
# 算子绑定：task 声明 → 注册表实现（runner/op_ledger.py 记录声明 = 执行）
# ============================================================================
@dataclass(frozen=True)
class PdfOps:
    """一次运行绑定的 PDF 算子实现（模块级函数，可随 Ray UDF 闭包按引用序列化）。"""

    page_text: Callable[..., list[dict]] = _extract_text_layer_blocks
    page_ocr: Callable[..., tuple[list[dict], str]] = _ocr_page_blocks
    page_tables: Callable[..., tuple[list[dict], str | None]] = _extract_page_tables
    chunker: Callable[..., list[dict]] = chunk_blocks
    write_table: Callable[..., None] = write_pdf_table


# 没有 task 的调用（旧脚本、单测）按这条默认声明执行，与 tasks/pipeline_pdf_full_min_v1.json 的算子链相同。
DEFAULT_PDF_PIPELINE: tuple[dict[str, Any], ...] = (
    {"dj_ops": "pdf_parse_mapper", "category": "mapper"},
    {"dj_ops": "pdf_ocr_mapper", "category": "mapper"},
    {"dj_ops": "pdf_table_extract_mapper", "category": "mapper"},
    {"dj_ops": "text_chunk_mapper", "category": "mapper", "params": {"chunk_size": DEFAULT_CHUNK_SIZE}},
    {"dj_ops": "bge_vectorize_mapper", "category": "mapper", "params": {"dim": DEFAULT_EMBED_DIM}},
    {"dj_ops": "write_lance", "category": "sink"},
)
PDF_RUNNER_OPS = frozenset(s["dj_ops"] for s in DEFAULT_PDF_PIPELINE)


def _bound_embedder(fn: Callable[..., list[float]], params: Mapping[str, Any]) -> Callable[[str], list[float]]:
    """向量化实现绑定声明参数（dim / model_name / normalize）；emit_vector 等 sink 侧参数不传给模型。

    默认实现是真实 MiniLM-384 句向量（ops.vectorize_ops.dj_bge_vectorize_vec，缺库/模型 loud fail，非 stub）。"""
    import functools

    kw = {k: params[k] for k in ("dim", "model_name", "normalize") if k in params}
    kw.setdefault("dim", DEFAULT_EMBED_DIM)
    return functools.partial(fn, **kw)


def bind_pdf_pipeline(pipeline: Sequence[Mapping[str, Any]] | None = None, *, task_id: str | None = None,
                      embedder: Callable[[str], list[float]] | None = None, chunk_size: int | None = None,
                      enable_ocr: bool = True):
    """把声明的 PDF 算子链绑定到注册表实现，返回 (ops, embedder, chunk_size, ledger)。

    绑定顺序 = 执行器的数据流顺序：页文本层 → OCR 兜底 → 表格 → 分块 → 向量化 → 写表。
    调用方显式传 embedder（单测替身）时记为 variant=caller；显式 chunk_size 须与声明一致。
    """
    from registry import step_dj_ops
    from runner.op_ledger import OperatorDeclarationError, OperatorLedger, _origin_of

    if pipeline is not None:
        declared = [dict(s) for s in pipeline]
    else:  # 无 task：默认声明，分块大小取调用方给的值
        declared = [dict(s) for s in DEFAULT_PDF_PIPELINE]
        declared[3] = {**declared[3], "params": {"chunk_size": int(chunk_size or DEFAULT_CHUNK_SIZE)}}
    unknown = [step_dj_ops(s) for s in declared if step_dj_ops(s) not in PDF_RUNNER_OPS]
    if unknown:
        raise OperatorDeclarationError(f"PDF 两层执行器不支持声明的算子 {unknown}")
    ledger = OperatorLedger(declared, runner="two_layer_pdf", task_id=task_id,
                            declared_by="task" if pipeline is not None else "runner_default")
    params = {step_dj_ops(s): dict(s.get("params") or {}) for s in declared}
    page_text = ledger.resolve("pdf_parse_mapper", "pdf_page")
    page_ocr = ledger.resolve("pdf_ocr_mapper", "pdf_page") if enable_ocr else _ocr_page_blocks
    page_tables = ledger.resolve("pdf_table_extract_mapper", "pdf_page")
    chunker = ledger.resolve("text_chunk_mapper", "pdf_document")
    declared_chunk = int(params.get("text_chunk_mapper", {}).get("chunk_size", DEFAULT_CHUNK_SIZE))
    if chunk_size is not None and int(chunk_size) != declared_chunk:
        raise ValueError(f"--chunk-size {chunk_size} 与声明的 text_chunk_mapper.chunk_size {declared_chunk} 不一致")
    if embedder is None:
        embedder = _bound_embedder(ledger.resolve("bge_vectorize_mapper", "pdf_document"),
                                   params.get("bge_vectorize_mapper", {}))
    else:
        ledger.bind_declared("bge_vectorize_mapper", "pdf_document", _origin_of(embedder), variant="caller")
    write_table = ledger.resolve("write_lance", "pdf_tables")
    ops = PdfOps(page_text=page_text, page_ocr=page_ocr, page_tables=page_tables, chunker=chunker,
                 write_table=write_table)
    return ops, embedder, declared_chunk, ledger


def _out_uri(out_dir: str, table: str) -> str:
    return str(Path(out_dir) / f"{table}.lance")


def _source_id_of(row: Mapping[str, Any]) -> str:
    source_id = str(row.get("source_id") or row.get("sample_id") or row.get("object_id") or "").strip()
    # 冻结键缺失 → 用 file_path 的 basename 作 source_id（loud：合同要求 manifest 稳定键，
    # 此处仅退让保证不崩；正式 fixture 须带 sample_id/source_id）。
    return source_id or Path(str(row.get("file_path") or "")).name or str(row.get("file_path") or "")


def pdf_content_identity(rows: list[dict]) -> dict[str, Any]:
    """Opt-in content binding; run before timed processing, never silently substitute IDs."""
    files = []
    seen = set()
    for row in rows:
        sid = _source_id_of(row)
        if sid in seen:
            raise ValueError(f"duplicate PDF source ID: {sid}")
        seen.add(sid)
        path = Path(row["file_path"])
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        files.append({"source_id": sid, "bytes": path.stat().st_size, "sha256": h.hexdigest()})
    files.sort(key=lambda r: r["source_id"])
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {"sha256": digest, "files": files}


def _process_document(row: Mapping[str, Any], *, embedder: Callable[[str], list[float]], chunk_size: int,
                      ocr_dpi: int, ocr_lang: str, enable_ocr: bool, ops: PdfOps | None = None) -> dict[str, list[dict]]:
    ops = ops or PdfOps()
    file_path = str(row.get("file_path") or "")
    page_exts, doc_failure = extract_pdf_document(file_path, ocr_dpi=ocr_dpi, ocr_lang=ocr_lang, enable_ocr=enable_ocr,
                                                  ops=ops)
    return assemble_document(object_id=object_id_from_source(_source_id_of(row)), file_path=file_path,
                             page_extractions=page_exts, doc_failure=doc_failure,
                             embedder=embedder, chunk_size=chunk_size, chunker=ops.chunker)


UDF_MODES = ("actor_pool", "process")
DOCUMENT_ORDERS = ("input", "largest_first")


def _pdf_page_count(path: str) -> int:
    """Scheduling estimate only: page count from the PDF page tree (pypdfium2, a pdfplumber dependency).

    Unreadable files count 0; the document is still processed and reports its own failure as usual.
    pdfium is not thread-safe, so callers count serially (about 1.5 s per 2400 documents).
    """
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(path)
        try:
            return len(doc)
        finally:
            doc.close()
    except Exception:  # noqa: BLE001 - an estimate only; never changes what is processed
        return 0


def _balanced_dispatch_order(costs: Sequence[float], partitions: int) -> list[int]:
    """Row order that makes Daft's contiguous into_partitions split cost-balanced, heaviest partition first.

    Daft 0.7.2 on Ray splits N rows into consecutive chunks of ceil(N/P) rows (the last chunk shorter) and
    dispatches them in index order. Documents are packed largest-first into chunks of exactly that size
    (each to the least-loaded chunk with room); chunks are then emitted heaviest first, the short chunk last
    so the boundaries line up. If the split rule differs, only the balance changes, never the output.
    """
    import heapq
    import math

    n = len(costs)
    if n == 0:
        return []
    size = math.ceil(n / max(1, min(partitions, n)))
    bins = math.ceil(n / size)
    capacity = [size] * bins
    capacity[-1] = n - size * (bins - 1)
    members: list[list[int]] = [[] for _ in range(bins)]
    loads = [0.0] * bins
    heap = [(0.0, b) for b in range(bins)]
    for i in sorted(range(n), key=lambda i: (-costs[i], i)):
        load, b = heapq.heappop(heap)
        members[b].append(i)
        loads[b] = load + costs[i]
        if len(members[b]) < capacity[b]:
            heapq.heappush(heap, (loads[b], b))
    full = sorted(range(bins - 1), key=lambda b: (-loads[b], b))
    return [i for b in full + [bins - 1] for i in members[b]]


def _process_documents_on_ray(rows: list[dict], process_kwargs: dict[str, Any], object_partitions: int | None,
                              udf_concurrency: int | None, udf_mode: str = "actor_pool",
                              document_order: str = "input") -> tuple[list[dict], dict[str, Any]]:
    """每份文档一个 UDF 调用；按输入序号还原顺序，输出与串行相同。

    udf_mode="actor_pool"：固定数量的常驻进程 actor（concurrency），分区按派发时排入各 actor。
    udf_mode="process"：无状态行式 UDF，每个分区在独立子进程中执行，由 Ray 按空闲 CPU 动态派发分区；
    文档处理本身（_process_document）两种模式完全相同。
    document_order="largest_first"：只改调度——按页数把文档均衡装入分区、最重的分区先派发，
    避免长文档排在末尾成为单核拖尾；输出仍按输入序号还原。
    """
    if udf_mode not in UDF_MODES:
        raise ValueError(f"udf_mode must be one of {UDF_MODES}, got {udf_mode!r}")
    if document_order not in DOCUMENT_ORDERS:
        raise ValueError(f"document_order must be one of {DOCUMENT_ORDERS}, got {document_order!r}")
    if not rows:
        return [], {"runner": "daft_ray", "object_partitions": 0, "udf_concurrency": 0, "udf_mode": udf_mode,
                    "document_order": document_order}
    import daft
    from daft import DataType, col

    partitions = min(object_partitions or len(rows), len(rows))
    concurrency = min(udf_concurrency or 4, len(rows))  # 未指定时取保守起点，避免文档多时实例数超过核数

    def _one(value: str) -> str:
        item = json.loads(value)
        return json.dumps({"index": item["index"], "doc": _process_document(item["row"], **process_kwargs)})

    if udf_mode == "process":
        process_udf = daft.func(return_dtype=DataType.string(), use_process=True)(_one)
    else:
        @daft.udf(return_dtype=DataType.string(), concurrency=concurrency, use_process=True, batch_size=1)
        def process_udf(values):
            return [_one(value) for value in values.to_pylist()]

    order = list(range(len(rows)))
    if document_order == "largest_first":
        costs = [float(_pdf_page_count(str(row.get("file_path") or ""))) for row in rows]
        order = _balanced_dispatch_order(costs, partitions)
    df = daft.from_pydict({"_item": [json.dumps({"index": i, "row": rows[i]}) for i in order]})
    if partitions > 1:
        df = df.into_partitions(partitions)
    results = [json.loads(r["_doc"]) for r in df.with_column("_doc", process_udf(col("_item"))).select("_doc").to_pylist()]
    docs = [r["doc"] for r in sorted(results, key=lambda r: r["index"])]
    return docs, {"runner": "daft_ray", "object_partitions": partitions, "udf_mode": udf_mode,
                  "udf_concurrency": concurrency if udf_mode == "actor_pool" else None,
                  "document_order": document_order}


def run_two_layer_pdf(
    manifest_rows: Iterable[Mapping[str, Any]],
    out_dir: str,
    *,
    embedder: Callable[[str], list[float]] | None = None,
    chunk_size: int | None = None,
    ocr_dpi: int = 150,
    ocr_lang: str = "eng",
    enable_ocr: bool = True,
    use_ray: bool = False,
    object_partitions: int | None = None,
    udf_concurrency: int | None = None,
    udf_mode: str = "actor_pool",
    document_order: str = "input",
    document_batch_size: int | None = None,
    bind_content: bool = False,
    pipeline: Sequence[Mapping[str, Any]] | None = None,
    task_id: str | None = None,
) -> dict[str, Any]:
    """跑一批 PDF（manifest_rows: {source_id|sample_id, file_path}）→ 6 张 Lance 表 + golden run_result。

    返回 metrics + golden `check_golden` 消费的 run_result（lance_outputs / primary_output=pdf_chunks /
    parent_links / document_status_breakdown）。缺 fixture 不阻塞本函数（无输入即空表）。
    use_ray=True 时每份文档在独立进程的 UDF 实例中处理（pdfplumber 与解析都受 GIL 限制），结果与串行一致。
    """
    if document_batch_size is not None and (type(document_batch_size) is not int or document_batch_size < 1):
        raise ValueError("document_batch_size must be a positive integer")
    ops, emb, chunk_size, ledger = bind_pdf_pipeline(pipeline, task_id=task_id, embedder=embedder,
                                                     chunk_size=chunk_size, enable_ocr=enable_ocr)
    t0 = time.time()
    rows = [dict(row) for row in manifest_rows or []]
    identity_start = time.perf_counter()
    identity = pdf_content_identity(rows) if bind_content else None
    identity_s = time.perf_counter() - identity_start if bind_content else 0.0
    t0 += identity_s  # Only the opt-in hashing is outside elapsed; legacy manifest work remains inside.
    process_kwargs = {"embedder": emb, "chunk_size": chunk_size, "ocr_dpi": ocr_dpi, "ocr_lang": ocr_lang,
                      "enable_ocr": enable_ocr, "ops": ops}
    all_rows: dict[str, list[dict]] = {k: [] for k in
                                       ("media_objects", "pdf_pages", "pdf_blocks", "pdf_tables", "pdf_chunks", "pdf_failures")}
    source_ids = [_source_id_of(row) for row in rows]
    uris = {t: _out_uri(out_dir, t) for t in all_rows}
    counts = dict.fromkeys(all_rows, 0)
    status_breakdown: dict[str, int] = {}
    fail_breakdown: dict[str, int] = {}
    size = document_batch_size or max(len(rows), 1)
    max_batch_output_rows = 0
    batches = 0
    execution = {"runner": "daft_ray" if use_ray else "python"}
    for start in range(0, max(len(rows), 1), size):
        batch = rows[start:start + size]
        if use_ray:
            docs, execution = _process_documents_on_ray(batch, process_kwargs, object_partitions, udf_concurrency, udf_mode,
                                                        document_order)
        else:
            docs = [_process_document(row, **process_kwargs) for row in batch]
        for doc in docs:
            for k in all_rows:
                all_rows[k].extend(doc[k])
        for d in all_rows["media_objects"]:
            status = d["document_status"]
            status_breakdown[status] = status_breakdown.get(status, 0) + 1
        for failure in all_rows["pdf_failures"]:
            code = failure["failure_code"]
            fail_breakdown[code] = fail_breakdown.get(code, 0) + 1
        max_batch_output_rows = max(max_batch_output_rows, sum(map(len, all_rows.values())))
        for table, output_rows in all_rows.items():
            counts[table] += len(output_rows)
            ops.write_table(output_rows, uris[table], table, mode="overwrite" if batches == 0 else "append")
        batches += 1
        # Release derived rows before processing the next document batch.
        docs = None
        all_rows = {table: [] for table in all_rows}

    # input_fingerprint：按**冻结 source_id 集合**算（跨机稳定，不含运行时绝对路径）
    input_fp = hashlib.sha256(
        json.dumps(sorted(source_ids), ensure_ascii=False).encode("utf-8")).hexdigest()
    if identity is not None:
        input_fp = identity["sha256"]

    run_result = {
        "status": "ok",
        "fingerprints": {"input_fingerprint": input_fp},
        "lance_outputs": {
            "media_objects": uris["media_objects"], "pdf_pages": uris["pdf_pages"],
            "pdf_blocks": uris["pdf_blocks"], "pdf_tables": uris["pdf_tables"],
            "pdf_chunks": uris["pdf_chunks"], "pdf_failures": uris["pdf_failures"]},
        "primary_output": "pdf_chunks",  # 向量列 embedding[384] 在 chunks 表
        "parent_links": [
            {"name": "pdf_pages.parent_id->media_objects.object_id",
             "child": "pdf_pages", "child_key": "parent_id", "parent": "media_objects", "parent_key": "object_id"},
            {"name": "pdf_blocks.parent_id->pdf_pages.page_id",
             "child": "pdf_blocks", "child_key": "parent_id", "parent": "pdf_pages", "parent_key": "page_id"},
            {"name": "pdf_tables.parent_id->pdf_pages.page_id",
             "child": "pdf_tables", "child_key": "parent_id", "parent": "pdf_pages", "parent_key": "page_id"},
            {"name": "pdf_chunks.parent_id->media_objects.object_id",
             "child": "pdf_chunks", "child_key": "parent_id", "parent": "media_objects", "parent_key": "object_id"}],
    }
    metrics = {
        "n_documents": counts["media_objects"], "n_pages": counts["pdf_pages"],
        "n_blocks": counts["pdf_blocks"], "n_tables": counts["pdf_tables"],
        "n_chunks": counts["pdf_chunks"],
        "n_failures": counts["pdf_failures"],
        "document_status_breakdown": status_breakdown, "failure_breakdown": fail_breakdown,
        "total_e2e_s": round(time.time() - t0, 3), "run_result": run_result, "lance_outputs": uris,
        "execution": execution,
        "operator_execution": ledger.report(),
    }
    if document_batch_size is not None or bind_content:
        metrics["candidate"] = {"document_batch_size": document_batch_size, "batches": batches,
                                "max_batch_output_rows": max_batch_output_rows,
                                "memory_boundary": "derived rows per batch; manifest and one document can still be large",
                                "content_identity": identity, "identity_preflight_s": identity_s}
    return metrics
