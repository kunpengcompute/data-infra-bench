"""真实 PDF CPU 算子（pdf_parse / pdf_ocr / pdf_table）。

完全仿真业务口径：在真实 PDF 文件上做真实抽取，纯 CPU 负载（文本层解析、栅格化、
OCR 推理、表格几何分析），对 CPU 架构敏感，是 ARM vs x86 的有效 workload。

受 profile flag `real_pdf_ops` 门控（默认仍走 spec_stub 占位，保最小 smoke 套件不依赖
poppler/tesseract）。缺系统依赖（poppler-utils / tesseract）或 python 包时 **loud 失败**，
不静默退化，保证基准口径诚实。

单列链式数据流约定（pipeline_builder 逐算子把 current_field 传给下一步）。三个真实
算子之间走 **JSON envelope**（仍是 str→str，对 dispatch 透明），把每一步真实抽取的
文本**带下去**给装配步，杜绝 OCR 结果被丢弃：
- `pdf_parse_mapper(path)  -> env{path,body_text}`：pdfplumber 抽正文（真实解析负载），
  正文**存入 envelope**（不再丢弃），供装配步复用（省去重复 extract_text）。
- `pdf_ocr_mapper(env)     -> env{...,ocr_text}`：pdf2image 栅格化 + tesseract OCR（真实
  OCR 负载），OCR 文本**存入 envelope**（不再丢弃）；缺依赖时 honest skip（ocr_text=""）。
- `pdf_table_extract_mapper(env) -> text`：pdfplumber 抽表格 + **装配文档文本**（正文 + 表格），
  文本层为空的**扫描件用 ocr_text 兜底**（此时 OCR 是唯一文本来源）；输出纯文本供下游
  text_chunk / bge_vectorize / write_lance。裸路径直调（单算子测试）仍自抽文本层，自洽。

页数上限用于把 OCR/解析成本约束在可控范围（benchmark 取小批样本即可，不追求全文）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Callable

_OCR_SKIP_WARNED = False

# envelope 标记键：区分「首步收到的裸 PDF 路径」与「链中传递的 JSON envelope」。
_PDF_ENV_MARK = "__pdf_env__"


def _load_pdf_env(field: str) -> dict:
    """把上游字段解成 {path, body_text, ocr_text}。

    首步 parse 收到**裸 PDF 路径**；ocr/table 收到上一步 dump 的 **JSON envelope**。
    非 envelope（裸路径 / 直调单算子）→ 当作 path，正文/OCR 置空（下游自洽处理）。
    """
    if isinstance(field, str) and field.startswith("{") and _PDF_ENV_MARK in field:
        try:
            d = json.loads(field)
            if isinstance(d, dict) and d.get(_PDF_ENV_MARK):
                return {
                    "path": str(d.get("path", "") or ""),
                    "body_text": str(d.get("body_text", "") or ""),
                    "ocr_text": str(d.get("ocr_text", "") or ""),
                }
        except (ValueError, TypeError):
            pass
    return {"path": str(field or ""), "body_text": "", "ocr_text": ""}


def _dump_pdf_env(env: dict) -> str:
    """把 envelope 序列化成 JSON 字符串（ensure_ascii=False 保中文正文/OCR 文本）。"""
    return json.dumps(
        {
            _PDF_ENV_MARK: True,
            "path": env.get("path", ""),
            "body_text": env.get("body_text", ""),
            "ocr_text": env.get("ocr_text", ""),
        },
        ensure_ascii=False,
    )


def _missing(pkg: str, sys_pkg: str = "") -> RuntimeError:
    extra = f"；系统包：{sys_pkg}" if sys_pkg else ""
    return RuntimeError(
        f"real_pdf_ops 需要 python 包 `{pkg}`{extra}。"
        f"请在 benchmark 环境安装（见 scripts/data/setup_real_pdf.sh）。"
    )


def _warn_ocr_skipped(ex: Exception) -> None:
    """OCR 缺系统依赖时显式告警一次（honest skip，不静默假成功）。"""
    global _OCR_SKIP_WARNED
    if not _OCR_SKIP_WARNED:
        print(
            f"[pdf_ocr] SKIPPED: OCR 不可用（{type(ex).__name__}: {ex}）。"
            f"需 poppler-utils + tesseract;parse/table 仍真跑,OCR 成本计为 ~0。",
            file=sys.stderr,
            flush=True,
        )
        _OCR_SKIP_WARNED = True


def dj_pdf_parse_real(path: str, *, max_pages: int = 50, **_: object) -> str:
    """pdfplumber 抽取正文文本层（真实解析负载）；正文存入 envelope 带给下游。

    与 pdf_table 同用 pdfplumber（少一个依赖）；PM 口径偏好 pdfplumber/pymupdf。
    正文**不再丢弃**（此前 `_ = chars` 丢正文 + 下游 table 重抽 = 双跑 extract_text）：
    存入 envelope 供装配步复用，本步与 table 各出一次 pdfplumber，无冗余负载。
    """
    env = _load_pdf_env(path)
    p = env["path"]
    if not p or not os.path.exists(p):
        return _dump_pdf_env(env)
    try:
        import pdfplumber
    except ImportError as ex:
        raise _missing("pdfplumber") from ex
    parts: list[str] = []
    with pdfplumber.open(p) as pdf:
        for page in pdf.pages[: int(max_pages)]:
            t = page.extract_text() or ""
            if t:
                parts.append(t)
    env["body_text"] = "\n".join(parts).strip()
    return _dump_pdf_env(env)


def dj_pdf_ocr_real(
    path: str,
    *,
    max_pages: int = 5,
    dpi: int = 150,
    lang: str = "eng",
    **_: object,
) -> str:
    """pdf2image 栅格化 + tesseract OCR（真实 OCR 负载）；OCR 文本存入 envelope 带给下游。

    max_pages 默认仅前 5 页：OCR 是 PDF 链路最重的 CPU 步，约束页数把单文档成本
    控制在可比范围（cross-arch 看相对差距，不追求全文 OCR）。

    OCR 文本**不再丢弃**（此前 `_ = chars` + return path 把唯一文本来源扔了，扫描件
    因此静默丢内容）：存入 `ocr_text`，装配步在文本层为空时用它兜底。

    缺 OCR 系统依赖（poppler / tesseract，非 python 包）时按 PM 口径 **honest skip**：
    保留 envelope（ocr_text=""）+ stderr 显式告警，不静默假成功、不返回 stub；OCR 成本
    在 timing 上体现为 ~0（与真跑可区分）。真实 OCR bug（非缺依赖）仍抛出，不掩盖。
    """
    env = _load_pdf_env(path)
    p = env["path"]
    if not p or not os.path.exists(p):
        return _dump_pdf_env(env)
    try:
        from pdf2image import convert_from_path
        import pytesseract

        images = convert_from_path(p, dpi=int(dpi), first_page=1, last_page=int(max_pages))
        parts = [pytesseract.image_to_string(img, lang=lang) for img in images]
        env["ocr_text"] = "\n".join(t for t in parts if t).strip()
    except ImportError as ex:
        _warn_ocr_skipped(ex)  # python 包缺
    except Exception as ex:  # poppler/tesseract 二进制缺 → 运行时错误,标注 skipped
        msg = str(ex).lower()
        is_missing = type(ex).__name__ in {
            "PDFInfoNotInstalledError", "TesseractNotFoundError", "PDFPageCountError",
        } or any(k in msg for k in ("poppler", "tesseract", "not installed", "not found", "in path"))
        if is_missing:
            _warn_ocr_skipped(ex)
        else:
            raise  # 真实 OCR bug,不掩盖
    return _dump_pdf_env(env)


def dj_pdf_table_real(path: str, *, max_pages: int = 50, **_: object) -> str:
    """pdfplumber 抽表格 + **装配文档文本**（正文 + 表格），输出文本供下游 chunk/embed。

    文本来源优先级：① envelope 里 parse 已抽好的正文（复用，免重抽）；② envelope 缺正文
    （裸路径直调）时自抽文本层，保持单算子自洽；③ 文本层仍为空的**扫描件 → 用 envelope
    的 ocr_text 兜底**（此时 OCR 是唯一文本来源，此前被丢弃 = 内容静默丢失）。
    """
    env = _load_pdf_env(path)
    p = env["path"]
    if not p or not os.path.exists(p):
        return str(p)
    try:
        import pdfplumber
    except ImportError as ex:
        raise _missing("pdfplumber") from ex
    have_body = bool(env["body_text"].strip())      # 上游（parse）已带正文 → 免重抽
    self_body_parts: list[str] = []
    table_parts: list[str] = []
    n_tables = 0
    with pdfplumber.open(p) as pdf:
        for page in pdf.pages[: int(max_pages)]:
            if not have_body:                        # 裸路径直调：自抽文本层
                txt = page.extract_text() or ""
                if txt:
                    self_body_parts.append(txt)
            for tbl in page.extract_tables() or []:
                n_tables += 1
                for row in tbl:
                    table_parts.append(" ".join(c or "" for c in row))
    body = env["body_text"].strip() if have_body else "\n".join(self_body_parts).strip()
    if not body and env["ocr_text"].strip():         # 扫描件：文本层空 → OCR 兜底（唯一来源）
        body = env["ocr_text"].strip()
    parts = ([body] if body else []) + table_parts
    text = "\n".join(parts).strip()
    return text or f"[pdf_no_text:{Path(p).name}:tables={n_tables}]"


MapperFn = Callable[[str], str]

# 真实 PDF 算子注册表；由 real_pdf_ops 门控在 dispatch 处覆盖 spec_stub 占位。
PDF_REAL_MAPPER_REGISTRY: dict[str, MapperFn] = {
    "pdf_parse_mapper": dj_pdf_parse_real,
    "pdf_ocr_mapper": dj_pdf_ocr_real,
    "pdf_table_extract_mapper": dj_pdf_table_real,
}
