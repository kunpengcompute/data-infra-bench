#!/usr/bin/env python3
"""PDF fixture 预检门禁：三类真实 fixture 就绪度校验（PDF 深度 Golden §10/§12.4 前置）。

把「缺 fixture」变成**可验证前置**，不是假装 PDF 深度已完成：
- 校验 text_layer / scanned_ocr / tables 三类各至少一份；
- 文件存在、非空、许可非空、类别合法；
- 基于**真实文件**输出每份 sha256/bytes/input_fingerprint（不手填冒充；带冻结 sha256 则强制比对）；
- 探测 OCR 路径依赖（pdfplumber / pdf2image / pytesseract + poppler(pdfinfo) + tesseract）；
- 缺类别 / 指纹漂移 / 文件缺失 / 空许可 / 非法类别 → **non-zero loud fail**；
- 输出 machine-readable readiness JSON，供后续三类 PDF Golden 直接使用。

用法::

    python scripts/validation/verify_pdf_fixtures.py \\
        --manifest fixtures/media/pdf_fixture_manifest.jsonl \\
        --out $OUT/pdf_fixture_readiness.json
    echo $?   # 0=就绪；3=未就绪(loud fail)

manifest 每行 JSON（数据侧登记；sha256/bytes 留空由本脚本真算，或冻结后强制比对）::

    {"sample_id":"pdf_text_0001","file_path":"fixtures/media/pdf/real_text.pdf",
     "license":"CC-BY-4.0","fixture_class":"text_layer"}
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _probe_ocr_deps() -> tuple[dict, bool]:
    """探测 OCR 路径依赖（python 包 + 系统二进制）。返回 (明细, 全部就绪)。"""
    def _importable(mod: str) -> bool:
        import importlib.util
        return importlib.util.find_spec(mod) is not None

    deps = {
        "pdfplumber": _importable("pdfplumber"),
        "pdf2image": _importable("pdf2image"),
        "pytesseract": _importable("pytesseract"),
        "poppler_pdfinfo": shutil.which("pdfinfo") is not None,
        "tesseract": shutil.which("tesseract") is not None,
    }
    return deps, all(deps.values())


def _resolver(root: str | None):
    from paths import resolve_data_path

    def resolve(rel: str) -> str:
        p = Path(rel)
        if p.is_absolute():
            return str(p)
        try:
            return str(resolve_data_path(rel))
        except Exception:
            base = Path(root) if root else _REPO_ROOT
            return str(base / rel)

    return resolve


def main() -> int:
    ap = argparse.ArgumentParser(description="PDF fixture readiness preflight (deep golden §10)")
    ap.add_argument("--manifest", default="configs/pdf_fixture_manifest.jsonl")
    ap.add_argument("--out", default=None, help="readiness JSON 输出路径（默认只打印）")
    ap.add_argument("--root", default=os.environ.get("VOLC_DE_BENCH_ROOT"),
                    help="解析 manifest 相对 file_path 的根（默认 $VOLC_DE_BENCH_ROOT）")
    args = ap.parse_args()

    from runner.pdf_fixture_registry import build_readiness, load_manifest_jsonl

    mpath = Path(args.manifest)
    if not mpath.is_absolute():
        mpath = _REPO_ROOT / args.manifest
    try:
        entries = load_manifest_jsonl(str(mpath))
    except (FileNotFoundError, ValueError) as ex:
        print(f"[pdf-fixture] ❌ manifest 读取失败: {ex}", file=sys.stderr)
        return 3

    ocr_deps, ocr_available = _probe_ocr_deps()
    readiness = build_readiness(entries, ocr_available=ocr_available, ocr_deps=ocr_deps,
                                resolve=_resolver(args.root))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(readiness, ensure_ascii=False, indent=2), encoding="utf-8")

    cov = readiness["classes_present"]
    print(f"[pdf-fixture] 类别覆盖: {cov}  缺: {readiness['missing_classes'] or '无'}")
    print(f"[pdf-fixture] OCR 依赖: {ocr_deps}  可用={ocr_available}")
    print(f"[pdf-fixture] input_fingerprint: {readiness['input_fingerprint']}")
    for fx in readiness["fixtures"]:
        tag = "OK" if not fx["errors"] else f"FAIL {fx['errors']}"
        print(f"[pdf-fixture]   [{fx['fixture_class']}] {fx['sample_id']} "
              f"sha256={(fx['sha256'] or '-')[:12]} bytes={fx['bytes']} -> {tag}")
    if readiness["errors"]:
        print("[pdf-fixture] 未就绪：")
        for e in readiness["errors"]:
            print(f"  ❌ {e}")
        print(f"[pdf-fixture] ❌ NOT READY（缺三类 fixture / 指纹漂移 / 依赖缺）。"
              f"就绪 JSON: {args.out or '(未写)'}")
        return 3
    print(f"[pdf-fixture] ✅ READY：三类齐全 + 文件/许可/指纹校验通过 + OCR 依赖在场。"
          f"就绪 JSON: {args.out or '(未写)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
