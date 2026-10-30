"""PDF fixture 登记 + 预检（纯逻辑）。

把「缺 fixture」变成**可验证前置**：PDF 深度 Golden 合同（configs/golden_acceptance.json
§10/§12.4）要求三类真实 fixture（text_layer / scanned_ocr / tables）齐全才可跑端到端 Golden。
本模块提供 schema 校验 + 基于**真实文件**计算 sha256/bytes/input_fingerprint + 三类覆盖判定，
**不造假样本、不手填冒充指纹**（sha256/bytes 一律从磁盘真算；manifest 若带冻结 sha256 则强制比对，
文件变化 → 指纹漂移 loud fail）。

CLI 见 scripts/validation/verify_pdf_fixtures.py（补 OCR 依赖探测 + readiness JSON + 退出码）。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

REQUIRED_CLASSES = ("text_layer", "scanned_ocr", "tables")
_REQUIRED_FIELDS = ("sample_id", "file_path", "license", "fixture_class")


def validate_entry(entry: Mapping[str, Any]) -> list[str]:
    """结构校验：必填非空 + fixture_class 合法。不碰磁盘。"""
    errors: list[str] = []
    for f in _REQUIRED_FIELDS:
        v = entry.get(f)
        if not isinstance(v, str) or not v.strip():
            errors.append(f"缺/空必填字段: {f}")
    fc = entry.get("fixture_class")
    if isinstance(fc, str) and fc not in REQUIRED_CLASSES:
        errors.append(f"非法 fixture_class: {fc!r}（仅 {list(REQUIRED_CLASSES)}）")
    return errors


def compute_file_facts(path: str) -> dict[str, Any]:
    """从**真实文件**算 {exists, bytes, sha256}；不存在 → exists=False。"""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return {"exists": False, "bytes": 0, "sha256": None}
    data = p.read_bytes()
    return {"exists": True, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def entry_readiness(
    entry: Mapping[str, Any], *, resolve: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """单条登记的就绪判定：结构 + 文件存在/非空 + 指纹漂移（若带冻结 sha256）。

    sha256/bytes 一律从磁盘真算；entry 若带 `sha256`（冻结锁），实测 != 冻结 → 指纹漂移错。
    手填错的 sha256 无法冒充：实测总会与之不符而报错。
    """
    errors = validate_entry(entry)
    raw_path = str(entry.get("file_path") or "")
    resolved = resolve(raw_path) if (resolve and raw_path) else raw_path
    facts = compute_file_facts(resolved) if raw_path else {"exists": False, "bytes": 0, "sha256": None}
    if raw_path:
        if not facts["exists"]:
            errors.append(f"文件不存在: {resolved}")
        elif facts["bytes"] == 0:
            errors.append(f"文件为空: {resolved}")
    frozen = entry.get("sha256")
    if frozen and facts["sha256"] and str(frozen) != facts["sha256"]:
        errors.append(f"sha256 指纹漂移: 登记 {frozen} != 实测 {facts['sha256']}（文件已变化/冒充）")
    return {
        "sample_id": entry.get("sample_id"), "file_path": raw_path, "resolved_path": resolved,
        "fixture_class": entry.get("fixture_class"), "license": entry.get("license"),
        "sha256": facts["sha256"], "bytes": facts["bytes"], "exists": facts["exists"],
        "errors": errors,
    }


def _valid(results: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in results if not r.get("errors")]


def coverage(results: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """按 fixture_class 统计**无错**条目数（broken 条目不计入覆盖）。"""
    counts: dict[str, int] = {c: 0 for c in REQUIRED_CLASSES}
    for r in _valid(results):
        fc = r.get("fixture_class")
        if fc in counts:
            counts[fc] += 1
    return counts


def input_fingerprint(results: Iterable[Mapping[str, Any]]) -> str:
    """基于真实内容的集合指纹 = sha256(sorted[(sample_id, sha256, bytes)])，仅含无错条目。

    与 runner 的 source_id 级 input_fingerprint 互补（此处内容级，供 fixture 锁）。
    """
    items = sorted(
        (str(r.get("sample_id")), str(r.get("sha256")), int(r.get("bytes") or 0))
        for r in _valid(results))
    return hashlib.sha256(json.dumps(items, ensure_ascii=False).encode("utf-8")).hexdigest()


def build_readiness(
    manifest_entries: Iterable[Mapping[str, Any]],
    *,
    ocr_available: bool,
    ocr_deps: Mapping[str, Any] | None = None,
    resolve: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """汇总三类 fixture 就绪度（machine-readable，供三类 PDF Golden 直接消费）。

    ready = 无任何条目错 且 三类各 ≥1 且（有 scanned_ocr 则 OCR 依赖在场）。
    ocr_available 由调用方（CLI）探测依赖后传入，便于单测注入。
    """
    results = [entry_readiness(e, resolve=resolve) for e in (manifest_entries or [])]
    cov = coverage(results)
    missing = [c for c in REQUIRED_CLASSES if cov.get(c, 0) == 0]

    errors: list[str] = []
    for r in results:
        for e in r["errors"]:
            errors.append(f"[{r.get('sample_id') or r.get('file_path')}] {e}")
    for c in missing:
        errors.append(f"缺类别 fixture: {c}（三类各须至少一份）")
    # scanned_ocr 已登记但 OCR 依赖缺 → 无法跑 OCR 路径，判不就绪
    if cov.get("scanned_ocr", 0) > 0 and not ocr_available:
        errors.append("已登记 scanned_ocr 但 OCR 依赖不可用（poppler/tesseract 缺）")
    # 三类齐全后 OCR 依赖亦为端到端前提（scanned 类必跑 OCR）
    if not missing and not ocr_available:
        errors.append("三类齐全但 OCR 依赖不可用（端到端 Golden 需 poppler/tesseract）")

    return {
        "ready": not errors,
        "classes_present": cov,
        "missing_classes": missing,
        "ocr_available": bool(ocr_available),
        "ocr_deps": dict(ocr_deps or {}),
        "input_fingerprint": input_fingerprint(results),
        "n_fixtures": len(results),
        "fixtures": [{k: r[k] for k in
                      ("sample_id", "file_path", "resolved_path", "fixture_class", "license",
                       "sha256", "bytes", "exists", "errors")} for r in results],
        "errors": errors,
    }


def load_manifest_jsonl(path: str) -> list[dict]:
    """读 jsonl（空文件 → 空列表；坏行 loud raise）。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"fixture manifest 不存在: {path}")
    rows: list[dict] = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as ex:
            raise ValueError(f"manifest 第 {i} 行非法 JSON: {ex}") from ex
    return rows
