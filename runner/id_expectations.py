"""按冻结的源文档 ID 核对去重结果与 fixture 期望（build_text_neardup_fixture.py 生成）。

纯函数，不依赖 daft/lance：golden_extract 从 Lance 产物取 ID 列后调用，
scripts/validation/check_neardup_expected.py 对 DJ 的导出 JSONL 调用。
产物可能因下游切块出现同一 ID 多行，按去重后的 ID 集合比较。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

_SAMPLE = 20


def load_expected(path: str | Path) -> dict[str, Any]:
    expected = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("id_field", "expected_kept_ids", "expected_dropped_ids"):
        if key not in expected:
            raise ValueError(f"expected file {path} lacks {key!r}")
    return expected


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_expected_hash(expected_path: str | Path, manifest_path: str | Path) -> str | None:
    """期望文件必须与 fixture manifest 记录的 sha256 一致；返回错误描述，一致时返回 None。

    输入 Lance 的指纹不覆盖期望文件，单改期望文件不会改变输入指纹，故单独校验。
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    recorded = manifest.get("expected_sha256")
    if not recorded:
        return f"fixture manifest {manifest_path} lacks expected_sha256"
    actual = file_sha256(expected_path)
    if actual != recorded:
        return f"expected file {expected_path} sha256 {actual[:16]}… != manifest {recorded[:16]}…"
    return None


def compare_kept_ids(expected: Mapping[str, Any], kept_ids: Iterable[Any]) -> dict[str, Any]:
    kept = {int(i) for i in kept_ids if i is not None}
    want = {int(i) for i in expected["expected_kept_ids"]}
    drop = {int(i) for i in expected["expected_dropped_ids"]}
    missing = sorted(want - kept)
    should_be_dropped = sorted(kept & drop)
    unknown = sorted(kept - want - drop)
    return {
        "ok": not (missing or should_be_dropped or unknown),
        "expected_kept": len(want),
        "expected_dropped": len(drop),
        "observed_kept": len(kept),
        "missing_expected_kept": len(missing),
        "kept_but_expected_dropped": len(should_be_dropped),
        "unknown_ids": len(unknown),
        "samples": {"missing_expected_kept": missing[:_SAMPLE],
                    "kept_but_expected_dropped": should_be_dropped[:_SAMPLE],
                    "unknown_ids": unknown[:_SAMPLE]},
    }
