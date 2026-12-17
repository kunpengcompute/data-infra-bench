"""
Canonical 输入契约工具（媒体 / 文本统一）。

锁定 canonical Lance 迁移的输入契约原语，**纯 stdlib、与 daft/DJ/lance 解耦**，
便于在不装 Daft/DJ/媒体依赖的环境中单测验证。

提供：
- content_fingerprint(rows)   : 整表内容指纹（T12），按 sample_id 排序，顺序无关。
- checksum_rollup(rows)       : 文件内容集合 rollup（与 check_media_parity 同口径）。
- resolve_file_path(root,rel) : rel_path + fixture_root → 绝对路径（T13），不绑某台机器。
- map_modality_keys(row[,m])  : canonical file_path → video_path/audio_path/image_path（T15）。
- build_mirror_metadata(...)  : DJ JSONL mirror 的同源 sidecar（T14），防 Lance↔JSONL 漂移。
- load_required_fields()/validate_row(row) : 按 schema 校验必填与格式（T11）。

契约 schema：configs/input_contracts/canonical_lance_media.schema.json
契约定义见 configs/ 下的验收配置；

"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = _REPO_ROOT / "configs" / "input_contracts" / "canonical_lance_media.schema.json"

# 字段分隔（unit/record separator），避免 "a"+"b" 与 "ab" 撞指纹
_FS = "\x1f"
_RS = b"\x1e"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# modality → 算子期望的输入 key（loader 字段映射层 T15）
_MODALITY_KEY = {
    "video": "video_path",
    "audio": "audio_path",
    "image": "image_path",
}


def _row_id(row: Mapping[str, Any]) -> str:
    return str(row["sample_id"])


def content_fingerprint(rows: Iterable[Mapping[str, Any]]) -> str:
    """整表内容指纹（T12）。

    算法（与文本 Lance 共用，digest 层统一）：
        sha256( 按 sample_id 升序，逐行拼接 sample_id|rel_path|sha256|bytes )
    顺序无关（先排序），只反映内容集合；两机/两引擎同源 → 同指纹。
    """
    h = hashlib.sha256()
    for r in sorted(rows, key=_row_id):
        rec = _FS.join((
            str(r["sample_id"]),
            str(r["rel_path"]),
            str(r["sha256"]),
            str(int(r["bytes"])),
        ))
        h.update(rec.encode("utf-8"))
        h.update(_RS)
    return h.hexdigest()


def checksum_rollup(rows: Iterable[Mapping[str, Any]]) -> str:
    """文件内容集合 rollup：sha256(concat sorted file shas)。

    **必须与** scripts/data/build_file_manifest_dataset.py 和
    scripts/validation/check_media_parity.py 的 rollup 逐字节一致（二者都是
    `for s in sorted(shas): h.update(s.encode())`，**无分隔符**）——否则 T4 的
    「canonical Lance rollup == 现有 manifest rollup」同源校验会假阴性。
    sha256 定长 64-hex，无需分隔符即可保证无歧义；与路径/顺序无关，只看内容集合。
    """
    h = hashlib.sha256()
    for sha in sorted(str(r["sha256"]) for r in rows):
        h.update(sha.encode())
    return h.hexdigest()


def resolve_file_path(fixture_root: str | os.PathLike, rel_path: str) -> str:
    """fixture_root + rel_path → 规范化绝对路径（T13）。

    可复现性靠 fixture_root + rel_path + sha256，不靠入库的绝对路径；
    跨机（ARM/x86 根目录不同）只换 fixture_root，rel_path/sha256 不变。
    不解析符号链接、不要求文件存在（仅做路径拼接规范化）。
    """
    return os.path.normpath(os.path.join(os.fspath(fixture_root), rel_path))


def map_modality_keys(row: Mapping[str, Any], modality: str | None = None) -> dict[str, Any]:
    """canonical 行 → 给算子的输入字段（T15）。

    在不改各 ops 字段的前提下，把 canonical file_path 同时暴露为模态 key：
    video→video_path、audio→audio_path、image→image_path（均保留 file_path）。
    pdf/ad 等无专用 key 的模态只保留 file_path。
    """
    out = dict(row)
    mod = modality or row.get("modality")
    fp = row.get("file_path")
    if fp is not None:
        out["file_path"] = fp
        key = _MODALITY_KEY.get(str(mod))
        if key:
            out[key] = fp
    return out


def build_mirror_metadata(
    *,
    source_lance_path: str | os.PathLike,
    dataset_fingerprint: str,
    row_count: int,
    rollup: str,
    source_lance_version: str | None = None,
    exported_at: str | None = None,
) -> dict[str, Any]:
    """DJ JSONL mirror 的同源 sidecar（T14），防"同名其实不同源"。

    导出 mirror 时写出，校验/对比时核对：dataset_fingerprint 与源 Lance 的
    input_fingerprint 一致、row_count/rollup 一致，才认定 mirror 与 Lance 同源。
    """
    return {
        "source_lance_path": os.fspath(source_lance_path),
        "source_lance_version": source_lance_version,
        "dataset_fingerprint": dataset_fingerprint,
        "exported_at": exported_at or datetime.now(timezone.utc).isoformat(),
        "row_count": int(row_count),
        "checksum_rollup": rollup,
    }


def mirror_is_same_source(mirror_meta: Mapping[str, Any], lance_fingerprint: str,
                          lance_row_count: int, lance_rollup: str) -> bool:
    """校验 mirror sidecar 与源 Lance 同源（T14 配套）。"""
    return (
        mirror_meta.get("dataset_fingerprint") == lance_fingerprint
        and int(mirror_meta.get("row_count", -1)) == int(lance_row_count)
        and mirror_meta.get("checksum_rollup") == lance_rollup
    )


def check_lance_mirror_parity(
    lance_rows: Iterable[Mapping[str, Any]],
    mirror_rows: Iterable[Mapping[str, Any]],
    sidecar: Mapping[str, Any] | None = None,
) -> list[str]:
    """canonical Lance 行集合 ↔ DJ JSONL mirror 行集合 同源判定（T4 纯核）。

    lance/jsonl 的读盘由调用方完成，本函数只做纯比对，返回分歧列表
    （空=同源）。判定项：
      - row_count 一致；
      - sample_id 集合一致（逐样本可追溯，不只是数量）；
      - content_fingerprint 一致（内容集合指纹，T12）；
      - checksum_rollup 一致（文件内容 rollup，与 file_manifest 同口径）；
      - 若给 sidecar：sidecar.dataset_fingerprint/row_count/checksum_rollup 与实际 Lance 一致（T14）。
    """
    lance_rows = list(lance_rows)
    mirror_rows = list(mirror_rows)
    errors: list[str] = []

    if len(lance_rows) != len(mirror_rows):
        errors.append(f"row_count mismatch: lance={len(lance_rows)} mirror={len(mirror_rows)}")

    lance_ids = {str(r.get("sample_id")) for r in lance_rows}
    mirror_ids = {str(r.get("sample_id")) for r in mirror_rows}
    if lance_ids != mirror_ids:
        only_l = sorted(lance_ids - mirror_ids)[:5]
        only_m = sorted(mirror_ids - lance_ids)[:5]
        errors.append(f"sample_id set mismatch: only_in_lance={only_l} only_in_mirror={only_m}")

    l_fp = content_fingerprint(lance_rows)
    m_fp = content_fingerprint(mirror_rows)
    if l_fp != m_fp:
        errors.append(f"input_fingerprint mismatch: lance={l_fp} mirror={m_fp}")

    l_rollup = checksum_rollup(lance_rows)
    if checksum_rollup(mirror_rows) != l_rollup:
        errors.append("checksum_rollup mismatch: lance vs mirror")

    if sidecar is not None and not mirror_is_same_source(
        sidecar, l_fp, len(lance_rows), l_rollup
    ):
        errors.append(
            "sidecar not same-source as lance: "
            f"sidecar(fp={sidecar.get('dataset_fingerprint')}, "
            f"rows={sidecar.get('row_count')}, rollup={sidecar.get('checksum_rollup')}) "
            f"vs lance(fp={l_fp}, rows={len(lance_rows)}, rollup={l_rollup})"
        )

    return errors


def load_required_fields(schema_path: Path | None = None) -> list[str]:
    """从契约 schema 读必填字段（单一事实来源，T11）。"""
    p = schema_path or SCHEMA_PATH
    with open(p, encoding="utf-8") as f:
        return list(json.load(f).get("required", []))


def validate_row(row: Mapping[str, Any], schema_path: Path | None = None) -> list[str]:
    """按 schema 校验单行：必填齐全 + sha256/fingerprint 格式 + bytes 非负。

    返回错误信息列表（空=通过）。轻量 stdlib 校验，不引 jsonschema。
    """
    errors: list[str] = []
    for k in load_required_fields(schema_path):
        if k not in row or row[k] in (None, ""):
            errors.append(f"missing required field: {k}")
    sha = row.get("sha256")
    if sha is not None and not _SHA256_RE.match(str(sha)):
        errors.append(f"sha256 not 64-hex: {sha!r}")
    fp = row.get("input_fingerprint")
    if fp is not None and not _SHA256_RE.match(str(fp)):
        errors.append(f"input_fingerprint not 64-hex: {fp!r}")
    b = row.get("bytes")
    if b is not None:
        try:
            if int(b) < 0:
                errors.append(f"bytes negative: {b}")
        except (TypeError, ValueError):
            errors.append(f"bytes not int: {b!r}")
    mod = row.get("modality")
    if mod is not None and mod not in ("image", "audio", "video", "pdf", "ad"):
        errors.append(f"unknown modality: {mod!r}")
    return errors
