"""fixture bundle 冻结：仓库内冻结记录是唯一权威，运行与 golden 都按它校验整套输入文件。

fixture 目录里的 manifest / expected / 指纹 sidecar 都在仓库外，可能被一起改掉；只有提交在
仓库里的冻结记录（configs/fixture_freeze/<fixture_id>.json）能证明“这次用的就是冻结的那一份”。

组成项（任一不符即拒绝）：
  lance_content_fingerprint  Lance 全部行的内容指纹（content_fingerprint_generic，含 source_doc_id）
  lance_rows                 行数
  jsonl_sha256               DJ 读的 JSONL mirror 字节哈希
  manifest_sha256            fixture manifest 字节哈希
  expected_sha256            按 ID 期望文件字节哈希
一致性（不入哈希，但必须成立）：
  JSONL 内容指纹 == Lance 内容指纹（两引擎同源）
  sidecar dataset_fingerprint == Lance 内容指纹（golden input_fingerprint 来自它；sidecar 含导出时间戳，故不按字节哈希）
  manifest.expected_sha256 == expected_sha256
bundle_sha256 = sha256(canonical json {fixture_id, components})。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

COMPONENT_KEYS = ("lance_content_fingerprint", "lance_rows", "jsonl_sha256", "manifest_sha256", "expected_sha256")
FILE_KEYS = ("lance", "jsonl_mirror", "manifest", "expected", "fingerprint_sidecar")
_REPO_ROOT = Path(__file__).resolve().parents[1]


class FixtureBundleError(RuntimeError):
    """冻结值缺失或组成项不符：正式运行 / golden 必须拒绝。"""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle_hash(fixture_id: str, components: Mapping[str, Any]) -> str:
    payload = json.dumps({"fixture_id": fixture_id, "components": dict(components)}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_record(record_path: str | Path) -> dict[str, Any]:
    p = Path(record_path)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    record = json.loads(p.read_text(encoding="utf-8"))
    missing = [k for k in ("fixture_id", "files") if not record.get(k)]
    if missing or any(k not in record["files"] for k in FILE_KEYS):
        raise FixtureBundleError(f"freeze record {p} malformed: needs fixture_id and files.{FILE_KEYS}")
    return record


def _resolve(rel: str, root: str | Path | None) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    if root is None:
        from paths import resolve_data_path
        return Path(resolve_data_path(rel))
    return Path(root) / p


def compute_bundle(record: Mapping[str, Any], root: str | Path | None = None) -> dict[str, Any]:
    """按冻结记录列出的文件，从磁盘真实内容重新计算组成项与一致性检查（不读任何已存哈希）。"""
    import lance

    from runner.input_fingerprint import content_fingerprint_generic

    files = {k: _resolve(record["files"][k], root) for k in FILE_KEYS}
    absent = [k for k, p in files.items() if not p.exists()]
    if absent:
        raise FixtureBundleError(f"fixture {record['fixture_id']} files missing: "
                                 + ", ".join(f"{k}={files[k]}" for k in absent))
    rows = lance.dataset(str(files["lance"])).to_table().to_pylist()
    lance_fp = content_fingerprint_generic(rows)
    with open(files["jsonl_mirror"], encoding="utf-8") as f:
        jsonl_fp = content_fingerprint_generic(json.loads(line) for line in f if line.strip())
    manifest = json.loads(files["manifest"].read_text(encoding="utf-8"))
    sidecar = json.loads(files["fingerprint_sidecar"].read_text(encoding="utf-8"))
    components = {
        "lance_content_fingerprint": lance_fp,
        "lance_rows": len(rows),
        "jsonl_sha256": _sha256_file(files["jsonl_mirror"]),
        "manifest_sha256": _sha256_file(files["manifest"]),
        "expected_sha256": _sha256_file(files["expected"]),
    }
    consistency = {
        "jsonl_content_matches_lance": jsonl_fp == lance_fp,
        "sidecar_fingerprint_matches_lance": sidecar.get("dataset_fingerprint") == lance_fp,
        "manifest_expected_sha256_matches": manifest.get("expected_sha256") == components["expected_sha256"],
    }
    return {"fixture_id": record["fixture_id"], "components": components, "consistency": consistency,
            "bundle_sha256": bundle_hash(record["fixture_id"], components)}


def verify(record: Mapping[str, Any], computed: Mapping[str, Any]) -> list[str]:
    """对照仓库冻结记录，返回违规列表（空 = 通过）。冻结值缺失本身就是违规。"""
    errors: list[str] = []
    frozen = record.get("components")
    if record.get("status") != "frozen" or not frozen or not record.get("bundle_sha256"):
        errors.append(f"fixture {record['fixture_id']} has no frozen value in the repo "
                      f"(status={record.get('status')!r}); build once, then run "
                      "scripts/data/freeze_fixture_bundle.py --write and commit the record")
        frozen = {}
    for key in COMPONENT_KEYS:
        if frozen and frozen.get(key) != computed["components"][key]:
            errors.append(f"{key}: frozen {str(frozen.get(key))[:16]}… != actual {str(computed['components'][key])[:16]}…")
    if frozen and record.get("bundle_sha256") != bundle_hash(record["fixture_id"], frozen):
        errors.append("freeze record bundle_sha256 does not match its own components (record edited by hand?)")
    for name, ok in computed["consistency"].items():
        if not ok:
            errors.append(f"consistency check failed: {name}")
    return errors


def enforce_for_task(task: Mapping[str, Any], *, allow_unfrozen: bool = False,
                     root: str | Path | None = None) -> dict[str, Any] | None:
    """task.input.bundle_freeze 声明了冻结记录时：校验通过才放行，并返回写进 run 结果的记录。

    allow_unfrozen 只给冻结前的本地调试用：放行但记 verified=false，golden 仍会拒绝。
    """
    record_path = (task.get("input") or {}).get("bundle_freeze")
    if not record_path:
        return None
    record = load_record(record_path)
    computed = compute_bundle(record, root)
    errors = verify(record, computed)
    info = {"freeze_record": str(record_path), "fixture_id": record["fixture_id"],
            "bundle_sha256": computed["bundle_sha256"], "verified": not errors, "errors": errors}
    if errors and not allow_unfrozen:
        raise FixtureBundleError("fixture bundle refused: " + "; ".join(errors))
    return info
