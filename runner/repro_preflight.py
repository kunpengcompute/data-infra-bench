"""P5-A 跨机可复现预检（纯逻辑）。

只关闭 **input parity / env 一致 / git SHA·clean** 三项正式验证门禁；**不跑 pipeline、不产性能数、
不改 scale_freeze、不动 unblock_perf**。P5-A 通过 ≠ 正式 perf 解封。

两个入口（CLI 见 scripts/validation/preflight_repro.py）：
- **每机采集** → 结构化 preflight manifest：git SHA/clean、perf_env_fingerprint、11 Core 各自
  freeze sidecar 路径+内容摘要+内容、arch/时间/采集命令版本。
- **两机汇总校验**：两机须同一 SHA 且均 clean；env 硬匹配一致；每条 Core 复用
  `scale_freeze.compare_sidecars` 验 files/bytes/sha256 rollup/rows/partition。Lance 输入另以
  schema + 行数 + 各列逻辑内容哈希判同源：Lance 文件布局不同只作为报告告警，不把同源数据
  误判为输入漂移；缺 sidecar / 逻辑内容不一致 / 环境硬不一致 / dirty tree / SHA 不同 →
  non-zero loud fail。

纯函数（compare 用注入的 env_diff_fn，可单测；不 import 采集脚本）。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping

CMD_VERSION = "p5a-repro.v2"
SIDECAR_DIR_REL = "fixtures/frozen"
SIDECAR_SUFFIX = ".scale.freeze.json"
_PHYSICAL_LANCE_SIDECARE_KEYS = ("files", "bytes", "sha256_rollup", "partition_spec")


def core_pipelines(classification: Mapping[str, Any]) -> list[str]:
    return list(classification.get("core_business") or [])


def sidecar_rel_path(pipeline: str) -> str:
    return f"{SIDECAR_DIR_REL}/{pipeline}{SIDECAR_SUFFIX}"


def _canonical_digest(obj: Any) -> str:
    """内容摘要 = sha256(规范化 JSON)；同内容跨机同摘要（键排序、无空白差异）。"""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _jsonable_value(value: Any) -> Any:
    """把 Arrow ``to_pylist`` 值规整成跨机稳定的 JSON 值。

    二进制值必须显式十六进制化，避免 ``str(bytes)`` 随表示细节漂移；其他 Arrow 标量大多
    已是 JSON 原生类型，时间类等少数对象以 ``str`` 固定表示。
    """
    if isinstance(value, bytes):
        return {"$bytes_hex": value.hex()}
    if isinstance(value, dict):
        return {str(key): _jsonable_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_value(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value):
            return {"$float": "nan"}
        if math.isinf(value):
            return {"$float": "inf" if value > 0 else "-inf"}
        return value
    if value is None or isinstance(value, (bool, int, str)):
        return value
    return {"$str": str(value)}


def _update_value_digest(hasher: Any, value: Any) -> None:
    """以长度前缀写入一个值，避免相邻 JSON 串拼接产生歧义。"""
    payload = json.dumps(
        _jsonable_value(value), sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    hasher.update(len(payload).to_bytes(8, "big"))
    hasher.update(payload)


def lance_logical_fingerprint(input_path: str) -> dict[str, Any]:
    """流式度量 Lance 逻辑内容，不以目录文件字节或 fragment 布局判断同源。

    结果包括有序 schema、总行数和每列按行序的哈希。批次边界不参与哈希，因此两边不同
    fragment/压缩布局但相同表内容会一致；列名、类型、列顺序、行序或任一单元格不同都会
    改变 ``dataset_sha256``。本函数刻意不使用 ``to_table()``，避免把大表整体读进内存。
    """
    try:
        import lance
    except Exception as exc:  # pragma: no cover - 依赖错误由真实采集路径覆盖
        return {"status": "error", "error": f"无法导入 lance: {type(exc).__name__}: {exc}"}

    try:
        dataset = lance.dataset(input_path)
        schema = dataset.schema
        fields = [
            {"name": field.name, "type": str(field.type), "nullable": bool(field.nullable)}
            for field in schema
        ]
        column_hashes = {field["name"]: hashlib.sha256() for field in fields}
        rows = 0
        batches = 0
        for batch in dataset.scanner(batch_size=8_192).to_batches():
            batches += 1
            rows += batch.num_rows
            for field, column in zip(fields, batch.columns):
                digest = column_hashes[field["name"]]
                for value in column.to_pylist():
                    _update_value_digest(digest, value)
        column_sha256 = {name: digest.hexdigest() for name, digest in column_hashes.items()}
        dataset_sha256 = _canonical_digest({
            "schema": fields,
            "rows": rows,
            "column_sha256": [(field["name"], column_sha256[field["name"]]) for field in fields],
        })
        return {
            "status": "ok",
            "algorithm": "lance-column-content-sha256.v1",
            "rows": rows,
            "schema": fields,
            "column_sha256": column_sha256,
            "dataset_sha256": dataset_sha256,
            "batches": batches,
        }
    except Exception as exc:  # pragma: no cover - 真实 Lance 读取失败由采集/集成路径覆盖
        return {"status": "error", "error": f"Lance 逻辑指纹失败: {type(exc).__name__}: {exc}"}


def _is_lance_input(sidecar: Mapping[str, Any]) -> bool:
    return str(sidecar.get("input_path") or "").endswith(".lance")


def _lance_logical_issues(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """比较两份 Lance 逻辑指纹；缺失或计算失败均 loud fail。"""
    issues: list[str] = []
    for label, actual in (("A", a), ("B", b)):
        if not actual:
            issues.append(f"{label} 缺 Lance 逻辑指纹")
        elif actual.get("status") != "ok":
            issues.append(f"{label} Lance 逻辑指纹失败: {actual.get('error', 'unknown error')}")
    if issues:
        return issues
    for key in ("algorithm", "rows", "schema", "column_sha256", "dataset_sha256"):
        if a.get(key) != b.get(key):
            issues.append(f"Lance 逻辑 {key} 不一致")
    return issues


def collect_sidecar(
    pipeline: str,
    sidecar_root: str,
    loader: Callable[[str], Mapping[str, Any] | None],
    *,
    lance_fingerprint_fn: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict:
    """采集一条 Core 的 freeze sidecar 事实：路径 + 是否在 + 内容摘要 + 内容（供 parity 比对）。

    loader(abs_path) 返回 sidecar dict 或 None（不存在/读不出）。缺 → present=False（汇总判缺）。
    """
    path = str(Path(sidecar_root) / f"{pipeline}{SIDECAR_SUFFIX}")
    content = loader(path)
    if content is None:
        return {"pipeline": pipeline, "path": path, "present": False, "digest": None, "sidecar": None}
    result = {"pipeline": pipeline, "path": path, "present": True,
              "digest": _canonical_digest(content), "sidecar": dict(content)}
    if _is_lance_input(content):
        logical = (lance_fingerprint_fn or lance_logical_fingerprint)(str(content["input_path"]))
        result["lance_logical"] = dict(logical)
    return result


def build_manifest(
    *,
    arch: str,
    git_sha: str | None,
    git_dirty: bool,
    env_fingerprint: Mapping[str, Any],
    sidecars: list[Mapping[str, Any]],
    timestamp_utc: str,
    cmd_version: str = CMD_VERSION,
) -> dict:
    """组装单机 preflight manifest。"""
    return {
        "schema": "p5a-repro-manifest",
        "cmd_version": cmd_version,
        "arch": arch,
        "timestamp_utc": timestamp_utc,
        "git": {"sha": git_sha, "clean": not bool(git_dirty)},
        "env_fingerprint": dict(env_fingerprint),
        "sidecars": {s["pipeline"]: dict(s) for s in sidecars},
    }


def compare_manifests(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    env_diff_fn: Callable[[Mapping, Mapping], Mapping[str, list]],
    core_pipelines_list: list[str] | None = None,
) -> dict:
    """两机汇总校验（纯逻辑）。返回 {pass, git, env_*, pipelines, errors}。

    env_diff_fn(a_env, b_env) -> {"hard":[...], "soft":[...]}（复用 perf_env_fingerprint.diff）。
    core_pipelines_list 给定时只校验这些（否则取两机 sidecars 键的并集）。
    """
    errors: list[str] = []
    arch_a, arch_b = a.get("arch", "A"), b.get("arch", "B")

    # 1. git：同 SHA + 均 clean
    sha_a = (a.get("git") or {}).get("sha")
    sha_b = (b.get("git") or {}).get("sha")
    if sha_a != sha_b or not sha_a:
        errors.append(f"git SHA 不同/缺: {arch_a}={sha_a!r} != {arch_b}={sha_b!r}")
    if not (a.get("git") or {}).get("clean"):
        errors.append(f"{arch_a} worktree 非 clean（dirty tree）")
    if not (b.get("git") or {}).get("clean"):
        errors.append(f"{arch_b} worktree 非 clean（dirty tree）")

    # 2. env 硬匹配（软性差异不作废，只报）
    ed = env_diff_fn(a.get("env_fingerprint") or {}, b.get("env_fingerprint") or {})
    env_hard = list(ed.get("hard") or [])
    env_soft = list(ed.get("soft") or [])
    if env_hard:
        errors.append(f"环境硬性不一致 {len(env_hard)} 项: {env_hard}")

    # 3. 每条 Core：均在 + parity。Lance 用逻辑内容判同源；文件布局差异保留为告警。
    from runner.scale_freeze import compare_sidecars
    sa_map = a.get("sidecars") or {}
    sb_map = b.get("sidecars") or {}
    pids = core_pipelines_list if core_pipelines_list is not None else sorted(set(sa_map) | set(sb_map))
    pipelines: dict[str, Any] = {}
    for pid in pids:
        sa, sb = sa_map.get(pid), sb_map.get(pid)
        issues: list[str] = []
        if not sa or not sa.get("present"):
            issues.append(f"{arch_a} 缺 sidecar")
        if not sb or not sb.get("present"):
            issues.append(f"{arch_b} 缺 sidecar")
        digest_match = None
        logical_match = None
        parity_basis = "physical_sidecar"
        physical_diffs: list[str] = []
        if not issues:
            digest_match = sa.get("digest") == sb.get("digest")
            sidecar_a, sidecar_b = sa.get("sidecar") or {}, sb.get("sidecar") or {}
            diffs = compare_sidecars(sidecar_a, sidecar_b)
            if _is_lance_input(sidecar_a) or _is_lance_input(sidecar_b):
                parity_basis = "lance_logical_content"
                logical_issues = _lance_logical_issues(
                    sa.get("lance_logical") or {}, sb.get("lance_logical") or {}
                )
                logical_match = not logical_issues
                if logical_issues:
                    issues.extend(f"parity: {issue}" for issue in logical_issues)
                    # 逻辑已不一致时，保留所有 freeze 证据差异为阻断事实。
                    issues.extend(f"parity: {diff}" for diff in diffs)
                else:
                    for diff in diffs:
                        if diff.startswith(_PHYSICAL_LANCE_SIDECARE_KEYS):
                            physical_diffs.append(diff)
                        else:
                            issues.append(f"parity: {diff}")
            else:
                for diff in diffs:
                    issues.append(f"parity: {diff}")
        pipelines[pid] = {
            "ok": not issues,
            "issues": issues,
            "digest_match": digest_match,
            "logical_match": logical_match,
            "parity_basis": parity_basis,
            "physical_layout_diffs": physical_diffs,
        }
        for e in issues:
            errors.append(f"[{pid}] {e}")

    return {
        "pass": not errors,
        "closes_gates": ["input_parity", "env_consistency", "git_sha_clean"] if not errors else [],
        "git": {"sha_match": sha_a == sha_b and bool(sha_a),
                f"{arch_a}_sha": sha_a, f"{arch_b}_sha": sha_b,
                f"{arch_a}_clean": (a.get("git") or {}).get("clean"),
                f"{arch_b}_clean": (b.get("git") or {}).get("clean")},
        "env_hard_diff": env_hard,
        "env_soft_diff": env_soft,
        "pipelines": pipelines,
        "errors": errors,
        "note": "P5-A 只关闭 input/env/SHA 三门禁；不代表正式 perf 解封（unblock_perf 不变）。",
    }
