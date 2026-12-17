#!/usr/bin/env python3
"""Emit golden full-mode run manifests from real pipeline run facts.

The output schema is consumed by:

    scripts/validation/check_golden_acceptance.py --result-json MANIFEST

This script is intentionally a fact collector, not a verifier:
- it reads task sinks and optional runner result JSON;
- it accepts explicit two-layer Lance outputs / parent links;
- it never fabricates filter counts or fingerprints.

Missing facts are left absent and can be captured in ``notes``. Golden full mode
will fail when a contract requires evidence that the manifest does not provide.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FINGERPRINT_KEYS = ("input_fingerprint", "checksum_rollup", "spec_fingerprint")


def normalize_pipeline_id(task_id: str) -> str:
    """Return the golden/config pipeline id from a task id or task filename."""
    stem = Path(task_id).stem
    return stem.split("@", 1)[0]


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def task_pipeline_id(task_doc: Mapping[str, Any], task_path: str | Path | None = None) -> str:
    raw = task_doc.get("task_id")
    if raw:
        return normalize_pipeline_id(str(raw))
    if task_path is None:
        raise ValueError("task_id missing and task_path not provided")
    return normalize_pipeline_id(str(task_path))


def find_write_lance_sink(task_doc: Mapping[str, Any]) -> str | None:
    """Find the last write_lance sink output_uri in a task spec."""
    for step in reversed(task_doc.get("pipeline") or []):
        if not isinstance(step, Mapping):
            continue
        if step.get("category") != "sink" or step.get("dj_ops") != "write_lance":
            continue
        params = step.get("params") or {}
        output_uri = params.get("output_uri")
        if output_uri:
            return str(output_uri)
    return None


def parse_key_value(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {raw!r}")
    name, value = raw.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError(f"empty NAME in {raw!r}")
    return name, value


def parse_bool_key_value(raw: str) -> tuple[str, bool]:
    name, value = parse_key_value(raw)
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y", "ok"}:
        return name, True
    if lowered in {"0", "false", "no", "n", "fail"}:
        return name, False
    raise argparse.ArgumentTypeError(f"expected boolean value in {raw!r}")


def parse_parent_link(raw: str) -> dict[str, str]:
    """Parse NAME:child.child_key->parent.parent_key.

    NAME is optional. If omitted, the link name is the expression itself.
    Child/parent tokens refer to keys in ``lance_outputs``.
    """
    raw = raw.strip()
    if not raw:
        raise argparse.ArgumentTypeError("empty parent link")
    if ":" in raw:
        name, expr = raw.split(":", 1)
        name = name.strip() or expr.strip()
    else:
        name, expr = raw, raw
    if "->" not in expr:
        raise argparse.ArgumentTypeError(
            "parent link must be NAME:child.child_key->parent.parent_key"
        )
    child_expr, parent_expr = (part.strip() for part in expr.split("->", 1))
    if "." not in child_expr or "." not in parent_expr:
        raise argparse.ArgumentTypeError(
            "parent link endpoints must be child.child_key and parent.parent_key"
        )
    child, child_key = child_expr.split(".", 1)
    parent, parent_key = parent_expr.split(".", 1)
    for label, value in {
        "child": child,
        "child_key": child_key,
        "parent": parent,
        "parent_key": parent_key,
    }.items():
        if not value.strip():
            raise argparse.ArgumentTypeError(f"empty {label} in parent link {raw!r}")
    return {
        "name": name,
        "child": child.strip(),
        "child_key": child_key.strip(),
        "parent": parent.strip(),
        "parent_key": parent_key.strip(),
    }


def _runner_status_and_metrics(result_doc: Mapping[str, Any] | None) -> tuple[str | None, dict[str, Any]]:
    if not result_doc:
        return None, {}
    status = result_doc.get("status")
    metrics = result_doc.get("metrics") or {}
    return (str(status) if status is not None else None), dict(metrics)


def _copy_runner_facts(entry: dict[str, Any], metrics: Mapping[str, Any]) -> None:
    """Copy only facts that the runner actually emitted."""
    if metrics.get("output_rows") is not None:
        entry["output_rows"] = metrics["output_rows"]
    if isinstance(metrics.get("columns"), Mapping):
        entry["columns"] = dict(metrics["columns"])
    if isinstance(metrics.get("vector_columns"), Mapping):
        entry["vector_columns"] = dict(metrics["vector_columns"])
    if isinstance(metrics.get("filter_execution"), list):
        # 每个 filter 的实际执行方式与实现来源；golden 据此拒绝运行期用了桩的结果
        entry["filter_execution"] = [dict(x) for x in metrics["filter_execution"] if isinstance(x, Mapping)]

    fingerprints: dict[str, Any] = {}
    if isinstance(metrics.get("fingerprints"), Mapping):
        fingerprints.update(dict(metrics["fingerprints"]))
    for key in _FINGERPRINT_KEYS:
        if metrics.get(key):
            fingerprints[key] = metrics[key]
    if fingerprints:
        entry["fingerprints"] = fingerprints


def _pipeline_categories(task_doc: Mapping[str, Any]) -> set[str]:
    return {
        str(s.get("category"))
        for s in (task_doc.get("pipeline") or [])
        if isinstance(s, Mapping) and s.get("category")
    }


def derive_filter_counts(
    task_doc: Mapping[str, Any], metrics: Mapping[str, Any]
) -> tuple[int | None, int | None]:
    """从**真实测得**的 input_rows/output_rows 推导 filter kept/dropped。

    非伪造：kept=真实存活行(output_rows)、dropped=真实净减行(input_rows-output_rows)。仅当
    pipeline **含 filter 且不含 structural/explode**(否则行数变化不纯来自 filter，会误标)且两
    计数齐、input>=output 时才推导；否则返回 (None,None) 让 golden 如实报缺。
    """
    cats = _pipeline_categories(task_doc)
    if "filter" not in cats or "structural" in cats:
        return None, None
    ir, orr = metrics.get("input_rows"), metrics.get("output_rows")
    if not isinstance(ir, int) or not isinstance(orr, int) or ir < orr or orr < 0:
        return None, None
    return orr, ir - orr


def _run_wrote_task_sink(result_doc: Mapping[str, Any] | None) -> bool:
    """没有 run_outputs 的旧式结果：只有确认这次运行真的写了任务 sink，才把该路径归给它。

    DJ 从不执行 write_lance sink；Daft 在 fair_e2e/scale 口径下也跳过写盘。这两种情况下
    任务里的固定路径要么不存在、要么是别的引擎/轮次留下的，归给本次运行就是读错产物。
    """
    if not result_doc:
        return True  # 手工拼 manifest（无 --result-json）：沿用调用方声明
    engine = str(result_doc.get("engine_id") or "")
    metrics = result_doc.get("metrics") or {}
    if engine.startswith("datajuicer") or metrics.get("sink_ops_skipped"):
        return False
    lance_api = ((metrics.get("api_timings") or {}).get("lance") or {})
    return lance_api.get("write_policy") != "skipped_for_fair_e2e"


def build_run_manifest_entry(
    task_doc: Mapping[str, Any],
    *,
    task_path: str | Path | None = None,
    result_doc: Mapping[str, Any] | None = None,
    status: str | None = None,
    lance_outputs: Mapping[str, str] | None = None,
    primary_output: str | None = None,
    parent_links: list[Mapping[str, str]] | None = None,
    fingerprints: Mapping[str, str] | None = None,
    fingerprints_consistent: Mapping[str, bool] | None = None,
    filter_kept: int | None = None,
    filter_dropped: int | None = None,
    notes: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build one ``{pipeline_id: run_result}`` entry.

    ``lance_outputs`` explicitly provided by the caller augment/override the
    task's trailing write_lance sink. No counts or fingerprints are invented.
    """
    pid = task_pipeline_id(task_doc, task_path)
    result_status, metrics = _runner_status_and_metrics(result_doc)
    entry: dict[str, Any] = {"status": status or result_status or "unknown"}

    outputs: dict[str, str] = {}
    versions: dict[str, int] = {}
    run_outputs = metrics.get("run_outputs") if isinstance(metrics.get("run_outputs"), Mapping) else {}
    sink = find_write_lance_sink(task_doc)
    if run_outputs:
        # 运行器声明了本次写出的产物：只认它（路径 + 版本），不认任务里的固定 sink 路径
        for name, out in run_outputs.items():
            outputs[str(name)] = str(out["path"])
            if out.get("version") is not None:
                versions[str(name)] = int(out["version"])
    elif sink and _run_wrote_task_sink(result_doc):
        outputs["main"] = sink
    elif sink:
        notes = list(notes or []) + [
            f"task sink {sink} was not written by this run; not attributed to it "
            "(DJ needs include_output_export=true to produce its own output)"]
    if lance_outputs:
        outputs.update({str(k): str(v) for k, v in lance_outputs.items()})
    if outputs:
        entry["lance_outputs"] = outputs
        if versions:
            entry["lance_output_versions"] = versions
        if primary_output:
            entry["primary_output"] = primary_output
        elif "main" in outputs:
            entry["primary_output"] = "main"
        elif len(outputs) == 1:
            entry["primary_output"] = next(iter(outputs))

    if result_doc and result_doc.get("engine_id"):
        # golden 据此区分 Daft / DJ 结果（是否须带运行期 filter 记录）；无 result_doc 的手工条目不写
        entry["engine_id"] = str(result_doc["engine_id"])
    _copy_runner_facts(entry, metrics)
    if isinstance(metrics.get("fixture_bundle"), Mapping):
        fb = metrics["fixture_bundle"]
        # 运行时已按仓库冻结记录校验过的 bundle（verified=false 表示调试放行，golden 会拒绝）
        entry["fixture_bundle"] = {k: fb.get(k) for k in ("freeze_record", "fixture_id", "bundle_sha256", "verified")}

    if fingerprints:
        merged = dict(entry.get("fingerprints") or {})
        merged.update({str(k): str(v) for k, v in fingerprints.items()})
        entry["fingerprints"] = merged
    if fingerprints_consistent:
        entry["fingerprints_consistent"] = {
            str(k): bool(v) for k, v in fingerprints_consistent.items()
        }
    if parent_links:
        entry["parent_links"] = [dict(link) for link in parent_links]
    # 显式传入优先；否则从真实 input/output_rows 推导（仅 filter-only pipeline）
    if filter_kept is None and filter_dropped is None:
        filter_kept, filter_dropped = derive_filter_counts(task_doc, metrics)
    if filter_kept is not None:
        entry["filter_kept"] = int(filter_kept)
    if filter_dropped is not None:
        entry["filter_dropped"] = int(filter_dropped)
    if notes:
        entry["notes"] = list(notes)
    return pid, entry


def build_manifest(
    task_paths: list[str | Path],
    *,
    result_doc: Mapping[str, Any] | None = None,
    status: str | None = None,
    lance_outputs: Mapping[str, str] | None = None,
    primary_output: str | None = None,
    parent_links: list[Mapping[str, str]] | None = None,
    fingerprints: Mapping[str, str] | None = None,
    fingerprints_consistent: Mapping[str, bool] | None = None,
    filter_kept: int | None = None,
    filter_dropped: int | None = None,
    notes: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build a manifest for one or more tasks.

    Manual outputs/filter/fingerprint flags apply to every task. In practice,
    use one task per invocation when adding two-layer outputs or filter counts.
    """
    manifest: dict[str, dict[str, Any]] = {}
    for task_path in task_paths:
        task_doc = read_json(task_path)
        pid, entry = build_run_manifest_entry(
            task_doc,
            task_path=task_path,
            result_doc=result_doc,
            status=status,
            lance_outputs=lance_outputs,
            primary_output=primary_output,
            parent_links=parent_links,
            fingerprints=fingerprints,
            fingerprints_consistent=fingerprints_consistent,
            filter_kept=filter_kept,
            filter_dropped=filter_dropped,
            notes=notes,
        )
        manifest[pid] = entry
    return manifest


def _resolve_task_path(raw: str) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    if not raw.endswith(".json"):
        candidate = _REPO_ROOT / "tasks" / f"{raw}.json"
        if candidate.exists():
            return candidate
    candidate = _REPO_ROOT / raw
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"task not found: {raw}")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Emit golden full-mode run manifest JSON from task/run facts."
    )
    ap.add_argument(
        "--task",
        action="append",
        required=True,
        help="Task JSON path or task id under tasks/. Repeatable.",
    )
    ap.add_argument(
        "--result-json",
        help="Optional runner result JSON. Copies status, output_rows, and emitted fingerprints.",
    )
    ap.add_argument("--status", help="Override run status, e.g. ok or failed.")
    ap.add_argument(
        "--lance-output",
        action="append",
        type=parse_key_value,
        default=[],
        metavar="NAME=PATH",
        help="Explicit Lance output. Repeat for objects/segments two-layer outputs.",
    )
    ap.add_argument(
        "--primary-output",
        help="Primary output name in lance_outputs. Defaults to main or the only output.",
    )
    ap.add_argument(
        "--parent-link",
        action="append",
        type=parse_parent_link,
        default=[],
        metavar="NAME:child.child_key->parent.parent_key",
        help="Parent link evidence for two-layer outputs.",
    )
    ap.add_argument(
        "--fingerprint",
        action="append",
        type=parse_key_value,
        default=[],
        metavar="NAME=VALUE",
        help="Explicit fingerprint actually computed by the run.",
    )
    ap.add_argument(
        "--fingerprint-consistent",
        action="append",
        type=parse_bool_key_value,
        default=[],
        metavar="NAME=true|false",
        help="Explicit fingerprint consistency result. Use only when compared by a real gate.",
    )
    ap.add_argument("--filter-kept", type=int, help="Observed kept rows after filter.")
    ap.add_argument("--filter-dropped", type=int, help="Observed dropped rows after filter.")
    ap.add_argument("--note", action="append", default=[], help="Gap/fact note to preserve.")
    ap.add_argument("--out", help="Write manifest JSON to this path. Defaults to stdout.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    task_paths = [_resolve_task_path(raw) for raw in args.task]
    result_doc = read_json(args.result_json) if args.result_json else None

    manifest = build_manifest(
        task_paths,
        result_doc=result_doc,
        status=args.status,
        lance_outputs=dict(args.lance_output),
        primary_output=args.primary_output,
        parent_links=args.parent_link,
        fingerprints=dict(args.fingerprint),
        fingerprints_consistent=dict(args.fingerprint_consistent),
        filter_kept=args.filter_kept,
        filter_dropped=args.filter_dropped,
        notes=args.note,
    )
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
