#!/usr/bin/env python3
"""配置驱动的 benchmark 对比矩阵。

与 ``compare_engines.py`` 的固定 Daft/DJ 展示表不同，本工具只负责把声明的成员
配成可审计的比较对。一个场景可表达：

* 同一 Daft 链路的 native/optimized 变体；
* 同一架构上的 Daft 与 DJ；
* 同一引擎/链路在 ARM 与 x86 上的比较；
* 任意由 task ``comparison.family`` / ``comparison.variant`` 标识的自定义组合。

比较不会仅凭行数配对：冻结 bundle（优先）或输入 fingerprint、代码 SHA、架构/引擎
等字段必须满足场景的 ``match_on``。少一端（例如 x86 正在检修）会产出 incomplete，
不会编造比值。

用法：
  python scripts/capture/compare_matrix.py outputs/arm outputs/x86 \
    --config my-matrix.json --scenario my_daft_native_vs_opt
  python scripts/capture/compare_matrix.py outputs --config my_matrix.json --all \
    --out-json comparison.json --out-md comparison.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.capture.compare_engines import _engine_short, _norm_arch  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs" / "comparison_matrix.json"
_MATCH_FIELDS = {"family", "task", "engine", "arch", "variant", "input_identity", "code_version"}


class ComparisonConfigError(ValueError):
    """A comparison matrix cannot be interpreted safely."""


def _task_base(value: Any) -> str:
    return str(value or "").split("@", 1)[0]


def _read_json(path: str | Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return doc if isinstance(doc, dict) else None


def _identity(doc: Mapping[str, Any]) -> str | None:
    metrics = doc.get("metrics") or {}
    bundle = metrics.get("fixture_bundle") or doc.get("fixture_bundle") or {}
    if isinstance(bundle, Mapping) and bundle.get("verified") is True and bundle.get("bundle_sha256"):
        return f"bundle:{bundle['bundle_sha256']}"
    fingerprint = metrics.get("input_fingerprint")
    if not fingerprint:
        fingerprint = ((doc.get("input_parity") or {}).get("input_fingerprint"))
    return f"input:{fingerprint}" if fingerprint else None


def normalize_result(doc: Mapping[str, Any], *, source: str) -> dict[str, Any]:
    """Normalize a runner or run_perf_rounds JSON into comparison facts."""
    metrics = doc.get("metrics") or {}
    task_spec = doc.get("task_spec") or {}
    comparison = doc.get("comparison") or task_spec.get("comparison") or {}
    task = _task_base(doc.get("task_id"))
    raw_engine = str(doc.get("engine_id") or "")
    return {
        "source": source,
        "task": task,
        "family": str(comparison.get("family") or task),
        "variant": str(comparison.get("variant") or "default"),
        "semantic_contract": comparison.get("semantic_contract"),
        "engine": _engine_short(raw_engine),
        "engine_id": raw_engine,
        "arch": _norm_arch(str((doc.get("resources") or {}).get("arch") or "?")),
        "status": doc.get("status"),
        "elapsed_s": metrics.get("elapsed_s"),
        "input_rows": metrics.get("input_rows"),
        "output_rows": metrics.get("output_rows"),
        "input_identity": _identity(doc),
        "code_version": ((doc.get("code_version") or {}).get("git_sha")),
        "perf_lock": doc.get("perf_lock") or {},
        "comparison_integrity": doc.get("comparison_integrity") or {},
        "aggregated": bool(doc.get("rounds")),
        "timestamp_utc": doc.get("timestamp_utc"),
    }


def collect(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Read runner results below paths. Prefer run_perf_rounds records when both exist."""
    records: list[dict[str, Any]] = []
    for raw in paths:
        path = str(raw)
        candidates = [path] if os.path.isfile(path) else glob.glob(os.path.join(path, "**", "*.json"), recursive=True)
        for fn in candidates:
            doc = _read_json(fn)
            if doc and doc.get("task_id") and doc.get("engine_id"):
                records.append(normalize_result(doc, source=fn))
    # A round aggregate supersedes its constituent one-shot results only when it
    # describes the same task/engine and is in the same input collection.
    aggregates = {
        (r["task"], r["engine_id"], r["arch"], r["input_identity"], r["code_version"])
        for r in records if r["aggregated"]
    }
    return [
        r for r in records
        if r["aggregated"] or (r["task"], r["engine_id"], r["arch"], r["input_identity"], r["code_version"]) not in aggregates
    ]


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    doc = _read_json(path)
    if not doc:
        raise ComparisonConfigError(f"cannot read comparison config: {path}")
    if not isinstance(doc.get("templates"), Mapping) or not isinstance(doc.get("scenarios"), Mapping):
        raise ComparisonConfigError("comparison config requires object templates and scenarios")
    return doc


def resolve_scenario(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    raw = (config.get("scenarios") or {}).get(name)
    if not isinstance(raw, Mapping):
        raise ComparisonConfigError(f"unknown scenario: {name}")
    template_name = raw.get("template")
    template = (config.get("templates") or {}).get(template_name)
    if not isinstance(template, Mapping):
        raise ComparisonConfigError(f"scenario {name}: unknown template {template_name!r}")
    merged = dict(template)
    merged.update(raw)
    members = merged.get("members")
    if not isinstance(members, list) or len(members) < 2:
        raise ComparisonConfigError(f"scenario {name}: members must contain at least two entries")
    names = [m.get("name") for m in members if isinstance(m, Mapping)]
    if len(names) != len(members) or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ComparisonConfigError(f"scenario {name}: member names must be unique non-empty strings")
    match_on = merged.get("match_on")
    if not isinstance(match_on, list) or not match_on or any(f not in _MATCH_FIELDS for f in match_on):
        raise ComparisonConfigError(f"scenario {name}: match_on must use {sorted(_MATCH_FIELDS)}")
    for member in members:
        if not isinstance(member.get("selector"), Mapping):
            raise ComparisonConfigError(f"scenario {name}: member {member.get('name')} lacks selector")
    return merged


def _matches(record: Mapping[str, Any], selector: Mapping[str, Any]) -> bool:
    for key, want in selector.items():
        actual = record.get(key)
        if key == "task":
            actual = _task_base(actual)
            want = _task_base(want)
        elif key == "engine":
            actual = record.get("engine")
            want = _engine_short(str(want))
        elif key == "arch":
            actual = _norm_arch(str(actual or ""))
            want = _norm_arch(str(want))
        if actual != want:
            return False
    return True


def _group_key(record: Mapping[str, Any], fields: list[str]) -> tuple[Any, ...]:
    return tuple(record.get(field) for field in fields)


def _lock_error(record: Mapping[str, Any], required_profile: str | None) -> str | None:
    if record.get("status") != "ok":
        return f"run status={record.get('status')!r}"
    if not isinstance(record.get("elapsed_s"), (int, float)) or record["elapsed_s"] <= 0:
        return "missing positive elapsed_s"
    integrity = record.get("comparison_integrity") or {}
    for key, consistent in integrity.items():
        if consistent is False:
            return f"round aggregate has inconsistent {key}"
    if not required_profile:
        return None
    lock = record.get("perf_lock") or {}
    if lock.get("profile") != required_profile:
        return f"perf_lock profile={lock.get('profile')!r}, expected {required_profile!r}"
    if lock.get("status") not in {"pass", "warn"}:
        return f"perf_lock status={lock.get('status')!r}"
    return None


def _aggregate_member_runs(candidates: list[dict[str, Any]], name: str,
                           required_profile: str | None) -> tuple[dict[str, Any] | None, list[str]]:
    """Turn repeated equivalent runs into one median record.

    Result bundles are commonly a directory of independent fair-E2E rounds,
    rather than a ``run_perf_rounds`` aggregate.  A median is appropriate only
    after every run passes the same gate and stable input/output facts agree.
    """
    if not candidates:
        return None, [f"{name}: expected at least 1 result, found 0"]
    eligible = [record for record in candidates if not _lock_error(record, required_profile)]
    errors = [f"{name}: {_lock_error(record, required_profile)}"
              for record in candidates if _lock_error(record, required_profile)]
    # Result archives often hold smoke and fair_e2e runs together. A scenario
    # explicitly names its required profile, so unrelated profiles must not
    # poison the eligible fair rounds. If nothing qualifies we report every
    # rejection rather than falling back to a different measurement regime.
    if not eligible:
        return None, errors
    candidates = eligible
    for field in ("input_rows", "output_rows"):
        values = {record.get(field) for record in candidates}
        if len(values) != 1:
            errors.append(f"{name}: {field} differs across {len(candidates)} rounds: {sorted(values, key=str)}")
    if len(candidates) == 1:
        aggregate = dict(candidates[0])
        aggregate["excluded_runs"] = 0
        return aggregate, []
    aggregate = dict(candidates[0])
    aggregate["elapsed_s"] = statistics.median(record["elapsed_s"] for record in candidates)
    aggregate["sources"] = [record["source"] for record in candidates]
    aggregate["source"] = f"{len(candidates)} runs (median)"
    aggregate["round_count"] = len(candidates)
    aggregate["excluded_runs"] = 0
    return aggregate, []


def compare(records: list[dict[str, Any]], config: Mapping[str, Any], scenario_name: str) -> dict[str, Any]:
    scenario = resolve_scenario(config, scenario_name)
    members = scenario["members"]
    fields = list(scenario["match_on"])
    per_member = {
        member["name"]: [r for r in records if _matches(r, member["selector"])]
        for member in members
    }
    groups: dict[tuple[Any, ...], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for member in members:
        for record in per_member[member["name"]]:
            groups[_group_key(record, fields)][member["name"]].append(record)

    pairs: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    for key, found in sorted(groups.items(), key=lambda kv: repr(kv[0])):
        key_doc = dict(zip(fields, key))
        errors: list[str] = []
        chosen: dict[str, dict[str, Any]] = {}
        for member in members:
            name = member["name"]
            candidates = found.get(name, [])
            candidate, member_errors = _aggregate_member_runs(
                candidates, name, scenario.get("required_lock_profile"))
            errors.extend(member_errors)
            if candidate is not None:
                chosen[name] = candidate
        for field, value in key_doc.items():
            if field in {"input_identity", "code_version"} and not value:
                errors.append(f"missing required match fact: {field}")
        if errors:
            incomplete.append({"match": key_doc, "errors": errors, "members": chosen})
            continue
        ordered = [chosen[m["name"]] for m in members]
        if scenario.get("semantic_contract") == "same_expected_output":
            rows = {r.get("output_rows") for r in ordered}
            if len(rows) != 1:
                incomplete.append({"match": key_doc, "errors": [f"output_rows differ: {sorted(rows)}"], "members": chosen})
                continue
        baseline, contender = ordered[0], ordered[1]
        pairs.append({
            "match": key_doc,
            "members": chosen,
            "ratio": contender["elapsed_s"] / baseline["elapsed_s"],
            "ratio_label": f"{members[1]['name']}/{members[0]['name']}",
            "semantic_contract": scenario.get("semantic_contract"),
        })

    return {
        "scenario": scenario_name,
        "description": scenario.get("description"),
        "note": scenario.get("note"),
        "required_lock_profile": scenario.get("required_lock_profile"),
        "match_on": fields,
        "semantic_contract": scenario.get("semantic_contract"),
        "members": [m["name"] for m in members],
        "complete": pairs,
        "incomplete": incomplete,
        "status": "complete" if pairs and not incomplete else ("incomplete" if incomplete else "no_matching_results"),
    }


def render(report: Mapping[str, Any]) -> str:
    lines = [f"# Benchmark comparison: {report['scenario']}", ""]
    if report.get("description"):
        lines.append(str(report["description"]))
    lines.append("")
    lines.append(f"- Status: `{report['status']}`")
    lines.append(f"- Required lock: `{report.get('required_lock_profile') or 'none'}` (pass/warn accepted)")
    lines.append(f"- Match facts: `{', '.join(report.get('match_on') or [])}`")
    lines.append(f"- Semantic contract: `{report.get('semantic_contract') or 'not declared'}`")
    if report.get("note"):
        lines.append(f"- Note: {report['note']}")
    lines.extend(["", "## Complete pairs", "", "| Match | Member | elapsed_s | in | out | Source |", "|---|---|--:|--:|--:|---|"])
    if not report["complete"]:
        lines.append("| — | — | — | — | — | — |")
    for pair in report["complete"]:
        match = "; ".join(f"{k}={v}" for k, v in pair["match"].items())
        for name, rec in pair["members"].items():
            lines.append(f"| {match} | {name} | {rec['elapsed_s']:.4f} | {rec.get('input_rows')} | {rec.get('output_rows')} | `{rec['source']}` |")
        lines.append(f"| {match} | **{pair['ratio_label']}** | **{pair['ratio']:.3f}x** | — | — | — |")
    if report["incomplete"]:
        lines.extend(["", "## Incomplete / rejected", ""])
        for item in report["incomplete"]:
            match = "; ".join(f"{k}={v}" for k, v in item["match"].items())
            lines.append(f"- `{match}`: {'; '.join(item['errors'])}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Configuration-driven benchmark comparison matrix")
    parser.add_argument("paths", nargs="+", help="Runner or run_perf_rounds result directories/files")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--scenario", action="append", help="Scenario name; may be supplied more than once")
    parser.add_argument("--all", action="store_true", help="Run every configured scenario")
    parser.add_argument("--out-json", help="Write structured report JSON (one object or a list)")
    parser.add_argument("--out-md", help="Write Markdown report")
    args = parser.parse_args()
    config = load_config(args.config)
    selected = args.scenario or (list((config.get("scenarios") or {})) if args.all else [])
    if not selected:
        parser.error("provide --scenario NAME or --all")
    reports = [compare(collect(args.paths), config, name) for name in selected]
    payload: Any = reports[0] if len(reports) == 1 else reports
    markdown = "\n\n".join(render(report) for report in reports)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(markdown + "\n", encoding="utf-8")
    print(markdown)
    if any(report["status"] != "complete" for report in reports):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
