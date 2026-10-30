#!/usr/bin/env python3
"""Summarize actual dataset sizes for formal pipeline tasks.

This script is intentionally read-only. Run it on ARM and x86 with the same
VOLC_DE_BENCH_ROOT, then compare the JSONL output before running scale tests.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from paths import de_bench_root, resolve_data_path  # noqa: E402


def load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def iter_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_jsonl(path: Path) -> int | None:
    try:
        with open(path, "rb") as f:
            return sum(1 for line in f if line.strip())
    except Exception:
        return None


def file_stats(paths: list[str]) -> dict[str, Any]:
    total = 0
    existing = 0
    missing = 0
    unique = set()
    samples: list[str] = []
    for raw in paths:
        if not raw:
            missing += 1
            continue
        unique.add(raw)
        p = Path(raw)
        if not p.is_absolute():
            p = resolve_data_path(raw)
        if p.is_file():
            existing += 1
            try:
                total += p.stat().st_size
            except OSError:
                pass
        else:
            missing += 1
            if len(samples) < 3:
                samples.append(str(p))
    return {
        "unique_file_paths": len(unique),
        "existing_files": existing,
        "missing_files": missing,
        "existing_file_bytes": total,
        "existing_file_gb": round(total / (1024**3), 6),
        "missing_samples": samples,
    }


def lance_rows(path: Path) -> int | None:
    try:
        import lance  # type: ignore

        return int(lance.dataset(str(path)).count_rows())
    except Exception:
        return None


def summarize_task(task_name: str) -> dict[str, Any]:
    task_path = REPO / "tasks" / f"{task_name}.json"
    task = load_json(task_path)
    inp = task.get("input") or {}
    kind = inp.get("kind", "synthetic_text")
    declared_rows = inp.get("rows")
    out: dict[str, Any] = {
        "task": task_name,
        "task_id": task.get("task_id"),
        "input_kind": kind,
        "declared_rows": declared_rows,
        "actual_rows": None,
        "jsonl_rows": None,
        "lance_rows": None,
        "manifest_rows": None,
        "field": inp.get("field"),
        "dataset_uri": None,
        "file_stats": None,
        "status": "ok",
        "warnings": [],
    }

    try:
        if kind == "lance":
            lance_rel = inp.get("path") or inp.get("lance_path")
            lance_path = resolve_data_path(lance_rel) if lance_rel else None
            out["dataset_uri"] = str(lance_path) if lance_path else None
            if lance_path and lance_path.exists():
                out["lance_rows"] = lance_rows(lance_path)
            else:
                out["warnings"].append("lance_missing")

            manifest_rel = inp.get("manifest_path")
            if manifest_rel:
                mp = resolve_data_path(manifest_rel)
                if mp.is_file():
                    try:
                        manifest = load_json(mp)
                        out["manifest_rows"] = manifest.get("rows")
                    except Exception:
                        out["warnings"].append("manifest_unreadable")
                else:
                    out["warnings"].append("manifest_missing")

            jsonl_rel = inp.get("jsonl_mirror")
            if jsonl_rel:
                jp = resolve_data_path(jsonl_rel)
                if jp.is_file():
                    out["jsonl_rows"] = count_jsonl(jp)
                else:
                    out["warnings"].append("jsonl_mirror_missing")
            out["actual_rows"] = out["lance_rows"] or out["jsonl_rows"] or out["manifest_rows"] or declared_rows

        elif kind == "file_manifest":
            manifest_rel = inp.get("manifest_path")
            out["dataset_uri"] = str(resolve_data_path(manifest_rel)) if manifest_rel else "generated"
            field = inp.get("field", "file_path")
            if manifest_rel:
                mp = resolve_data_path(manifest_rel)
                if mp.is_file():
                    rows = list(iter_jsonl(mp))
                    out["manifest_rows"] = len(rows)
                    out["actual_rows"] = len(rows)
                    out["file_stats"] = file_stats([str(r.get(field, "")) for r in rows])
                else:
                    out["status"] = "missing"
                    out["warnings"].append("manifest_missing")
                    out["actual_rows"] = declared_rows
            else:
                samples = inp.get("samples") or []
                out["actual_rows"] = declared_rows or len(samples)
                out["file_stats"] = file_stats([str(x) for x in samples])

        elif kind == "synthetic_text":
            samples = inp.get("samples") or []
            out["actual_rows"] = declared_rows
            out["synthetic_samples"] = len(samples)
            out["dataset_uri"] = "synthetic://in-memory"

        else:
            out["status"] = "unsupported"
            out["warnings"].append(f"unsupported_kind:{kind}")

    except Exception as exc:
        out["status"] = "error"
        out["warnings"].append(f"{type(exc).__name__}: {exc}")

    return out


def tasks_from_config(config: Path, group: str) -> list[str]:
    cfg = load_json(config)
    groups = cfg.get("groups") or {}
    if group == "all":
        seen: list[str] = []
        for name, g in groups.items():
            if name == "attribution_only":
                continue
            for t in g.get("tasks") or []:
                if t not in seen:
                    seen.append(t)
        return seen
    if group not in groups:
        raise SystemExit(f"Unknown group {group!r}. Available: {', '.join(sorted(groups))}, all")
    return list(groups[group].get("tasks") or [])


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize actual input data totals for formal pipelines")
    ap.add_argument("--config", default=str(REPO / "configs/pipelines/formal_pipelines.json"))
    ap.add_argument("--group", default="core_dual_engine", help="Config group name, or all")
    ap.add_argument("--task", action="append", help="Task name without .json; can be repeated")
    ap.add_argument("--format", choices=["jsonl", "table"], default="jsonl")
    args = ap.parse_args()

    tasks = args.task or tasks_from_config(Path(args.config), args.group)
    rows = [summarize_task(t) for t in tasks]

    header = {
        "kind": "dataset_totals_header",
        "arch": platform.machine(),
        "host": platform.node(),
        "de_bench_root": str(de_bench_root()),
        "config": str(Path(args.config).resolve()),
        "group": args.group,
        "tasks": tasks,
    }
    if args.format == "jsonl":
        print(json.dumps(header, ensure_ascii=False))
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))
    else:
        print(f"arch={header['arch']} root={header['de_bench_root']} group={args.group}")
        print("task\tkind\tdeclared\tactual\tjsonl\tlance\tmanifest\tunique_files\texisting_files\tbytes_gb\tstatus\twarnings")
        for row in rows:
            fs = row.get("file_stats") or {}
            print(
                "\t".join(
                    str(x)
                    for x in [
                        row.get("task"),
                        row.get("input_kind"),
                        row.get("declared_rows"),
                        row.get("actual_rows"),
                        row.get("jsonl_rows"),
                        row.get("lance_rows"),
                        row.get("manifest_rows"),
                        fs.get("unique_file_paths"),
                        fs.get("existing_files"),
                        fs.get("existing_file_gb"),
                        row.get("status"),
                        ",".join(row.get("warnings") or []),
                    ]
                )
            )


if __name__ == "__main__":
    main()
