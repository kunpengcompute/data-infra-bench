#!/usr/bin/env python3
"""Raw download inventory — 第 1 层数据口径(与 processed inputs 严格分开)。

三层数据口径:
  1. raw inventory      —— 本脚本:raw/ 下**下载了多少**(文件/字节/后缀/样例),不管有没有被 pipeline 消费。
  2. processed inputs   —— summarize_dataset_totals.py:当前 tasks **实际消费**的 Lance/JSONL/manifest 量。
  3. pipeline effective —— 每条 pipeline 实际 in/out/unique/repeat_factor(跑数产物里看)。

raw inventory ≠ processed inputs:raw 下的数据**不一定**已 materialize 成 Lance/manifest;
scale 前必须先确认哪些 raw 需要转 Lance/manifest 再对齐。本脚本只读、跨 ARM/x86 各跑一次比对。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from paths import de_bench_root  # noqa: E402


def scan_dir(root: Path, max_samples: int = 3, top_suffixes: int = 8) -> dict[str, Any]:
    """递归统计一个目录:文件数/子目录数/字节/后缀直方图/样例路径。只读,容忍权限错误。"""
    files = dirs = total_bytes = 0
    suffix_files: dict[str, int] = defaultdict(int)
    suffix_bytes: dict[str, int] = defaultdict(int)
    samples: list[str] = []
    for cur, subdirs, filenames in os.walk(root, onerror=lambda e: None):
        dirs += len(subdirs)
        for fn in filenames:
            files += 1
            p = Path(cur) / fn
            try:
                sz = p.stat().st_size
            except OSError:
                sz = 0
            total_bytes += sz
            suf = p.suffix.lower() or "(noext)"
            suffix_files[suf] += 1
            suffix_bytes[suf] += sz
            if len(samples) < max_samples:
                try:
                    samples.append(str(p.relative_to(root)))
                except ValueError:
                    samples.append(str(p))
    top = sorted(suffix_files.items(), key=lambda kv: kv[1], reverse=True)[:top_suffixes]
    return {
        "files": files,
        "dirs": dirs,
        "bytes": total_bytes,
        "gb": round(total_bytes / (1024**3), 6),
        "top_suffixes": [
            {"suffix": s, "files": n, "bytes": suffix_bytes[s],
             "gb": round(suffix_bytes[s] / (1024**3), 6)}
            for s, n in top
        ],
        "sample_paths": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Raw 下载数据清点(第1层口径,独立于 processed inputs)")
    ap.add_argument("--root", help="raw 根目录(默认 $VOLC_DE_BENCH_ROOT/raw)")
    ap.add_argument("--format", choices=["jsonl", "table"], default="jsonl")
    ap.add_argument("--max-samples", type=int, default=3)
    args = ap.parse_args()

    raw_root = Path(args.root) if args.root else (de_bench_root() / "raw")
    header = {
        "kind": "raw_inventory_header",
        "arch": platform.machine(),
        "host": platform.node(),
        "raw_root": str(raw_root),
        "exists": raw_root.is_dir(),
        "note": "raw inventory = 下载总量;≠ processed inputs(summarize_dataset_totals.py)。scale 前需先 materialize/对齐。",
    }

    datasets: list[dict[str, Any]] = []
    if raw_root.is_dir():
        loose_files = 0
        loose_bytes = 0
        for entry in sorted(raw_root.iterdir(), key=lambda p: p.name):
            if entry.is_dir():
                rec = {"kind": "raw_dataset", "dataset": entry.name, "path": str(entry)}
                rec.update(scan_dir(entry, max_samples=args.max_samples))
                datasets.append(rec)
            elif entry.is_file():
                loose_files += 1
                try:
                    loose_bytes += entry.stat().st_size
                except OSError:
                    pass
        if loose_files:
            datasets.append({
                "kind": "raw_dataset", "dataset": "(loose_files)", "path": str(raw_root),
                "files": loose_files, "dirs": 0, "bytes": loose_bytes,
                "gb": round(loose_bytes / (1024**3), 6), "top_suffixes": [], "sample_paths": [],
            })

    grand = {
        "kind": "raw_inventory_total",
        "datasets": len(datasets),
        "files": sum(d["files"] for d in datasets),
        "bytes": sum(d["bytes"] for d in datasets),
        "gb": round(sum(d["bytes"] for d in datasets) / (1024**3), 6),
    }

    if args.format == "jsonl":
        print(json.dumps(header, ensure_ascii=False))
        for d in datasets:
            print(json.dumps(d, ensure_ascii=False))
        print(json.dumps(grand, ensure_ascii=False))
    else:
        print(f"# RAW INVENTORY (第1层,≠ processed inputs)  arch={header['arch']} root={raw_root} exists={header['exists']}")
        if not header["exists"]:
            print("!! raw 根目录不存在;用 --root 指定,或确认 $VOLC_DE_BENCH_ROOT/raw")
            return
        print("dataset\tfiles\tdirs\tGB\ttop_suffixes\tsample")
        for d in datasets:
            tops = ",".join(f"{s['suffix']}:{s['files']}" for s in d.get("top_suffixes", [])[:4]) or "—"
            sample = (d.get("sample_paths") or ["—"])[0]
            print(f"{d['dataset']}\t{d['files']}\t{d['dirs']}\t{d['gb']}\t{tops}\t{sample}")
        print(f"TOTAL\t{grand['files']}\t—\t{grand['gb']}\t({grand['datasets']} datasets)\t—")


if __name__ == "__main__":
    main()
