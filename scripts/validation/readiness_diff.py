#!/usr/bin/env python3
"""两机数据就绪 diff：核对 ARM/x86 是否下了**同一份**数据(整机对比公平前提)。

无 scp：每机 `--summary <readiness.json>` 输出 `arch\\tdataset\\tfiles\\tgb` 几行,
复制粘贴汇到一处,`--diff` 列出每数据集两机 files/GB 是否对齐。

用法:
    # 每机(readiness JSON 在 outputs/realdata_readiness/<arch>/ 下):
    python3 scripts/validation/readiness_diff.py --summary "$VOLC_DE_BENCH_ROOT/outputs/realdata_readiness/$(uname -m)/"*.json
    # 两机 summary 汇到一文件后:
    python3 scripts/validation/readiness_diff.py --diff both.txt
"""
from __future__ import annotations

import argparse
import json
import sys


def _find_datasets(obj) -> list[dict]:
    """递归找出所有 {dataset, files, ...} 摘要对象。"""
    found = []
    if isinstance(obj, dict):
        if "dataset" in obj and "files" in obj:
            found.append(obj)
        for v in obj.values():
            found.extend(_find_datasets(v))
    elif isinstance(obj, list):
        for v in obj:
            found.extend(_find_datasets(v))
    return found


def _find_arch(obj) -> str:
    if isinstance(obj, dict):
        if isinstance(obj.get("arch"), str):
            return obj["arch"]
        for v in obj.values():
            a = _find_arch(v)
            if a:
                return a
    return ""


def summary(json_path: str) -> str:
    doc = json.load(open(json_path, encoding="utf-8"))
    arch = _find_arch(doc) or "?"
    out = []
    for d in _find_datasets(doc):
        gb = d.get("gb", 0)
        out.append(f"{arch}\t{d.get('dataset')}\t{d.get('files')}\t{round(float(gb), 2) if gb else 0}")
    return "\n".join(out)


def diff(lines: list[str]) -> str:
    # dataset -> {arch: (files, gb)}
    by_ds: dict[str, dict] = {}
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split("\t")
        if len(parts) < 4:
            continue
        arch, ds, files, gb = parts[0], parts[1], parts[2], parts[3]
        by_ds.setdefault(ds, {})[arch] = (files, gb)
    arches = sorted({a for v in by_ds.values() for a in v})
    out = ["# 两机数据就绪 diff", "", f"| 数据集 | {' | '.join(arches)} | 对齐? |", "|---|" + "---|" * (len(arches) + 1)]
    n_bad = 0
    for ds in sorted(by_ds):
        cells = []
        files_set = set()
        for a in arches:
            fv = by_ds[ds].get(a)
            if fv:
                cells.append(f"{fv[0]}片/{fv[1]}G")
                files_set.add(fv[0])
            else:
                cells.append("—")
                files_set.add(None)
        aligned = len(files_set) == 1 and None not in files_set
        if not aligned:
            n_bad += 1
        out.append(f"| {ds} | {' | '.join(cells)} | {'✅' if aligned else '❌'} |")
    out.append("")
    out.append(f"对齐: {len(by_ds) - n_bad}/{len(by_ds)};**不对齐 {n_bad} 个 → 整机对比前需补齐**。" if n_bad
               else "✅ 全部对齐,可进整机对比。")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="两机数据就绪 diff")
    ap.add_argument("--summary", nargs="+", metavar="READINESS_JSON", help="输出本机 summary(几行,供粘贴汇总)")
    ap.add_argument("--diff", nargs="+", metavar="FILE", help="对两机 summary 文件做 diff")
    args = ap.parse_args()
    if args.summary:
        for p in args.summary:
            print(summary(p))
    elif args.diff:
        lines = []
        for fn in args.diff:
            with open(fn, encoding="utf-8") as f:
                lines.extend(f.readlines())
        print(diff(lines))
    else:
        ap.error("需 --summary 或 --diff")


if __name__ == "__main__":
    main()
