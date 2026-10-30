#!/usr/bin/env python3
"""perf.data → 按 DSO 归类的 CPU 采样占比（Rust 占比口径）。

口径：`perf report --sort dso --no-children` 的 self 采样占比（采样落在哪个共享库的代码里），
按库归类求和。**Rust** = daft.abi3.so（Daft 内核）+ lance.abi3.so（Lance）；Python UDF 里的 NumPy
计算记 numpy_native，解释器本身记 python_interp。Rust 调 libc（memcpy 等）记 libc_system，不并入 Rust
—— 口径偏保守，报告里注明。只对采样窗口内的进程树有效（ad_hardcase 用 --control 只开五阶段窗口）。

用法：python scripts/profiling/perf_dso_share.py <perf.data> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

CATEGORIES = (
    ("rust_daft", re.compile(r"^daft\.abi3\.so$")),
    ("rust_lance", re.compile(r"^lance\.abi3\.so$")),
    ("python_interp", re.compile(r"^(python3(\.\d+)?|libpython3[\d.]*\.so.*)$")),
    ("numpy_native", re.compile(r"(_multiarray|_umath|openblas|lapack|_pocketfft|mtrand|_generator|bit_generator)")),
    ("arrow_cpp", re.compile(r"^(libarrow|libparquet|lib\.cpython-)")),
    ("kernel", re.compile(r"^\[(kernel\.kallsyms|vdso|vectors)\]$")),
    ("libc_system", re.compile(r"^(libc\.so|libm\.so|ld-linux|libpthread|libstdc\+\+|libgcc_s|libz\.so|libdl)")),
)
_LINE = re.compile(r"^\s*([\d.]+)%\s+(\S.*?)\s*$")


def classify(dso: str) -> str:
    for name, pat in CATEGORIES:
        if pat.search(dso):
            return name
    return "other"


def dso_shares(perf_data: str) -> list[tuple[str, float]]:
    out = subprocess.run(["perf", "report", "-i", perf_data, "--sort", "dso", "--stdio", "--no-children", "-q"],
                         check=True, capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        m = _LINE.match(line)
        if m:
            rows.append((m.group(2), float(m.group(1))))
    if not rows:
        raise SystemExit(f"perf report 无采样行：{perf_data}（采样窗口是否开启？）")
    return rows


def summarize(rows: list[tuple[str, float]]) -> dict:
    cats: dict[str, float] = {}
    for dso, pct in rows:
        c = classify(dso)
        cats[c] = cats.get(c, 0.0) + pct
    cats = {k: round(v, 2) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}
    return {"metric": "self CPU samples by DSO (%)", "categories": cats,
            "rust_pct": round(cats.get("rust_daft", 0.0) + cats.get("rust_lance", 0.0), 2),
            "top_dsos": [{"dso": d, "pct": p, "category": classify(d)} for d, p in rows[:25]]}


def main() -> int:
    ap = argparse.ArgumentParser(description="perf.data -> Rust/Python/native CPU sample share")
    ap.add_argument("perf_data")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    res = summarize(dso_shares(args.perf_data))
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text)
    print(json.dumps({k: res[k] for k in ("rust_pct", "categories")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
