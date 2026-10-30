#!/usr/bin/env python3
"""D4 input parity gate（设计裁定 2026-07-03 D4 框架第一阶段）。

对比 ARM/x86 两份 freeze sidecar：files/bytes/sha256 rollup/rows/partition/source·version
（+ 两侧都采到的模态度量）。任一不一致 → exit 3。scale perf 前**必须**过此 gate。

同时报告解封状态：阈值 TBD（框架期）即使 parity 一致，正式 scale perf 仍暂停——
parity pass 不等于 perf 解封。

用法::
    python scripts/validation/check_scale_parity.py --a <arm>.freeze.json --b <x86>.freeze.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description="D4 跨机 scale 输入 parity gate")
    ap.add_argument("--a", required=True, help="sidecar A（如 ARM）")
    ap.add_argument("--b", required=True, help="sidecar B（如 x86）")
    args = ap.parse_args()

    from runner.scale_freeze import compare_sidecars

    a = json.loads(Path(args.a).read_text())
    b = json.loads(Path(args.b).read_text())

    diffs = compare_sidecars(a, b)
    pipe = a.get("pipeline", "?")
    if diffs:
        print(f"[scale-parity] ❌ {pipe} 两机输入不一致（{len(diffs)}）：")
        for d in diffs:
            print(f"  ❌ {d}")
        print("[scale-parity] scale perf 禁止：先对齐两机输入。")
        return 3

    print(f"[scale-parity] ✅ {pipe} 两机输入一致"
          f"（files={a.get('files')} bytes={a.get('bytes')} rollup={str(a.get('sha256_rollup'))[:12]}…）")
    # parity 一致 ≠ perf 解封：阈值 TBD 时仍暂停
    unblocked = bool(a.get("perf_unblocked")) and bool(b.get("perf_unblocked"))
    if not unblocked:
        print("[scale-parity] ⚠️ 阈值未拍板（perf_unblocked=false）：parity 通过但正式 scale perf 仍暂停。")
    else:
        print("[scale-parity] perf_unblocked=true：scale perf 前置已满足。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
