#!/usr/bin/env python3
"""D2 修缮校验：core business pipeline 的算子不得使用 stub（设计裁定 2026-07-03 裁定③ fail 条件）。

读 `configs/pipeline_classification.json` 的 core_business 名单 → 逐条 task JSON 取算子链 →
`op_source_policy.find_stub_ops` 检出仍是 stub 的算子。任一 core pipeline 含 stub → exit 3。
parity/engine_best/legacy 不校验（可含 stub/近似）。未登记算子 loud fail。

用法::
    python scripts/validation/check_op_sources.py            # 校验 configs 里全部 core
    python scripts/validation/check_op_sources.py --task tasks/audio_asr_prep_canonical.json  # 单条
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _pipeline_ops(task_path: Path) -> list[str]:
    doc = json.loads(task_path.read_text())
    return [s.get("dj_ops") for s in (doc.get("pipeline") or []) if isinstance(s, dict) and s.get("dj_ops")]


def main() -> int:
    ap = argparse.ArgumentParser(description="check core business pipelines use no stub ops (D2)")
    ap.add_argument("--task", action="append", default=None, help="显式校验的 task JSON（可多次）；默认取 core_business")
    ap.add_argument("--classification", default="configs/pipeline_classification.json")
    args = ap.parse_args()

    from runner.op_source_policy import find_stub_ops

    if args.task:
        core = [Path(t).stem for t in args.task]
    else:
        cls = json.loads((_REPO_ROOT / args.classification).read_text())
        core = cls.get("core_business") or []

    bad = {}
    checked = 0
    for name in core:
        tp = _REPO_ROOT / "tasks" / f"{name}.json"
        if not tp.exists():
            print(f"[check-op-sources] ⚠️ task 缺失: {name}.json（跳过）")
            continue
        checked += 1
        stubs = find_stub_ops(_pipeline_ops(tp))
        status = "OK" if not stubs else f"STUB: {stubs}"
        print(f"[check-op-sources] {name:<34} {status}")
        if stubs:
            bad[name] = stubs

    print(f"[check-op-sources] checked={checked} core pipelines, {len(bad)} 含 stub")
    if bad:
        print("[check-op-sources] ❌ core pipeline 含 stub_todo（设计裁定③ fail 条件）——需接真算子或移出 core")
        return 3
    print("[check-op-sources] ✅ 所有 core pipeline 无 stub")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
