#!/usr/bin/env python3
"""Golden acceptance gate（设计裁定 2026-07-03 裁定③）：core pipeline 按业务产物验收。

通用 gate，标准在 configs/golden_acceptance.json。两种模式：
- **dry**（无 --result-json）：contract 结构自检 + core pipeline 不含 stub（复用 op_source_policy）。
  正式 perf 前的静态闸，不需真实产物。
- **full**（给 --result-json）：额外按每条 pipeline 的实测 result 跑 check_golden（status/output_rows/
  required columns/vector 维度/fingerprint 一致/parent_id 不断链/filter 保留剔除/Lance 可回读）。

fail 用明确 exit code（3），不只 warn。

用法::
    python scripts/validation/check_golden_acceptance.py            # dry gate（全 core）
    python scripts/validation/check_golden_acceptance.py --result-json out/results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _pipeline_ops(task_path: Path) -> list[str]:
    doc = json.loads(task_path.read_text())
    return [s.get("dj_ops") for s in (doc.get("pipeline") or []) if isinstance(s, dict) and s.get("dj_ops")]


def build_contract(golden: dict, pid: str) -> dict:
    """合并 defaults + 该 pipeline 的 contract，注入 pipeline_id。"""
    merged = dict(golden.get("defaults") or {})
    merged.update((golden.get("pipelines") or {}).get(pid) or {})
    merged["pipeline_id"] = pid
    return merged


def missing_core_errors(core: list[str], results: dict, *, full_mode: bool) -> list[str]:
    """full 模式（给了 --result-json）下 core 集合必须被结果集全覆盖；缺任一条即违规。
    否则只跑了 core 子集时，缺的那些会被当 dry-check 放行 → 误判整体通过。dry 模式不检查覆盖。"""
    if not full_mode:
        return []
    return [f"[missing] {pid}: full 模式结果集缺此 core（须全覆盖 core 集合）"
            for pid in core if results.get(pid) is None]


def resolve_targets(core: list[str], pipeline_id: str | None) -> tuple[list[str], str | None]:
    """决定本次校验的目标集合。
    - 给了 pipeline_id（单条 scope，D4 逐条收事实用）：只验这一条，且须属于 core set。
    - 未给（批次 scope）：验整个 core 集合（full 模式下须全覆盖）。
    返回 (targets, error)；error 非 None 表示非法 ID（调用方应 exit 3）。"""
    if pipeline_id is None:
        return core, None
    if pipeline_id not in core:
        return [], f"--pipeline-id {pipeline_id} 不在 core set（{len(core)} 条）"
    return [pipeline_id], None


def main() -> int:
    ap = argparse.ArgumentParser(description="golden acceptance gate for core business pipelines")
    ap.add_argument("--golden", default="configs/golden_acceptance.json")
    ap.add_argument("--classification", default="configs/pipeline_classification.json")
    ap.add_argument("--core-set", default="core_business", help="分层名（默认 core_business）")
    ap.add_argument("--result-json", default=None,
                    help="实测 run manifest（{pipeline_id: run_result}）；给了则跑 full golden 校验")
    ap.add_argument("--result-root", default=os.environ.get("VOLC_DE_BENCH_ROOT"),
                    help="解析 run manifest 里相对 Lance 路径的根（默认 $VOLC_DE_BENCH_ROOT）")
    ap.add_argument("--pipeline-id", default=None,
                    help="单条 scope：只验这一条 core pipeline（D4 逐条收事实用）；须属于 --core-set")
    args = ap.parse_args()

    from runner.golden_acceptance import check_golden, validate_contract
    from runner.golden_extract import extract_observed
    from runner.op_source_policy import find_stub_ops

    golden = json.loads((_REPO_ROOT / args.golden).read_text())
    cls = json.loads((_REPO_ROOT / args.classification).read_text())
    core = cls.get(args.core_set) or []
    targets, target_err = resolve_targets(core, args.pipeline_id)
    if target_err:
        print(f"[golden] ❌ {target_err}")
        return 3
    results = json.loads(Path(args.result_json).read_text()) if args.result_json else {}
    full_mode = args.result_json is not None

    all_errors: list[str] = []
    for pid in targets:
        contract = build_contract(golden, pid)

        # contract 结构自检
        for e in validate_contract(contract):
            all_errors.append(f"[contract] {pid}: {e}")

        # core 不含 stub（复用 D2 gate）
        tp = _REPO_ROOT / "tasks" / f"{pid}.json"
        if tp.exists():
            stubs = find_stub_ops(_pipeline_ops(tp))
            if stubs:
                all_errors.append(f"[stub] {pid}: core 含 stub {stubs}")
        else:
            all_errors.append(f"[task] {pid}: tasks/{pid}.json 缺失")

        # full 模式：有实测 run manifest 才跑业务产物校验（回读真实 Lance）
        res = results.get(pid)
        if res is not None:
            observed = extract_observed(res, contract, root=args.result_root)
            errs = check_golden(contract, observed)
            all_errors.extend(errs)
            print(f"[golden] {pid:<34} {'OK' if not errs else f'FAIL {len(errs)}'}")
        elif full_mode:
            print(f"[golden] {pid:<34} MISSING（full 模式必须有 result）")
        else:
            print(f"[golden] {pid:<34} dry-check（无 result；仅 contract+stub）")

    all_errors.extend(missing_core_errors(targets, results, full_mode=full_mode))
    scope = f"single:{args.pipeline_id}" if args.pipeline_id else "batch"
    print(f"[golden] targets={len(targets)}/{len(core)} 条，scope={scope}，"
          f"mode={'full' if full_mode else 'dry'}，违规 {len(all_errors)}")
    if all_errors:
        for e in all_errors[:40]:
            print(f"  ❌ {e}")
        print("[golden] ❌ golden acceptance 未通过")
        return 3
    print("[golden] ✅ golden acceptance 通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
