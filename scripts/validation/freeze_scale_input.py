#!/usr/bin/env python3
"""D4 freeze sidecar 生成器（设计裁定 2026-07-03 D4 框架第一阶段）。

度量一份 scale 输入（Lance/manifest/媒体目录），落 freeze sidecar：
files/bytes/sha256 rollup/rows/partition/source·version/模态度量/溯源。scale profile
跑前必须先有 sidecar（本脚本产出），且阈值 TBD 时**不解封正式 perf**。

用法::
    python scripts/validation/freeze_scale_input.py \
        --pipeline pipeline_text_vectorize_full_min \
        --input $VOLC_DE_BENCH_ROOT/fixtures/text_vectorize_full_min_out.lance \
        [--metric duration_s=1234 --metric segments=50] \
        [--out <path>]

默认落盘 $VOLC_DE_BENCH_ROOT/fixtures/frozen/<pipeline>.scale.freeze.json。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _parse_metric(kv: str):
    if "=" not in kv:
        raise argparse.ArgumentTypeError(f"--metric 需 key=value: {kv!r}")
    k, v = kv.split("=", 1)
    try:
        v2: object = int(v)
    except ValueError:
        try:
            v2 = float(v)
        except ValueError:
            v2 = v
    return (k, v2)


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 D4 scale freeze sidecar")
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--input", required=True, help="scale 输入路径（Lance/manifest/媒体目录）")
    ap.add_argument("--scale-config", default="configs/scale_freeze.json")
    ap.add_argument("--metric", action="append", default=[], type=_parse_metric,
                    help="模态特有度量 key=value（如 duration_s=1234），可多次")
    ap.add_argument("--out", default=None,
                    help="sidecar 落盘路径；默认 $VOLC_DE_BENCH_ROOT/fixtures/frozen/<pipeline>.scale.freeze.json")
    args = ap.parse_args()

    from runner.scale_freeze import build_sidecar

    scale_config = json.loads((_REPO_ROOT / args.scale_config).read_text())
    pipe_cfg = (scale_config.get("pipelines") or {}).get(args.pipeline)
    if not pipe_cfg:
        print(f"[freeze] ❌ scale_config.pipelines 无 {args.pipeline}（不把未登记 pipeline 当 scale）")
        return 3
    modality = pipe_cfg.get("modality")
    if not modality:
        print(f"[freeze] ❌ {args.pipeline} 未声明 modality")
        return 3

    sidecar = build_sidecar(
        args.pipeline, modality, args.input, scale_config,
        extra_metrics=dict(args.metric),
        git_commit=_git_commit(),
    )

    out = args.out
    if out is None:
        root = os.environ.get("VOLC_DE_BENCH_ROOT")
        if not root:
            print("[freeze] ❌ 未给 --out 且 $VOLC_DE_BENCH_ROOT 未设，无法确定落盘路径")
            return 3
        out = str(Path(root) / "fixtures" / "frozen" / f"{args.pipeline}.scale.freeze.json")
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2))

    status = sidecar["threshold_status"]
    print(f"[freeze] {args.pipeline} → {out_path}")
    print(f"[freeze]   files={sidecar['files']} bytes={sidecar['bytes']} "
          f"rows={sidecar['rows']} rollup={sidecar['sha256_rollup'][:12]}…")
    print(f"[freeze]   threshold_status={status} perf_unblocked={sidecar['perf_unblocked']}")
    if status == "TBD":
        print("[freeze]   ⚠️ 阈值 TBD：sidecar 已生成（框架 dry-run），但正式 scale perf 仍暂停。")
    elif status == "below":
        print(f"[freeze]   ⚠️ 未达标: {sidecar['unmet_thresholds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
