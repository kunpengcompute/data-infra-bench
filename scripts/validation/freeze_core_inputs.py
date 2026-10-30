#!/usr/bin/env python3
"""批量生成 P5-A 所需的 11 条 Core 输入 freeze sidecar。

此工具只冻结当前 canonical 输入的身份（文件、字节、哈希、Lance 行数/分片）；不运行
pipeline、不调整 scale 阈值，也不会修改 ``unblock_perf``。两台机器各运行一次后，再用
``preflight_repro.py --collect/--compare`` 检查跨机输入一致性。

任务输入由 ``configs/pipeline_classification.json`` 的 ``core_business`` 和对应 task JSON
自动解析，避免手工维护一份容易漂移的 11 条路径表。支持的输入类型仅为当前 Core 使用的
``lance`` 与 ``file_manifest``；缺 task、缺路径、路径不存在或未知 kind 均会在写文件前
loud fail。

示例::

    export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
    python scripts/validation/freeze_core_inputs.py --dry-run
    python scripts/validation/freeze_core_inputs.py
    python scripts/validation/preflight_repro.py --collect \\
      --out "$VOLC_DE_BENCH_ROOT/bench-results/p5a/preflight_$(uname -m).json"
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_INPUT_PATH_KEY = {
    "lance": "path",
    "file_manifest": "manifest_path",
}


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def _resolve_input_path(raw_path: str, data_root: Path) -> Path:
    """解析 task 中的输入路径；绝对路径保持不变，相对路径相对数据根。"""
    path = Path(raw_path)
    return path if path.is_absolute() else data_root / path


def resolve_core_inputs(
    classification: Mapping[str, Any],
    *,
    task_root: Path,
    data_root: Path,
) -> tuple[list[dict[str, str]], list[str]]:
    """从 Core task 解析输入，返回映射和完整错误列表，不做文件写入。"""
    resolved: list[dict[str, str]] = []
    errors: list[str] = []

    for pipeline in classification.get("core_business") or []:
        task_path = task_root / f"{pipeline}.json"
        if not task_path.is_file():
            errors.append(f"{pipeline}: task 不存在: {task_path}")
            continue
        try:
            task = json.loads(task_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{pipeline}: task 读入失败: {exc}")
            continue

        input_cfg = task.get("input") or {}
        kind = input_cfg.get("kind")
        key = _INPUT_PATH_KEY.get(kind)
        raw_path = input_cfg.get(key) if key else None
        if not raw_path:
            expected = f"input.{key}" if key else "受支持的 input.kind"
            errors.append(f"{pipeline}: kind={kind!r} 缺 {expected}")
            continue
        input_path = _resolve_input_path(str(raw_path), data_root)
        if not input_path.exists():
            errors.append(f"{pipeline}: 输入不存在: {input_path}")
            continue
        resolved.append({
            "pipeline": str(pipeline),
            "kind": str(kind),
            "input_path": str(input_path),
        })
    return resolved, errors


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="批量冻结 P5-A 11 Core 当前输入（不跑 perf、不解封 perf）"
    )
    ap.add_argument(
        "--root",
        default=os.environ.get("VOLC_DE_BENCH_ROOT"),
        help="数据根；默认 $VOLC_DE_BENCH_ROOT（相对 task 输入路径据此解析）",
    )
    ap.add_argument("--classification", default="configs/pipeline_classification.json")
    ap.add_argument("--scale-config", default="configs/scale_freeze.json")
    ap.add_argument(
        "--out-dir",
        default=None,
        help="sidecar 目录；默认 <root>/fixtures/frozen",
    )
    ap.add_argument(
        "--pipeline",
        action="append",
        default=None,
        help="只冻结指定 Core pipeline（可重复）；默认全部 11 条",
    )
    ap.add_argument("--dry-run", action="store_true", help="只显示输入映射，不度量或写入")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.root:
        print("[freeze-core] ❌ 未给 --root 且 $VOLC_DE_BENCH_ROOT 未设")
        return 3

    data_root = Path(args.root).resolve()
    classification_path = _REPO_ROOT / args.classification
    scale_config_path = _REPO_ROOT / args.scale_config
    classification = json.loads(classification_path.read_text(encoding="utf-8"))
    core = list(classification.get("core_business") or [])
    wanted = list(args.pipeline or core)
    unknown = sorted(set(wanted) - set(core))
    if unknown:
        print(f"[freeze-core] ❌ 非 core_business pipeline: {unknown}")
        return 3

    selected_classification = {"core_business": wanted}
    all_resolved, errors = resolve_core_inputs(
        selected_classification,
        task_root=_REPO_ROOT / "tasks",
        data_root=data_root,
    )
    if errors:
        print(f"[freeze-core] ❌ 输入预检失败 {len(errors)} 条；不写任何 sidecar：")
        for error in errors:
            print(f"  - {error}")
        return 3
    by_pipeline = {item["pipeline"]: item for item in all_resolved}
    selected = [by_pipeline[pipeline] for pipeline in wanted]

    scale_config = json.loads(scale_config_path.read_text(encoding="utf-8"))
    missing_config = [item["pipeline"] for item in selected
                      if item["pipeline"] not in (scale_config.get("pipelines") or {})]
    missing_modality = [item["pipeline"] for item in selected
                        if not ((scale_config.get("pipelines") or {}).get(item["pipeline"]) or {}).get("modality")]
    if missing_config or missing_modality:
        print("[freeze-core] ❌ scale 配置预检失败；不写任何 sidecar：")
        if missing_config:
            print(f"  - 未登记 pipeline: {missing_config}")
        if missing_modality:
            print(f"  - 未声明 modality: {missing_modality}")
        return 3

    print(f"[freeze-core] root={data_root} targets={len(selected)}/{len(core)}")
    for item in selected:
        print(f"[freeze-core]   {item['pipeline']:<34} {item['kind']:<13} {item['input_path']}")
    if args.dry_run:
        print("[freeze-core] dry-run：未度量、未写 sidecar。")
        return 0

    from runner.scale_freeze import build_sidecar

    out_dir = Path(args.out_dir) if args.out_dir else data_root / "fixtures" / "frozen"
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = _git_commit()
    for item in selected:
        pipeline = item["pipeline"]
        modality = (scale_config["pipelines"][pipeline] or {}).get("modality")
        sidecar = build_sidecar(
            pipeline,
            modality,
            item["input_path"],
            scale_config,
            git_commit=commit,
        )
        out = out_dir / f"{pipeline}.scale.freeze.json"
        out.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[freeze-core] ✓ {pipeline}: files={sidecar['files']} rows={sidecar['rows']} "
            f"rollup={sidecar['sha256_rollup'][:12]}… status={sidecar['threshold_status']} → {out}"
        )
    print(
        f"[freeze-core] ✅ sidecars={len(selected)}/{len(core)}；"
        "仅冻结输入身份，阈值与 unblock_perf 均未改变。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
