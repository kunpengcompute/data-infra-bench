#!/usr/bin/env python3
"""P5-A 跨机可复现预检 CLI（不跑 pipeline、不产性能数、不解封 unblock_perf）。

只关闭 **input parity / env 一致 / git SHA·clean** 三门禁。用法::

    # 每机各跑一次，产结构化 manifest（arch 自动带进文件名更清楚）
    python scripts/validation/preflight_repro.py --collect --out preflight_$(uname -m).json

    # 两机汇总校验（无共享 FS 时把两份 manifest 拷到一处）
    python scripts/validation/preflight_repro.py --compare preflight_aarch64.json preflight_x86_64.json \\
        --out $OUT/p5a_report.json
    echo $?   # 0=三门禁关闭；3=未通过（缺 sidecar/环境硬不一致/dirty/SHA 不同）

manifest 里 11 Core 的 freeze sidecar 取 $VOLC_DE_BENCH_ROOT/fixtures/frozen/<pipeline>.scale.freeze.json；
缺则 present=False（汇总判缺、loud fail）。scale 尚未冻结时本预检会如实报"缺 sidecar"，属正常未就绪。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_perf_env_fingerprint():
    """加载 scripts/ops/perf_env_fingerprint.py（非包，按文件路径导入）。"""
    path = _REPO_ROOT / "scripts" / "ops" / "perf_env_fingerprint.py"
    spec = importlib.util.spec_from_file_location("perf_env_fingerprint", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=str(_REPO_ROOT),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def _sidecar_loader(path: str):
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def do_collect(args) -> int:
    from runner.repro_preflight import build_manifest, collect_sidecar, core_pipelines

    penv = _load_perf_env_fingerprint()
    classification = json.loads((_REPO_ROOT / args.classification).read_text(encoding="utf-8"))
    cores = core_pipelines(classification)

    root = args.root or os.environ.get("VOLC_DE_BENCH_ROOT") or str(_REPO_ROOT)
    sidecar_root = str(Path(root) / "fixtures" / "frozen")
    sidecars = [collect_sidecar(pid, sidecar_root, _sidecar_loader) for pid in cores]

    manifest = build_manifest(
        arch=platform.machine(),
        git_sha=_git("rev-parse", "HEAD") or None,
        git_dirty=bool(_git("status", "--porcelain")),
        env_fingerprint=penv.collect(),
        sidecars=sidecars,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )
    out = args.out or f"preflight_{platform.machine()}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    present = sum(1 for s in sidecars if s["present"])
    print(f"[p5a-collect] arch={manifest['arch']} sha={(manifest['git']['sha'] or '?')[:12]} "
          f"clean={manifest['git']['clean']} sidecars={present}/{len(cores)} → {out}")
    if present < len(cores):
        miss = [s["pipeline"] for s in sidecars if not s["present"]]
        print(f"[p5a-collect] ⚠️ 缺 freeze sidecar {len(miss)} 条: {miss}（scale 未冻结前属正常，汇总会判未就绪）")
    return 0


def do_compare(args) -> int:
    from runner.repro_preflight import compare_manifests

    penv = _load_perf_env_fingerprint()
    a = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
    b = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
    report = compare_manifests(a, b, env_diff_fn=penv.diff)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    g = report["git"]
    print(f"[p5a-compare] {a.get('arch')} vs {b.get('arch')}  SHA_match={g['sha_match']}")
    print(f"[p5a-compare] env 硬性不一致={len(report['env_hard_diff'])}  软性={len(report['env_soft_diff'])}")
    for pid, pr in report["pipelines"].items():
        if pr["ok"]:
            basis = pr.get("parity_basis", "physical_sidecar")
            layout = pr.get("physical_layout_diffs") or []
            tag = f"OK ({basis})"
            if layout:
                tag += f"; 物理布局差异仅记录={len(layout)}"
        else:
            tag = f"FAIL {pr['issues']}"
        print(f"[p5a-compare]   {pid:<34} {tag}")
    if report["pass"]:
        print(f"[p5a-compare] ✅ P5-A 通过：input/env/SHA 三门禁关闭（不代表 perf 解封）。报告: {args.out or '(未写)'}")
        return 0
    print(f"[p5a-compare] 未通过 {len(report['errors'])} 项：")
    for e in report["errors"][:40]:
        print(f"  ❌ {e}")
    print(f"[p5a-compare] ❌ P5-A NOT READY。报告: {args.out or '(未写)'}")
    return 3


def main() -> int:
    ap = argparse.ArgumentParser(description="P5-A cross-machine reproducibility preflight (no perf, no unblock)")
    ap.add_argument("--collect", action="store_true", help="每机采集：产 preflight manifest")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None, help="两机汇总校验：两份 manifest")
    ap.add_argument("--out", default=None, help="输出路径（collect=manifest；compare=report）")
    ap.add_argument("--root", default=None, help="数据根（找 freeze sidecar；默认 $VOLC_DE_BENCH_ROOT）")
    ap.add_argument("--classification", default="configs/pipeline_classification.json")
    args = ap.parse_args()

    if args.collect and args.compare:
        ap.error("--collect 与 --compare 二选一")
    if args.collect:
        return do_collect(args)
    if args.compare:
        return do_compare(args)
    ap.error("需 --collect 或 --compare")


if __name__ == "__main__":
    raise SystemExit(main())
