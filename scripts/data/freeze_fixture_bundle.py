#!/usr/bin/env python3
"""计算 / 写入 / 校验 fixture bundle 的仓库内冻结记录。

    # 在生成 bundle 的那台机器上冻结（写入组成项哈希，然后提交该记录文件）
    python scripts/data/freeze_fixture_bundle.py --record configs/fixture_freeze/text_neardup_s0.json --write
    # 拷到其他机器后、正式运行前校验（不一致退出码 1）
    python scripts/data/freeze_fixture_bundle.py --record configs/fixture_freeze/text_neardup_s0.json --check

文件路径按记录里的相对路径从 $VOLC_DE_BENCH_ROOT 解析；可用 --root 覆盖。
--write 拒绝覆盖已冻结的不同值（需先人工把 status 改回 pending，并说明原因）。
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from runner.fixture_bundle import compute_bundle, load_record, verify  # noqa: E402


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--record", required=True, help="configs/fixture_freeze/<fixture_id>.json")
    ap.add_argument("--root", default=None, help="data root (default $VOLC_DE_BENCH_ROOT)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args()

    record_path = Path(args.record)
    if not record_path.is_absolute():
        record_path = _REPO_ROOT / record_path
    record = load_record(record_path)
    computed = compute_bundle(record, args.root)
    bad = [k for k, ok in computed["consistency"].items() if not ok]
    if bad:
        print(f"[freeze] ❌ consistency checks failed: {bad}")
        return 1

    if args.check:
        errors = verify(record, computed)
        for e in errors:
            print(f"[freeze] ❌ {e}")
        print(f"[freeze] {'✅ bundle matches the freeze record' if not errors else '❌ bundle refused'} "
              f"bundle_sha256={computed['bundle_sha256'][:16]}…")
        return 0 if not errors else 1

    if record.get("status") == "frozen" and record.get("bundle_sha256") != computed["bundle_sha256"]:
        print("[freeze] ❌ record is already frozen with a different bundle; refusing to overwrite. "
              "Set status back to pending deliberately if the bundle really must change.")
        return 1
    record.update({
        "status": "frozen",
        "components": computed["components"],
        "bundle_sha256": computed["bundle_sha256"],
        "frozen": {"at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "arch": platform.machine(), "repo_git_sha": _git_sha()},
    })
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[freeze] ✅ wrote {record_path} bundle_sha256={computed['bundle_sha256']}")
    print("[freeze] commit this record; copy the bundle files unchanged to other machines and run --check there")
    return 0


if __name__ == "__main__":
    sys.exit(main())
