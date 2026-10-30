#!/usr/bin/env python3
"""跨机媒体 manifest 同源校验(按内容 sha256,不靠行数/字节)。

为什么需要:check_input_parity.py 的 manifest 分支只验"同机两引擎读同一文件 + 抽样存在",
保证不了**跨机同源**——video_clip_etl 两机各从不对齐的 raw 建 manifest,行数都是 20 但
内容不同(实测 bytes 0.00253GB vs 0.006755GB)。本脚本按每文件 sha256 比对,一眼定位分歧。

前提:manifest 由 build_file_manifest_dataset.py(已记 sha256/bytes)生成。

用法:
    # 单文件:打印同源指纹(rollup sha256)
    python scripts/validation/check_media_parity.py --manifest video_manifest.aarch64.jsonl
    # 两机比对:两台各自的 manifest 放一起(或 scp/贴回),按 sha256 diff
    python scripts/validation/check_media_parity.py \
        --manifest video_manifest.aarch64.jsonl video_manifest.x86_64.jsonl
退出码:同源 0 / 分歧或缺指纹 1。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def load_manifest(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fingerprint(rows: list[dict]) -> dict:
    shas = [r.get("sha256") for r in rows if r.get("sha256")]
    total_bytes = sum(int(r["bytes"]) for r in rows if isinstance(r.get("bytes"), int))
    rollup = hashlib.sha256()
    for s in sorted(shas):
        rollup.update(s.encode())
    return {
        "rows": len(rows),
        "hashed": len(shas),
        "missing_hash": len(rows) - len(shas),
        "total_bytes": total_bytes,
        "rollup_sha256": rollup.hexdigest() if shas else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="跨机媒体 manifest 同源校验(按 sha256)")
    ap.add_argument("--manifest", nargs="+", required=True, metavar="FILE",
                    help="1 个=打印指纹;2 个=两机比对")
    ap.add_argument("--max-list", type=int, default=10, help="最多列出多少条分歧文件")
    args = ap.parse_args()

    mans = [Path(m) for m in args.manifest]
    for m in mans:
        if not m.is_file():
            raise SystemExit(f"manifest 不存在: {m}")

    if len(mans) == 1:
        fp = fingerprint(load_manifest(mans[0]))
        print(f"===== 媒体 manifest 指纹: {mans[0]} =====")
        print(json.dumps(fp, ensure_ascii=False, indent=2))
        if fp["missing_hash"]:
            print(f"[WARN] {fp['missing_hash']} 行无 sha256(用 build_file_manifest_dataset.py 重建,别加 --no-hash)")
            sys.exit(1)
        sys.exit(0)

    # 两机比对
    a_rows, b_rows = load_manifest(mans[0]), load_manifest(mans[1])
    fa, fb = fingerprint(a_rows), fingerprint(b_rows)
    print(f"===== 跨机同源比对 =====\nA: {mans[0]}\nB: {mans[1]}")
    print(f"A: rows={fa['rows']} bytes={fa['total_bytes']} rollup={fa['rollup_sha256']}")
    print(f"B: rows={fb['rows']} bytes={fb['total_bytes']} rollup={fb['rollup_sha256']}")

    if fa["missing_hash"] or fb["missing_hash"]:
        print(f"[FAIL] 有 manifest 缺 sha256(A 缺{fa['missing_hash']} / B 缺{fb['missing_hash']})——重建后再比")
        sys.exit(1)

    if fa["rollup_sha256"] == fb["rollup_sha256"]:
        print("\n[PASS] rollup sha256 一致 → 两机内容同源 ✅")
        sys.exit(0)

    # 按 sha256 定位分歧
    sa = {r["sha256"]: r.get("basename", "?") for r in a_rows if r.get("sha256")}
    sb = {r["sha256"]: r.get("basename", "?") for r in b_rows if r.get("sha256")}
    only_a = sorted(set(sa) - set(sb))
    only_b = sorted(set(sb) - set(sa))
    common = set(sa) & set(sb)
    print(f"\n[FAIL] rollup 不一致 → 不同源。共有 {len(common)} 个相同内容文件;"
          f"仅 A 有 {len(only_a)};仅 B 有 {len(only_b)}")
    if only_a:
        print(f"  仅 A({mans[0].name})独有(前{args.max_list}):")
        for s in only_a[: args.max_list]:
            print(f"    {s[:16]}  {sa[s]}")
    if only_b:
        print(f"  仅 B({mans[1].name})独有(前{args.max_list}):")
        for s in only_b[: args.max_list]:
            print(f"    {s[:16]}  {sb[s]}")
    print("\n修法:两机用同一份对齐后的 raw + 相同 --limit 重建 manifest,或把同源 manifest 直接分发到两机。")
    sys.exit(1)


if __name__ == "__main__":
    main()
