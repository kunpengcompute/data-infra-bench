#!/usr/bin/env python3
"""为核心输入建 `.mirror.meta.json` sidecar（带 dataset_fingerprint），供 golden input_fingerprint。

背景：canonical media Lance（image 等）由 build_media_lance 写了 sidecar → golden 通过；
text Lance 无 sidecar → golden 缺 input_fingerprint。本工具用**通用内容指纹**
（runner.input_fingerprint，schema/顺序无关、跨机稳定）为任意 Lance/JSONL 输入生成 sidecar，
落到 input_loader 约定的同名路径 `<base>.mirror.meta.json`。

**非伪造**：指纹完全由真实输入内容推导（读全表逐行哈希）。一次性生成随数据集存，不在每轮 run
重算（不污染 timing），两机同源 → 同指纹（parity 稳定）。

用法::
    # Lance 输入
    python scripts/data/build_input_fingerprint_sidecar.py \
        --input $VOLC_DE_BENCH_ROOT/fixtures/text_fineweb_edu_s0.lance
    # JSONL manifest 输入
    python scripts/data/build_input_fingerprint_sidecar.py \
        --input $VOLC_DE_BENCH_ROOT/fixtures/media/pdf_manifest.jsonl

默认写 <input 去扩展名>.mirror.meta.json；--force 覆盖既有 sidecar。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _read_rows(input_path: Path) -> list:
    """读 Lance（目录）或 JSONL（文件）为 python 行列表。"""
    if input_path.is_dir() or input_path.suffix == ".lance":
        import lance
        return lance.dataset(str(input_path)).to_table().to_pylist()
    rows = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _sidecar_path(input_path: Path) -> Path:
    # 与 input_loader._load_canonical_media_sidecar 约定一致：<name 去 .lance> + .mirror.meta.json
    base = input_path.name
    for suf in (".lance", ".jsonl", ".json"):
        if base.endswith(suf):
            base = base[: -len(suf)]
            break
    return input_path.parent / f"{base}.mirror.meta.json"


def main() -> int:
    ap = argparse.ArgumentParser(description="为核心输入生成内容指纹 sidecar")
    ap.add_argument("--input", required=True, help="Lance 目录或 JSONL manifest 路径")
    ap.add_argument("--out", default=None, help="sidecar 输出路径（默认同名 .mirror.meta.json）")
    ap.add_argument("--force", action="store_true", help="覆盖既有 sidecar")
    args = ap.parse_args()

    from runner.input_fingerprint import content_fingerprint_generic

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[sidecar] ❌ 输入不存在: {input_path}", file=sys.stderr)
        return 3
    out = Path(args.out) if args.out else _sidecar_path(input_path)
    if out.exists() and not args.force:
        print(f"[sidecar] 跳过（已存在，--force 覆盖）: {out}")
        return 0

    rows = _read_rows(input_path)
    fp = content_fingerprint_generic(rows)
    meta = {
        "source_lance_path": str(input_path),
        "source_lance_version": None,
        "dataset_fingerprint": fp,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "row_count": len(rows),
        "checksum_rollup": fp,  # 通用指纹已是内容 rollup；与 media sidecar 字段对齐
        "fingerprint_algo": "content_fingerprint_generic",
    }
    out.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"[sidecar] ✅ {input_path} → {out}")
    print(f"[sidecar]   rows={len(rows)} dataset_fingerprint={fp[:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
