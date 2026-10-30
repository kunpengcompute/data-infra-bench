#!/usr/bin/env python3
"""一次性迁移工具:把 file_manifest 的**绝对 file_path 转相对数据根**(可移植),不就地批改。

背景:manifest 存机器绝对路径 → 跨机不可用(例如 image 尺寸读成 0)。本工具**默认 --dry-run
只报告不写**;给 --out-dir 才产出新的 portable JSONL,人工核对后**再手动替换**原 manifest。

规则(设计裁定 2026-08-05 裁定):
- 仅处理 file_manifest 类 JSONL(默认 fixtures/media/*.jsonl;行内须有目标字段);
- `$VOLC_DE_BENCH_ROOT` 下的绝对 file_path → 相对;
- 绝对但不在数据根内 / URL・对象存储 URI / 空字段 → **保留并计 skipped**;
- **不碰 canonical Lance 的 file_path**(另一条契约,单独核定;本工具只碰 .jsonl);
- 每文件报 converted/unchanged/skipped/missing;逐行校验转换后路径可由 loader 解析且**文件存在**;
- 路径串变 → 内容指纹变 → **freeze sidecar / DJ mirror 会失效**:工具明确输出**新指纹**并要求重建,
  不静默沿用旧指纹。

用法::

    # 1) dry-run(默认):只报告,不写任何文件
    python scripts/data/migrate_manifest_to_portable.py fixtures/media/image_manifest.jsonl
    # 2) 产出 portable 新文件到 out-dir(不改原文件),核对后手动替换
    python scripts/data/migrate_manifest_to_portable.py fixtures/media/*.jsonl --out-dir /tmp/portable
"""
from __future__ import annotations

import argparse
import glob as _glob
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from paths import portable_data_path, resolve_data_path  # noqa: E402


def _is_uri(s: str) -> bool:
    return "://" in s


def _classify(raw: str) -> tuple[str, str]:
    """返回 (action, new_value)。action ∈ converted/unchanged/skipped_empty/skipped_uri/skipped_outside_root。"""
    if not raw:
        return "skipped_empty", raw
    if _is_uri(raw):
        return "skipped_uri", raw
    new = portable_data_path(raw)
    if new != raw:
        return "converted", new                     # 绝对且在数据根内 → 相对
    if os.path.isabs(raw):
        return "skipped_outside_root", raw           # 绝对但不在数据根 → 保留
    return "unchanged", raw                          # 已是相对(可移植)


def _content_fingerprint(rows: list[dict]) -> str:
    from runner.input_fingerprint import content_fingerprint_generic
    return content_fingerprint_generic(rows)


def migrate_one(path: Path, field: str, out_dir: Path | None) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 非 file_manifest(行内无该字段)→ 跳过整文件
    if not rows or not any(field in r for r in rows):
        return {"file": str(path), "is_file_manifest": False}

    counts = {"converted": 0, "unchanged": 0, "skipped": 0, "missing": 0}
    new_rows: list[dict] = []
    skipped_detail: list[str] = []
    missing_detail: list[str] = []
    for r in rows:
        raw = str(r.get(field) or "")
        action, new_val = _classify(raw)
        nr = {**r, field: new_val} if new_val != raw else dict(r)
        if action == "converted":
            counts["converted"] += 1
        elif action == "unchanged":
            counts["unchanged"] += 1
        else:  # skipped_*
            counts["skipped"] += 1
            skipped_detail.append(f"{action}:{raw or '<empty>'}")
        # 逐行校验:转换/保留后能否由 loader 解析且文件存在(URI 不校验存在性)
        if new_val and not _is_uri(new_val):
            if not resolve_data_path(new_val).exists():
                counts["missing"] += 1
                missing_detail.append(new_val)
        new_rows.append(nr)

    old_fp = _content_fingerprint(rows)
    new_fp = _content_fingerprint(new_rows)
    written = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        written = out_dir / path.name
        with open(written, "w", encoding="utf-8") as f:
            for nr in new_rows:
                f.write(json.dumps(nr, ensure_ascii=False) + "\n")
    return {"file": str(path), "is_file_manifest": True, "rows": len(rows), "counts": counts,
            "old_fingerprint": old_fp, "new_fingerprint": new_fp,
            "fingerprint_changed": old_fp != new_fp,
            "skipped_detail": skipped_detail[:10], "missing_detail": missing_detail[:10],
            "written": str(written) if written else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="迁移 file_manifest 绝对路径→相对(可移植);默认 dry-run,不就地改")
    ap.add_argument("manifests", nargs="*", help="manifest JSONL(默认 fixtures/media/*.jsonl,相对数据根)")
    ap.add_argument("--field", default="file_path")
    ap.add_argument("--out-dir", default=None, help="产出 portable 新文件到此目录(不给=纯 dry-run,不写)")
    ap.add_argument("--glob", default="fixtures/media/*.jsonl", help="未显式给 manifests 时的默认 glob(相对数据根)")
    args = ap.parse_args()

    targets: list[Path] = []
    if args.manifests:
        for m in args.manifests:
            p = Path(m)
            targets.append(p if p.is_absolute() else Path(resolve_data_path(m)))
    else:
        base = resolve_data_path(args.glob.split("*")[0]) if "*" in args.glob else resolve_data_path(args.glob)
        for m in _glob.glob(str(resolve_data_path(args.glob))):
            targets.append(Path(m))
    targets = [t for t in targets if t.is_file()]
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is None:
        print("[migrate] DRY-RUN(不写任何文件);给 --out-dir 才产出 portable 新文件。")

    any_changed = False
    any_missing = False
    for t in sorted(set(targets)):
        res = migrate_one(t, args.field, out_dir)
        if not res.get("is_file_manifest"):
            print(f"[migrate] 跳过(非 file_manifest / 无字段 {args.field}): {t}")
            continue
        c = res["counts"]
        print(f"\n[migrate] {t}")
        print(f"  rows={res['rows']}  converted={c['converted']} unchanged={c['unchanged']} "
              f"skipped={c['skipped']} missing={c['missing']}")
        if res["skipped_detail"]:
            print(f"  skipped 示例: {res['skipped_detail']}")
        if res["missing_detail"]:
            any_missing = True
            print(f"  ⚠️ missing(转换/保留后本机找不到文件): {res['missing_detail']}")
        if res["fingerprint_changed"]:
            any_changed = True
            print(f"  🔑 内容指纹变化: old={res['old_fingerprint'][:16]} → new={res['new_fingerprint'][:16]}")
        if res["written"]:
            print(f"  → 写出 portable: {res['written']}")

    if any_changed:
        print("\n[migrate] ⚠️ 指纹已变化 —— **必须重建**对应 freeze sidecar 与 DJ mirror,"
              "不要静默沿用旧指纹(freeze_scale_input.py / 相应 mirror 重生成)。")
    if any_missing:
        print("[migrate] ⚠️ 存在 missing:请在**拥有这些文件的机器**上迁移,或先补齐数据;missing 行不代表转换错误,"
              "而是本机缺该文件。")
    if out_dir is None:
        print("\n[migrate] dry-run 结束。确认无误后:重跑加 --out-dir 产出新文件 → 人工核对 → 再替换原 manifest。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
