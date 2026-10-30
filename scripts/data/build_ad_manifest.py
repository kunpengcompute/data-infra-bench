#!/usr/bin/env python3
"""从真实 nuScenes 生成 AD pipeline 的**真实输入 manifest**（取代默认 2 行假 smoke）。

问题：tasks/pipeline_ad_nuscenes_min.json 默认 manifest 是伪造的 2 行（"not real nuScenes"），
跑出来的 ad_index_json 全是 unmatched/missing_file —— 看着 status=ok，其实没对齐任何真实
sensor 文件。这脚本从 nuScenes 真实文件清单生成 manifest，使对齐真命中 → index_status=indexed。

来源：优先读预建的 `fixtures/nusc_index.lance`（build_nusc_index_lance.py 产出，含真实相对路径
filename 列）；也可直接给 --nusc-root 扫盘。file_path 取绝对路径（对齐按 basename + 文件须真存在
→ indexed）。samples/ 为关键帧、sweeps/ 为中间帧，默认只取 samples/（更干净）。

用法::

    python scripts/data/build_ad_manifest.py --n 500 \\
        --index-lance fixtures/nusc_index.lance \\
        --out fixtures/media/ad_manifest.jsonl        # 覆盖默认 manifest
    # 然后照常跑：python -m runner.run_perf_suite --task tasks/pipeline_ad_nuscenes_min.json ...

生成后会自检：随机抽验若干条文件是否真存在（不存在会 → missing_file，不是真对齐）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def main() -> int:
    ap = argparse.ArgumentParser(description="build real nuScenes AD input manifest")
    ap.add_argument("--index-lance", default="fixtures/nusc_index.lance",
                    help="预建 nuScenes 索引 Lance（含 filename 列）；不存在则退回 --nusc-root 扫盘")
    ap.add_argument("--nusc-root", default=None, help="nuScenes 根（默认 VOLC_NUSC_ROOT / $DE/raw/extracted/nuscenes）")
    ap.add_argument("--out", default="fixtures/media/ad_manifest.jsonl", help="输出 manifest（相对按数据根）")
    ap.add_argument("--n", type=int, default=500, help="取多少条 sensor 文件")
    ap.add_argument("--channels", default=None, help="逗号分隔仅取这些 channel（如 CAM_FRONT,LIDAR_TOP）")
    ap.add_argument("--include-sweeps", action="store_true", help="也取 sweeps/（默认只取 samples/ 关键帧）")
    args = ap.parse_args()

    from ops.ad_ops import _resolve_nusc_root
    from paths import resolve_data_path

    nusc_root = _resolve_nusc_root(args.nusc_root)
    chan_filter = set(c.strip() for c in args.channels.split(",")) if args.channels else None

    # 1) 取真实相对路径 filename（+ channel）
    records: list[tuple[str, str]] = []  # (filename, channel)
    idx_path = Path(args.index_lance)
    if not idx_path.is_absolute():
        try:
            idx_path = Path(resolve_data_path(args.index_lance))
        except Exception:
            idx_path = _REPO / args.index_lance
    if idx_path.exists():
        import lance
        cols = lance.dataset(str(idx_path)).to_table(columns=["filename", "channel"]).to_pydict()
        for fn, ch in zip(cols["filename"], cols["channel"]):
            records.append((str(fn), str(ch or "")))
        print(f"[ad-manifest] 从索引 Lance 读 {len(records)} 条: {idx_path}")
    else:
        # 退回扫盘（无预建索引时）
        from ops.ad_ops import iter_nusc_index_records
        for rec in iter_nusc_index_records(nusc_root):
            records.append((str(rec.get("filename") or ""), str(rec.get("channel") or "")))
        print(f"[ad-manifest] 索引 Lance 不存在，扫盘 {len(records)} 条: {nusc_root}")

    # 2) 过滤 samples/（默认）+ channel
    picked: list[str] = []
    for fn, ch in records:
        if not fn:
            continue
        if not args.include_sweeps and not fn.startswith("samples/"):
            continue
        if chan_filter and ch not in chan_filter:
            continue
        picked.append(fn)
        if len(picked) >= int(args.n):
            break
    if not picked:
        print(f"[ad-manifest] ❌ 无符合条件的文件（samples/ + channels={args.channels}）")
        return 3

    # 3) 绝对路径 + 存在性自检（对齐要 file_exists=True 才 indexed）
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(resolve_data_path(args.out))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_exist = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for fn in picked:
            abs_fp = os.path.join(nusc_root, fn)
            if os.path.exists(abs_fp):
                n_exist += 1
            f.write(json.dumps({"file_path": abs_fp}, ensure_ascii=False) + "\n")

    print(f"[ad-manifest] 写 {len(picked)} 条 → {out_path}")
    print(f"[ad-manifest] 存在性自检: {n_exist}/{len(picked)} 文件真存在"
          f"（存在→indexed；不存在→missing_file）")
    if n_exist == 0:
        print(f"[ad-manifest] ⚠️ 全部文件不存在！nusc_root={nusc_root} 可能只有 metadata、无 sensor 实体文件。"
              f"那样对齐命中但 index_status=missing_file（sample_token 有、文件无）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
