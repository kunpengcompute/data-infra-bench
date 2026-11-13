#!/usr/bin/env python3
"""冻结 AD hardcase 某一档范围内的传感器文件 → 两份 manifest。

sensor manifest = 12 路关键帧（6 CAM + LIDAR_TOP + 5 RADAR），同时就是 pipeline A 阶段的输入 manifest（Daft 直接读它）；
camera_sweeps manifest = 6 路相机非关键帧，J 阶段全帧（默认）在关键帧之外读的文件。

产物（数据侧，跟 nuScenes 表放一起）：
    <tables_dir>/sensor_manifests/<tier>.jsonl   每文件 {path(相对 nuScenes 根), channel, bytes, sha256}
    <tables_dir>/sensor_manifests/<tier>.json    摘要 {n_files, total_bytes, n_missing, rollup_sha256, ...}
    <tables_dir>/sensor_manifests/<tier>.camera_sweeps.{jsonl,json}   相机 sweeps，格式相同

两个 rollup_sha256 都要回填进 configs/ad_hardcase_scene_tiers.json 对应档（sensor_rollup_sha256 /
camera_sweeps_rollup_sha256，提交后每次运行强制一致，跨机同口径）。
缺文件默认直接失败（数据没解压全就先补数据，不许删 scene 求过）；--allow-missing 冻结出的 manifest 只能跑
机制/诊断（运行结果 sensor_manifest.formal=false，正式 golden 拒收）。任一 sample 缺某路关键帧记录同样直接失败。

    python scripts/data/freeze_ad_hardcase_sensors.py --tier s10 --workers 32
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def main() -> int:
    ap = argparse.ArgumentParser(description="freeze AD hardcase sensor manifest")
    ap.add_argument("--tier", required=True, help="configs/ad_hardcase_scene_tiers.json 里的分档：s10 / s100 / all")
    ap.add_argument("--tables-dir", default=None, help="build_nusc_tables_lance 产物目录（默认唯一的 fixtures/nusc_tables/*）")
    ap.add_argument("--nusc-root", default=None)
    ap.add_argument("--scope-config", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--allow-missing", action="store_true", help="把缺失文件也冻结进口径（默认缺即失败）")
    ap.add_argument("--image-scope", choices=("all", "keyframes"), default="all",
                    help="all（默认）同时冻结相机 sweeps；keyframes 只冻结 12 路关键帧（J 关闭或诊断时用）")
    args = ap.parse_args()

    from ops.ad_ops import _resolve_nusc_root
    from runner.ad_hardcase import (
        DEFAULT_SCOPE_CONFIG, HardcaseParams, camera_sweep_manifest_paths, load_tier, resolve_scene_tokens,
        scope_camera_sweep_files, scope_sensor_files, sensor_manifest_paths,
    )
    from scripts.pipelines.run_ad_hardcase import _resolve_tables_dir

    tdir = _resolve_tables_dir(args.tables_dir)
    manifest = json.loads((tdir / "_manifest.json").read_text(encoding="utf-8"))
    tier = load_tier(args.scope_config or DEFAULT_SCOPE_CONFIG, manifest["version"], args.tier)
    root = _resolve_nusc_root(args.nusc_root)
    tokens = resolve_scene_tokens(tdir, tier["names"])
    parts = [("传感器关键帧", "sensor_rollup_sha256", sensor_manifest_paths(tdir, args.tier),
              lambda: scope_sensor_files(tdir, tokens, HardcaseParams()))]
    if args.image_scope == "all":
        parts.append(("相机 sweeps", "camera_sweeps_rollup_sha256", camera_sweep_manifest_paths(tdir, args.tier),
                      lambda: scope_camera_sweep_files(tdir, tokens)))
    rc = 0
    for label, rollup_key, paths, files in parts:
        rc = _freeze_part(args, manifest, tier, root, tokens, label, rollup_key, paths, files()) or rc
    return rc


def _freeze_part(args, manifest, tier, root, tokens, label, rollup_key, paths, files) -> int:
    from runner.ad_hardcase import build_sensor_manifest, sensor_rollup

    t0 = time.perf_counter()
    rows = build_sensor_manifest(root, files, args.workers)
    missing = [r["path"] for r in rows if r["bytes"] is None]
    if missing and not args.allow_missing:
        print(f"[freeze] {label}：{len(missing)}/{len(rows)} 个文件缺失（如 {missing[:5]}）；"
              f"先补齐 nuScenes 数据，或显式 --allow-missing 把缺失冻结进口径", file=sys.stderr)
        return 1
    by_ch: dict[str, int] = {}
    for r in rows:
        by_ch[r["channel"]] = by_ch.get(r["channel"], 0) + 1
    summ = {"dataset_version": manifest["version"], "tier": args.tier, "n_scenes": len(tokens),
            "names_sha256": tier["names_sha256"], "metadata_fingerprint": manifest.get("fingerprint"),
            "n_files": len(rows), "files_by_channel": by_ch,
            "total_bytes": int(sum(r["bytes"] or 0 for r in rows)), "n_missing": len(missing),
            "allow_missing": bool(args.allow_missing),
            "rollup_sha256": sensor_rollup(rows), "hash_s": round(time.perf_counter() - t0, 3)}
    jpath, spath = paths
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    spath.write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=2))
    committed = tier.get(rollup_key)
    if committed and committed != summ["rollup_sha256"]:
        print(f"[freeze] ⚠ {label}与已提交 rollup {committed} 不一致：本机文件和冻结口径不同", file=sys.stderr)
        return 1
    if not committed:
        print(f"[freeze] 回填 configs/ad_hardcase_scene_tiers.json → datasets.{manifest['version']}.tiers."
              f"{args.tier}.{rollup_key} = {summ['rollup_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
