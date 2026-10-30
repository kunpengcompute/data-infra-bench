#!/usr/bin/env python3
"""跑 AD 深度扩展链 → 七表 + ad_index Lance（深度 Golden 合同 C3）。

合同：configs/golden_acceptance.json。产 media_objects/ad_samples/ad_sensor_frames/
ad_sensors/ad_calibrations/ad_ego_poses/ad_failures 七表 + 并列 ad_index（八键三态兼容锚），
写 golden run_result（供 check_golden_acceptance --core-set deep_extension --pipeline-id
pipeline_ad_nuscenes_deep --result-json）。需真实 nuScenes metadata + sensor 实体文件。

用法::

    export VOLC_NUSC_ROOT=<nuScenes 根>   # 或放 $DE/raw/extracted/nuscenes
    # 真实输入 manifest（用 build_ad_manifest.py 从 nuScenes 生成，含命中/未命中/缺文件混合更好）
    python scripts/pipelines/run_two_layer_ad.py \\
        --manifest fixtures/media/ad_manifest.jsonl \\
        --out-dir  $OUT/two_layer/ad \\
        --result-json $OUT/ad_deep_result.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _read_manifest(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(json.loads(line))
    return rows


def _resolve_manifest(arg: str) -> Path:
    from paths import resolve_data_path
    p = Path(arg)
    if p.is_absolute():
        return p
    cands = [Path.cwd() / p, _REPO_ROOT / p]
    try:
        cands.append(Path(resolve_data_path(arg)))
    except Exception:
        pass
    for c in cands:
        if c.exists():
            return c
    return _REPO_ROOT / p


def main() -> int:
    ap = argparse.ArgumentParser(description="run AD deep pipeline -> 7 Lance tables + ad_index (deep golden)")
    ap.add_argument("--manifest", required=True, help="nuScenes sensor 文件 manifest（jsonl，file_path）")
    ap.add_argument("--out-dir", required=True, help="七表 + ad_index Lance 输出目录")
    ap.add_argument("--nusc-root", default=None, help="nuScenes 根（默认 VOLC_NUSC_ROOT / $DE/raw/extracted/nuscenes）")
    ap.add_argument("--dataset-version", default=None, help="dataset_version（默认 VOLC_NUSC_VERSION / 路径推断）")
    ap.add_argument("--result-json", default=None, help="写 golden run_result（供 check_golden_acceptance）")
    ap.add_argument("--metrics-json", default=None, help="写 metrics JSON")
    args = ap.parse_args()

    from paths import resolve_data_path
    from runner.two_layer_ad import run_two_layer_ad

    rows = _read_manifest(_resolve_manifest(args.manifest))
    for r in rows:  # 条目内相对 file_path 按数据根解析（样本在数据根）
        fp = str(r.get("file_path") or "")
        if fp and not Path(fp).is_absolute():
            r["file_path"] = str(resolve_data_path(fp))

    metrics = run_two_layer_ad(rows, args.out_dir, nusc_root=args.nusc_root,
                               dataset_version=args.dataset_version)

    if args.result_json:
        Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.result_json).write_text(
            json.dumps({"pipeline_ad_nuscenes_deep": metrics["run_result"]}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    if args.metrics_json:
        Path(args.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_json).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[two-layer-ad] metrics:")
    print(json.dumps({k: v for k, v in metrics.items() if k != "run_result"}, ensure_ascii=False, indent=2))
    print(f"[two-layer-ad] {metrics['n_inputs']} inputs → {metrics['n_frames']} frames / "
          f"{metrics['n_samples']} samples / {metrics['n_sensors']} sensors / "
          f"{metrics['n_failures']} failures {metrics['failure_breakdown']}")
    for t, uri in metrics["lance_outputs"].items():
        print(f"[two-layer-ad]   {t} -> {uri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
