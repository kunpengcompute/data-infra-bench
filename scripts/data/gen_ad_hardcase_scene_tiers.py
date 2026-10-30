#!/usr/bin/env python3
"""生成 AD hardcase 的已提交 scene 分档清单 configs/ad_hardcase_scene_tiers.json（按 scene.name，跨机稳定）。

来源 = nuScenes devkit 官方 split（nuscenes.utils.splits），不依赖本机有没有 trainval 元数据：
  v1.0-trainval  all  = train + val 共 850 个（官方 trainval 全集）
                 s10  = 官方 v1.0-mini 的 10 个 scene（mini ⊂ trainval；官方为覆盖 Boston/Singapore、
                        夜间、雨天挑的，同时让 v1.0-mini 元数据也能走同一清单）
                 s100 = s10 + 其余 840 个按名字排序后等距取 90 个（覆盖整个采集时间段）
  v1.0-mini      s10  = 同上 10 个
三档嵌套（s10 ⊂ s100 ⊂ all），可比规模曲线。

sensor_rollup_sha256 由 freeze_ad_hardcase_sensors.py 冻结后回填；已有值本脚本原样保留。
在 devkit 环境跑（scripts/env/setup_nusc_oracle_venv.sh）：
    .venv_nusc_oracle/bin/python scripts/data/gen_ad_hardcase_scene_tiers.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
OUT = _REPO / "configs" / "ad_hardcase_scene_tiers.json"


def _names_sha256(names: list[str]) -> str:   # 与 runner.ad_hardcase._names_sha256 同式
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def build(train: list[str], val: list[str], mini: list[str]) -> dict[str, list[str]]:
    trainval = sorted(set(train) | set(val))
    if len(trainval) != 850 or not set(mini) <= set(trainval):
        raise SystemExit(f"devkit split 异常：trainval={len(trainval)}，mini⊄trainval={sorted(set(mini) - set(trainval))}")
    s10 = sorted(mini)
    rest = [n for n in trainval if n not in set(s10)]
    s100 = sorted(s10 + [rest[(i * len(rest)) // 90] for i in range(90)])
    if len(set(s100)) != 100:
        raise SystemExit("s100 取样出现重复")
    return {"s10": s10, "s100": s100, "all": trainval}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from importlib.metadata import version

    from nuscenes.utils import splits

    tiers = build(splits.train, splits.val, splits.mini_train + splits.mini_val)
    devkit_version = version("nuscenes-devkit")
    out = Path(args.out)
    old = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}

    def tier_obj(ver: str, name: str, names: list[str]) -> dict:
        prev = ((old.get("datasets", {}).get(ver) or {}).get("tiers") or {}).get(name) or {}
        sha = _names_sha256(names)
        keep = prev.get("sensor_rollup_sha256") if prev.get("names_sha256") == sha else None
        return {"n_scenes": len(names), "names_sha256": sha, "sensor_rollup_sha256": keep, "scene_names": names}

    cfg = {
        "_note": ("AD hardcase 正式范围（runner/ad_hardcase.load_tier 只认这里）。由 "
                  "scripts/data/gen_ad_hardcase_scene_tiers.py 从 devkit 官方 split 生成，勿手改 scene_names；"
                  "sensor_rollup_sha256 = freeze_ad_hardcase_sensors.py 冻结的传感器文件 rollup，"
                  "非空时每次运行强制一致。"),
        "source": f"nuscenes-devkit=={devkit_version} nuscenes.utils.splits",
        "selection": {"all": "train+val (850)", "s10": "mini_train+mini_val (10, ⊂ trainval)",
                      "s100": "s10 + 其余按 name 排序等距取 90"},
        "datasets": {
            "v1.0-trainval": {"tiers": {k: tier_obj("v1.0-trainval", k, v) for k, v in tiers.items()}},
            "v1.0-mini": {"tiers": {"s10": tier_obj("v1.0-mini", "s10", tiers["s10"])}},
        },
    }
    out.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({v: {k: t["n_scenes"] for k, t in d["tiers"].items()} for v, d in cfg["datasets"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
