#!/usr/bin/env python3
"""把 nuScenes 原生 metadata（JSON 数组）**原样**转成每表一份 Lance（AD hardcase pipeline 的冻结输入）。

只做格式转换，不做任何业务逻辑（展平/关联/过滤全在 runner/ad_hardcase.py 的 Daft 计划里计时执行）。
列按 nuScenes 官方 schema 显式声明（list<float64> 的 translation/rotation/size 等），多余键丢弃。

产物：<out>/<version>/<table>.lance + <out>/<version>/_manifest.json
     （version 取 metadata 目录名，如 v1.0-trainval；manifest 记每表行数 + 源 JSON sha256 = 输入指纹）

另两份官方扩展（都是 nuScenes 官方发布包，按官方方式解压到数据根）：
  - nuScenes-lidarseg（<root>/<version>/lidarseg.json + lidarseg/<version>/*.bin）→ lidarseg.lance（可选：
    有则建，pipeline E 阶段用它给框内点做逐点语义对照；category.json 随之带 index 列）
  - nuScenes-map-expansion v1.3（<root>/maps/expansion/<location>.json）→ map_intersection.lance：
    is_intersection=True 的 road_segment 多边形（外环/内洞顶点 + 包围盒），F 阶段"路口区域"规则用。必需。

用法：
  python scripts/data/build_nusc_tables_lance.py [--nusc-root <dir>] [--out fixtures/nusc_tables]
  缺 --nusc-root 时按 VOLC_NUSC_ROOT → $VOLC_DE_BENCH_ROOT/raw/extracted/nuscenes 解析。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _schemas():
    import pyarrow as pa
    s, i64, f64 = pa.string(), pa.int64(), pa.float64()
    vec = pa.list_(f64)
    return {
        "scene": pa.schema([("token", s), ("log_token", s), ("nbr_samples", i64),
                            ("first_sample_token", s), ("last_sample_token", s),
                            ("name", s), ("description", s)]),
        "log": pa.schema([("token", s), ("logfile", s), ("vehicle", s),
                          ("date_captured", s), ("location", s)]),
        "sample": pa.schema([("token", s), ("timestamp", i64), ("prev", s), ("next", s),
                             ("scene_token", s)]),
        "sample_data": pa.schema([("token", s), ("sample_token", s), ("ego_pose_token", s),
                                  ("calibrated_sensor_token", s), ("timestamp", i64),
                                  ("fileformat", s), ("is_key_frame", pa.bool_()),
                                  ("height", i64), ("width", i64), ("filename", s),
                                  ("prev", s), ("next", s), ("json_row", i64)]),
        "ego_pose": pa.schema([("token", s), ("timestamp", i64), ("rotation", vec),
                               ("translation", vec)]),
        "calibrated_sensor": pa.schema([("token", s), ("sensor_token", s), ("translation", vec),
                                        ("rotation", vec), ("camera_intrinsic", pa.list_(vec))]),
        "sensor": pa.schema([("token", s), ("channel", s), ("modality", s)]),
        "sample_annotation": pa.schema([("token", s), ("sample_token", s), ("instance_token", s),
                                        ("visibility_token", s), ("attribute_tokens", pa.list_(s)),
                                        ("translation", vec), ("size", vec), ("rotation", vec),
                                        ("prev", s), ("next", s),
                                        ("num_lidar_pts", i64), ("num_radar_pts", i64)]),
        "instance": pa.schema([("token", s), ("category_token", s), ("nbr_annotations", i64),
                               ("first_annotation_token", s), ("last_annotation_token", s)]),
        "category": pa.schema([("token", s), ("name", s), ("description", s), ("index", i64)]),
        "attribute": pa.schema([("token", s), ("name", s), ("description", s)]),
        "visibility": pa.schema([("token", s), ("level", s), ("description", s)]),
        "lidarseg": pa.schema([("token", s), ("sample_data_token", s), ("filename", s)]),
        "map_intersection": pa.schema([
            ("location", s), ("segment_token", s), ("polygon_token", s),
            ("xs", vec), ("ys", vec), ("hole_xs", pa.list_(vec)), ("hole_ys", pa.list_(vec)),
            ("min_x", f64), ("max_x", f64), ("min_y", f64), ("max_y", f64)]),
    }


TABLES = (
    "scene", "log", "sample", "sample_data", "ego_pose", "calibrated_sensor", "sensor",
    "sample_annotation", "instance", "category", "attribute", "visibility")
OPTIONAL_TABLES = ("lidarseg",)          # metadata 目录里有则建（nuScenes-lidarseg 扩展）
MAP_TABLE = "map_intersection"


def find_meta_dir(nusc_root: str) -> Path:
    """nuScenes 根下含 sample_annotation.json 的 metadata 目录（v1.0-trainval / v1.0-mini ...）。"""
    root = Path(nusc_root) if nusc_root else None
    if not root or not root.is_dir():
        raise FileNotFoundError(f"nuScenes 根不存在: {nusc_root!r}（设 --nusc-root / VOLC_NUSC_ROOT）")
    hits = sorted(root.glob("v1.0-*/sample_annotation.json")) or sorted(root.rglob("sample_annotation.json"))
    if not hits:
        raise FileNotFoundError(f"{root} 下找不到 sample_annotation.json；hardcase 需带标注的 nuScenes metadata")
    if len(hits) > 1:
        raise RuntimeError(f"{root} 下有多份 metadata，需显式 --nusc-root 指到唯一版本: {[str(h.parent) for h in hits]}")
    return hits[0].parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def map_intersection_rows(map_dir: Path) -> tuple[list[dict], dict[str, str]]:
    """map-expansion 各 location JSON → 路口 road_segment 多边形行（外环 + 内洞顶点，坐标同 ego_pose global 系）。"""
    rows: list[dict] = []
    shas: dict[str, str] = {}
    files = sorted(map_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"{map_dir} 下没有 map-expansion JSON；F 阶段路口规则需要 nuScenes-map-expansion v1.3")
    for f in files:
        with open(f, encoding="utf-8") as fh:
            m = json.load(fh)
        nodes = {n["token"]: (float(n["x"]), float(n["y"])) for n in m["node"]}
        polys = {p["token"]: p for p in m["polygon"]}
        for seg in m["road_segment"]:
            if not seg.get("is_intersection"):
                continue
            poly = polys[seg["polygon_token"]]
            ext = [nodes[t] for t in poly["exterior_node_tokens"]]
            holes = [[nodes[t] for t in h["node_tokens"]] for h in poly.get("holes") or []]
            xs, ys = [p[0] for p in ext], [p[1] for p in ext]
            rows.append({"location": f.stem, "segment_token": seg["token"], "polygon_token": poly["token"],
                         "xs": xs, "ys": ys,
                         "hole_xs": [[p[0] for p in h] for h in holes], "hole_ys": [[p[1] for p in h] for h in holes],
                         "min_x": min(xs), "max_x": max(xs), "min_y": min(ys), "max_y": max(ys)})
        shas[f.name] = _sha256(f)
        print(f"[build_nusc_tables] map {f.stem}: version={m.get('version')} "
              f"intersections={sum(1 for r in rows if r['location'] == f.stem)}")
    return rows, shas


def build_tables(meta_dir: Path, out_dir: Path, map_dir: Path | None = None) -> dict:
    import lance
    import pyarrow as pa

    schemas = _schemas()
    missing = [t for t in TABLES if not (meta_dir / f"{t}.json").is_file()]
    if missing:
        raise FileNotFoundError(f"{meta_dir} 缺 metadata 表: {missing}（不建残缺表集）")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    manifest = {"version": meta_dir.name, "meta_dir": str(meta_dir), "tables": {}}
    for t in (*TABLES, *[o for o in OPTIONAL_TABLES if (meta_dir / f"{o}.json").is_file()]):
        src = meta_dir / f"{t}.json"
        t0 = time.perf_counter()
        with open(src, encoding="utf-8") as f:
            rows = json.load(f)
        if t == "sample_data":
            # 源 JSON 行号：官方 sample_data 有少量同一文件被两条记录引用（同 log 相邻 scene 交界处），
            # 去重"保留首次出现"须按 JSON 原始顺序才能与参照脚本 build_nusc_index_lance 同口径
            for i, r in enumerate(rows):
                r["json_row"] = i
        tbl = pa.Table.from_pylist(rows, schema=schemas[t])
        del rows
        lance.write_dataset(tbl, str(out_dir / f"{t}.lance"), mode="create")
        manifest["tables"][t] = {"rows": tbl.num_rows, "json_sha256": _sha256(src)}
        print(f"[build_nusc_tables] {t}: rows={tbl.num_rows} ({time.perf_counter() - t0:.1f}s)")
        del tbl
    fp_parts = {t: v["json_sha256"] for t, v in manifest["tables"].items()}
    if map_dir is not None:
        rows, shas = map_intersection_rows(map_dir)
        lance.write_dataset(pa.Table.from_pylist(rows, schema=schemas[MAP_TABLE]),
                            str(out_dir / f"{MAP_TABLE}.lance"), mode="create")
        manifest["tables"][MAP_TABLE] = {"rows": len(rows), "map_json_sha256": shas}
        fp_parts[MAP_TABLE] = shas
    manifest["fingerprint"] = hashlib.sha256(json.dumps(fp_parts, sort_keys=True).encode()).hexdigest()
    (out_dir / "_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="nuScenes metadata JSON -> per-table Lance (AD hardcase input)")
    ap.add_argument("--nusc-root", default=None)
    ap.add_argument("--out", default="fixtures/nusc_tables", help="相对路径按 $VOLC_DE_BENCH_ROOT 解析")
    ap.add_argument("--map-dir", default=None, help="map-expansion JSON 目录（默认 <nusc-root>/maps/expansion）")
    args = ap.parse_args()

    from ops.ad_ops import _resolve_nusc_root
    from paths import resolve_data_path

    root = _resolve_nusc_root(args.nusc_root)
    meta_dir = find_meta_dir(root)
    out_dir = Path(resolve_data_path(args.out)) / meta_dir.name
    map_dir = Path(args.map_dir) if args.map_dir else Path(root) / "maps" / "expansion"
    t0 = time.perf_counter()
    m = build_tables(meta_dir, out_dir, map_dir)
    print(f"[build_nusc_tables] {m['version']} -> {out_dir} fingerprint={m['fingerprint'][:16]} "
          f"({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
