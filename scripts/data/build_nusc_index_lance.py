#!/usr/bin/env python3
"""把 nuScenes metadata 预构建成**紧凑列式 Lance 索引表**（AD 对齐的数据侧）。

背景：ad_sensor_align_mapper 每分区在内存重建 263 万条 Python dict(~7GB)，
lru_cache 跨 Daft 分区任务失效 → 加载次数随 into_partitions 增长 → 20-24× 超线性反扩展。

修法：一次性把 sample_data/calibrated_sensor/sensor/ego_pose 解析成一张 Lance 表
（列：basename 为 join 键 + sample_token/channel/modality/timestamp/ego_translation_json/fileformat），
AD pipeline 改用 Daft join 对齐——列存 mmap 只加载一次、只物化命中行。

用法：
  python scripts/data/build_nusc_index_lance.py \
      [--nusc-root <dir>] [--out fixtures/nusc_index.lance] [--mode overwrite]
  缺 --nusc-root 时按 VOLC_NUSC_ROOT → $VOLC_DE_BENCH_ROOT/raw/extracted/nuscenes 解析。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ops.ad_ops import _resolve_nusc_root, iter_nusc_index_records  # noqa: E402

_COLUMNS = ["filename", "basename", "sample_token", "channel", "modality",
            "timestamp", "ego_translation_json", "fileformat", "sample_data_token", "is_key_frame"]
_JOIN_KEY = "filename"  # 相对路径为 join 键(basename 在全量 nuScenes 会撞:samples/sweeps 同名)


def build_table(nusc_root: str):
    """流式读记录 → 列式 pyarrow 表（不堆 dict-of-dict）。"""
    import pyarrow as pa

    cols: dict[str, list] = {c: [] for c in _COLUMNS}
    n = 0
    for rec in iter_nusc_index_records(nusc_root):
        for c in _COLUMNS:
            cols[c].append(rec.get(c))
        n += 1
    if n == 0:
        raise RuntimeError(
            f"nuScenes metadata 空/未找到（root={nusc_root!r}）；无法建索引表。"
            "设 VOLC_NUSC_ROOT 或放 raw/extracted/nuscenes 下的 *.json。")
    # join 键(相对路径 filename)必须唯一——否则 left-join 会**放大行数**（1:N），破坏
    # "输入行数==输出行数"验收（设计裁定 2026-07-22 调整③）。实测全量 nuScenes 的 sample_data
    # 有极少数(10/2.6M,RADAR)重复 filename 记录 → **建表时按 filename 去重(keep-first)**：
    # 同一文件保留首条(对齐信息一致)，透明打印丢弃数，不静默。去重后 join 键保证唯一。
    seen: set = set()
    keep = [i for i, k in enumerate(cols[_JOIN_KEY]) if not (k in seen or seen.add(k))]
    dropped = n - len(keep)
    if dropped:
        print(f"[build_nusc_index] 去重：丢弃 {dropped} 条重复 filename(keep-first, {dropped}/{n})")
        cols = {c: [cols[c][i] for i in keep] for c in _COLUMNS}
        n = len(keep)
    assert len(set(cols[_JOIN_KEY])) == n, "去重后 join 键仍非唯一（不应发生）"
    schema = pa.schema([
        ("filename", pa.string()), ("basename", pa.string()),
        ("sample_token", pa.string()), ("channel", pa.string()),
        ("modality", pa.string()), ("timestamp", pa.int64()),
        ("ego_translation_json", pa.string()), ("fileformat", pa.string()),
        ("sample_data_token", pa.string()), ("is_key_frame", pa.bool_()),
    ])
    return pa.table({c: cols[c] for c in _COLUMNS}, schema=schema), n


def main() -> int:
    ap = argparse.ArgumentParser(description="build compact nuScenes align index as Lance")
    ap.add_argument("--nusc-root", default=None)
    ap.add_argument("--out", default="fixtures/nusc_index.lance",
                    help="相对路径按 $VOLC_DE_BENCH_ROOT 解析")
    ap.add_argument("--mode", default="overwrite", choices=["overwrite", "append"])
    args = ap.parse_args()

    import lance

    from paths import resolve_data_path

    nusc_root = _resolve_nusc_root(args.nusc_root)
    out_uri = str(resolve_data_path(args.out))
    t0 = time.perf_counter()
    table, n = build_table(nusc_root)
    build_s = time.perf_counter() - t0
    lance.write_dataset(table, out_uri, mode=args.mode)
    total_s = time.perf_counter() - t0
    print(f"[build_nusc_index] rows={n} -> {out_uri} "
          f"(parse {build_s:.1f}s, +write {total_s - build_s:.1f}s)")
    # 回读校验
    ds = lance.dataset(out_uri)
    print(f"[build_nusc_index] 回读 rows={ds.count_rows()} cols={[f.name for f in ds.schema]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
