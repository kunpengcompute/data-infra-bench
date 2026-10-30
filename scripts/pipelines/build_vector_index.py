#!/usr/bin/env python3
"""离线向量索引扩展链 CLI(B5,设计裁定 2026-07-29):build / search / verify。

**离线扩展链,不进 14 Core Golden,不接在线服务,不改 PDF Core 主链。**
- build  :在向量列(fixed_size_list[384],如 PDF MiniLM embedding)建索引并持久化(auto 选型);
- verify :reopen 索引 + Top-K + readback 验收(索引可重开 / Top-K 数量==k / 结果可回读含 _distance);
- search :对给定 query 做 Top-K,打印 id + _distance。

metric 默认 **cosine**(PDF MiniLM 向量已归一化);可显式 --metric l2。查询向量用 --query-row N
(取 dataset 第 N 行的向量,便于回读验收)或 --query-json <含向量的 json 文件>。

用法::
    # build（auto:PDF fixture 1 行 → IVF_FLAT;大表 → IVF_PQ）
    python scripts/pipelines/build_vector_index.py build --lance $L --column embedding
    # verify（reopen + Top-K + readback）
    python scripts/pipelines/build_vector_index.py verify --lance $L --column embedding --query-row 0 --k 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_query(args) -> list[float]:
    """取查询向量:--query-json 文件优先,否则 --query-row 从 dataset 取该行向量。"""
    if args.query_json:
        v = json.loads(Path(args.query_json).read_text())
        return list(v["query"] if isinstance(v, dict) else v)
    import lance
    ds = lance.dataset(args.lance)
    row = ds.scanner(columns=[args.column], limit=1, offset=int(args.query_row)).to_table().to_pylist()
    if not row:
        raise SystemExit(f"[vec-index] query-row {args.query_row} 越界")
    return list(row[0][args.column])


def main() -> int:
    ap = argparse.ArgumentParser(description="离线向量索引 build/search/verify（B5）")
    sub = ap.add_subparsers(dest="mode", required=True)

    b = sub.add_parser("build", help="建索引并持久化")
    b.add_argument("--lance", required=True)
    b.add_argument("--column", default="embedding")
    b.add_argument("--index-type", default="auto", help="auto/IVF_FLAT/IVF_PQ（auto:小表 FLAT/大表 PQ）")
    b.add_argument("--metric", default="cosine", help="cosine（默认,MiniLM 已归一化）/l2")
    b.add_argument("--num-partitions", type=int, default=None)
    b.add_argument("--num-sub-vectors", type=int, default=None, help="仅 IVF_PQ")
    b.add_argument("--json-out", default=None)

    for name in ("search", "verify"):
        s = sub.add_parser(name, help="Top-K 检索" if name == "search" else "reopen+TopK+readback 验收")
        s.add_argument("--lance", required=True)
        s.add_argument("--column", default="embedding")
        s.add_argument("--k", type=int, default=5)
        s.add_argument("--nprobes", type=int, default=None)
        s.add_argument("--expected-dim", type=int, default=384, help="向量列期望维度（PDF=384）")
        s.add_argument("--query-row", type=int, default=0, help="用 dataset 第 N 行向量作 query")
        s.add_argument("--query-json", default=None, help="含查询向量的 json 文件（{query:[...]} 或 [...]）")
        s.add_argument("--json-out", default=None)

    args = ap.parse_args()
    from runner.vector_index import (build_vector_index, topk_search,
                                     validate_search, verify_index_and_search)

    if args.mode == "build":
        info = build_vector_index(args.lance, args.column, index_type=args.index_type,
                                  metric=args.metric, num_partitions=args.num_partitions,
                                  num_sub_vectors=args.num_sub_vectors)
        print("[vec-index][build]", json.dumps(info, ensure_ascii=False))
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    query = _load_query(args)
    validate_search(args.lance, args.column, query, args.k, nprobes=args.nprobes,
                    expected_dim=args.expected_dim)   # 设计 点4 校验,越界 loud-fail
    if args.mode == "verify":
        obs = verify_index_and_search(args.lance, args.column, query, args.k, nprobes=args.nprobes)
        ok = bool(obs.get("index_reopenable") and obs.get("topk_count_ok") and obs.get("readback_ok"))
        obs["acceptance_ok"] = ok
        print("[vec-index][verify]", json.dumps(obs, ensure_ascii=False))
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(obs, ensure_ascii=False, indent=2))
        return 0 if ok else 3
    rows = topk_search(args.lance, args.column, query, args.k, nprobes=args.nprobes, extra_columns=None)
    hits = [{"_distance": r.get("_distance")} for r in rows]
    print(f"[vec-index][search] k={args.k} hits={len(rows)}: {json.dumps(hits, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
