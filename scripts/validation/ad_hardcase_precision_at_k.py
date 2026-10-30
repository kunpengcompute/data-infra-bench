#!/usr/bin/env python3
"""AD hardcase I 阶段检索质量：由**人工相关性标注**计算每条查询的 Precision@K / Recall@K（设计文档 §5 第 6 步）。

输入 = run_ad_hardcase 导出的 <out>/query_labeling_sheet.jsonl，由标注人把每行 "relevant" 填成 true/false
（看 description + 对应 sample 的相机图像判断该事件是否符合查询文本）。不做任何自动判定、不猜缺失标注：
Top-K 里只要有一行没标（relevant 仍为 null）就直接失败。

  Precision@K = Top-K 中相关条数 / K
  Recall@K    = Top-K 中相关条数 / 该查询在标注池中的相关总数（池 = 标注表里该查询的全部行）

    python scripts/validation/ad_hardcase_precision_at_k.py --labels <out>/query_labeling_sheet.jsonl [--k 5 10]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def precision_recall(rows: list[dict], ks: list[int]) -> dict[str, dict]:
    by_q: dict[str, list[dict]] = {}
    for r in rows:
        by_q.setdefault(r["query_name"], []).append(r)
    out: dict[str, dict] = {}
    for q, rs in sorted(by_q.items()):
        rs = sorted(rs, key=lambda r: int(r["rank"]))
        unlabeled = [r["rank"] for r in rs if r.get("relevant") is None]
        if unlabeled:
            raise ValueError(f"查询 {q!r} 有 {len(unlabeled)} 行未标注（rank={unlabeled[:10]}）；补完标注再算，不猜")
        total_rel = sum(1 for r in rs if r["relevant"])
        res = {"n_results": len(rs), "n_relevant_in_pool": total_rel}
        for k in ks:
            top = rs[:k]
            hit = sum(1 for r in top if r["relevant"])
            res[f"precision@{k}"] = round(hit / k, 4) if len(top) >= k else None   # 结果不足 K 条不报
            res[f"recall@{k}"] = round(hit / total_rel, 4) if total_rel else None
        out[q] = res
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args()
    rows = [json.loads(x) for x in Path(args.labels).read_text(encoding="utf-8").splitlines() if x.strip()]
    try:
        rep = precision_recall(rows, args.k)
    except ValueError as exc:
        print(f"[p@k] ❌ {exc}", file=sys.stderr)
        return 1
    text = json.dumps(rep, ensure_ascii=False, indent=2)
    if args.report_json:
        Path(args.report_json).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
