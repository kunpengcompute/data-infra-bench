#!/usr/bin/env python3
"""从真实语料派生一个**带已知近重复、按 ID 给出期望结果**的文本去重 fixture。

给 pipeline_text_fineweb_minhash_lsh 用：精确去重只能删逐字相同的行，这份数据要能证明
MinHash-LSH 多删掉了什么，并且删得对不对可以逐条核对。

做法（不合成语料）：
  1. 原文：源语料里前若干篇“长英文”真实文档（>= --min-words 个空格词、ASCII 占比 >= 0.98），
     并剔除与已选原文 5 词 shingle Jaccard > --max-original-jaccard 的文档，避免语料自带的
     近重复让期望结果失真。
  2. 簇：抽 --clusters 篇原文，各派生 4 个变体：
       exact      逐字复制
       spacing    只改空白（词间双空格、首尾空格）——按 DJ 切词规则与原文完全相同
       one_word   中部替换一个词
       chain      在 one_word 基础上再替换一个词（与 one_word 相近，经它连到原文）
     每个变体与其来源文档的 Jaccard 都必须 >= --min-variant-jaccard（默认 0.93，此时 8×8 LSH
     的碰撞概率 >= 0.999），远离阈值，两引擎哈希族不同也应得到同一结果。
  3. 全部行按 --seed 打乱后，source_doc_id = 打乱后的行号（冻结在数据里，不在运行期生成）。
  4. 期望：每簇保留 source_doc_id 最小的一条，其余删除；不在簇里的原文全部保留。

产物（<out> 为 .lance 路径）：
  <out>                      Lance：text, source_doc_id
  <fixture_id>.jsonl          DJ baseline 读的同源 JSONL mirror
  <fixture_id>.manifest.json  来源、参数、行数、期望文件 sha256
  <fixture_id>.expected.json  按 ID 的期望结果（簇成员、应保留、应删除）

用法::

    python scripts/data/build_text_neardup_fixture.py \\
        --source $VOLC_DE_BENCH_ROOT/fixtures/text_corpus_s0.lance \\
        --out    $VOLC_DE_BENCH_ROOT/fixtures/text_neardup_s0.lance
    python scripts/data/build_input_fingerprint_sidecar.py --input $VOLC_DE_BENCH_ROOT/fixtures/text_neardup_s0.lance
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

ID_FIELD = "source_doc_id"
WINDOW = 5


def dj_tokens(text: str) -> list[str]:
    """DJ space 切词：转小写、只按空格切、丢空词（与 runner/minhash_lsh.dj_space_tokens_text 同口径）。"""
    return [w for w in text.lower().split(" ") if w]


def shingles(text: str) -> frozenset[str]:
    w = dj_tokens(text)
    return frozenset(" ".join(w[i:i + WINDOW]) for i in range(len(w) - WINDOW + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def _replace_word(text: str, position: float, word: str) -> str:
    parts = text.split(" ")
    idx = max(0, min(len(parts) - 1, int(len(parts) * position)))
    parts[idx] = word
    return " ".join(parts)


def pick_originals(texts: list[str], *, n: int, min_words: int, max_jaccard: float) -> list[str]:
    picked: list[str] = []
    picked_sh: list[frozenset[str]] = []
    for t in texts:
        if len(picked) >= n:
            break
        if len(dj_tokens(t)) < min_words or sum(c.isascii() for c in t) / len(t) < 0.98:
            continue
        sh = shingles(t)
        if any(jaccard(sh, o) > max_jaccard for o in picked_sh):
            continue
        picked.append(t)
        picked_sh.append(sh)
    if len(picked) < n:
        raise ValueError(f"source has only {len(picked)} qualifying documents, need {n}")
    return picked


def build_rows(originals: list[str], *, clusters: int, seed: int,
               min_variant_jaccard: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """返回 (行, 期望)。纯函数、确定性。"""
    if clusters > len(originals):
        raise ValueError(f"clusters({clusters}) > originals({len(originals)})")
    rng = random.Random(seed)
    cluster_src = set(rng.sample(range(len(originals)), clusters))
    rows: list[dict[str, Any]] = []
    for oi, text in enumerate(originals):
        group = f"c{oi:05d}" if oi in cluster_src else None
        rows.append({"text": text, "_group": group, "_kind": "original"})
        if group is None:
            continue
        one = _replace_word(text, 0.5, "variantword")
        variants = [
            ("exact", text, text),
            ("spacing", "  " + text.replace(" ", "  ") + " ", text),
            ("one_word", one, text),
            ("chain", _replace_word(one, 0.3, "anotherword"), one),
        ]
        for kind, vtext, parent in variants:
            j = jaccard(shingles(vtext), shingles(parent))
            if j < min_variant_jaccard:
                raise ValueError(f"original {oi} variant {kind}: jaccard {j:.3f} < {min_variant_jaccard}")
            rows.append({"text": vtext, "_group": group, "_kind": kind})
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r[ID_FIELD] = i

    members: dict[str, list[int]] = {}
    for r in rows:
        if r["_group"] is not None:
            members.setdefault(r["_group"], []).append(r[ID_FIELD])
    kept = sorted([min(ids) for ids in members.values()]
                  + [r[ID_FIELD] for r in rows if r["_group"] is None])
    dropped = sorted(i for ids in members.values() for i in ids if i != min(ids))
    expected = {
        "id_field": ID_FIELD,
        "rule": "each near-duplicate cluster keeps its smallest source_doc_id; documents outside clusters are kept",
        "rows": len(rows),
        "clusters": [{"cluster": g, "member_ids": sorted(ids), "expected_kept": min(ids)}
                     for g, ids in sorted(members.items())],
        "expected_kept_ids": kept,
        "expected_dropped_ids": dropped,
        "kinds": {k: sum(1 for r in rows if r["_kind"] == k)
                  for k in ("original", "exact", "spacing", "one_word", "chain")},
    }
    return rows, expected


def main() -> int:
    ap = argparse.ArgumentParser(description="build a text near-duplicate fixture with per-ID expectations")
    ap.add_argument("--source", required=True, help="real text corpus Lance (read only)")
    ap.add_argument("--out", required=True, help="output fixture .lance path")
    ap.add_argument("--field", default="text")
    ap.add_argument("--originals", type=int, default=400)
    ap.add_argument("--clusters", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261026)
    ap.add_argument("--min-words", type=int, default=200)
    ap.add_argument("--max-original-jaccard", type=float, default=0.3)
    ap.add_argument("--min-variant-jaccard", type=float, default=0.93)
    args = ap.parse_args()

    import lance
    import pyarrow as pa

    src = lance.dataset(args.source)
    texts = [t for t in src.to_table(columns=[args.field]).column(args.field).to_pylist() if t]
    originals = pick_originals(texts, n=args.originals, min_words=args.min_words,
                               max_jaccard=args.max_original_jaccard)
    rows, expected = build_rows(originals, clusters=args.clusters, seed=args.seed,
                                min_variant_jaccard=args.min_variant_jaccard)
    data = [{"text": r["text"], ID_FIELD: r[ID_FIELD]} for r in rows]

    out = Path(args.out)
    stem = out.with_suffix("")
    if out.exists():
        import shutil
        shutil.rmtree(out)
    table = pa.table({"text": pa.array([d["text"] for d in data], pa.large_string()),
                      ID_FIELD: pa.array([d[ID_FIELD] for d in data], pa.int64())})
    lance.write_dataset(table, str(out), mode="create")
    with open(f"{stem}.jsonl", "w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    expected_path = Path(f"{stem}.expected.json")
    expected_path.write_text(json.dumps(expected, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    manifest = {
        "dataset_id": out.stem,
        "rows": len(data),
        "field": "text",
        "id_field": ID_FIELD,
        "source": str(args.source),
        "source_rows": src.count_rows(),
        "source_text_sha256": hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest(),
        "params": {k: getattr(args, k) for k in ("originals", "clusters", "seed", "min_words",
                                                 "max_original_jaccard", "min_variant_jaccard")},
        "expected_path": expected_path.name,
        # 输入 Lance 指纹不覆盖期望文件：记下它的哈希，golden / 核对脚本使用前先校验
        "expected_sha256": hashlib.sha256(expected_path.read_bytes()).hexdigest(),
        "builder": "scripts/data/build_text_neardup_fixture.py",
    }
    Path(f"{stem}.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")
    print(f"[neardup-fixture] {out} rows={len(data)} clusters={args.clusters} "
          f"expected_kept={len(expected['expected_kept_ids'])} expected_dropped={len(expected['expected_dropped_ids'])}")
    print(f"[neardup-fixture] next: python scripts/data/build_input_fingerprint_sidecar.py --input {out}")
    print("[neardup-fixture] then:  python scripts/data/freeze_fixture_bundle.py "
          f"--record configs/fixture_freeze/{out.stem}.json --write   # commit the record; copy the bundle, do not rebuild")
    return 0


if __name__ == "__main__":
    sys.exit(main())
