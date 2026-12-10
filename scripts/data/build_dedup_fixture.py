#!/usr/bin/env python3
"""从真实语料派生一个**带已知精确重复**的 dedup 专用 fixture。

背景：text_corpus_minhash_dedup golden 契约要求 `has_kept_and_dropped`（含 filter/dedup 的
core 须既有保留又有剔除样本）。但 text_corpus_s0.lance 是 10 万行真实干净语料，前 2000 行
（golden 样本档 VOLC_INPUT_ROW_CAP）里既无重复又全过 filter → dedup 一行不删 → dropped=0 → FAIL。

做法：**不合成语料**，而是
从真实语料取前 N 行，把前 D 个真实文档各复制一份（精确重复，真实文本），使 dedup **确定性**删掉 D 行。

产物：`text_corpus_dedup_s0.lance`（真实语料主体 + D 个已知精确重复）。dedup 后 unique=N-D、
dropped=D，both>0 → golden has_kept_and_dropped 满足，且真验证了 dedup 算子确实生效。

用法::

    python scripts/data/build_dedup_fixture.py \\
        --source $VOLC_DE_BENCH_ROOT/fixtures/text_corpus_s0.lance \\
        --out    $VOLC_DE_BENCH_ROOT/fixtures/text_corpus_dedup_s0.lance \\
        --sample-rows 2000 --inject-dups 50 --field text

  之后建 sidecar（golden input_fingerprint）：
    python scripts/data/build_input_fingerprint_sidecar.py --input <out>.lance
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _id_key(row: Mapping[str, Any]) -> str | None:
    """返回行里像 id 的列名（保持 fixture 表主键唯一，重复行 text 相同但 id 需不同）。"""
    for k in ("id", "sample_id", "object_id", "doc_id", "_id"):
        if k in row:
            return k
    return None


def inject_exact_dups(
    rows: list[dict[str, Any]],
    n_dups: int,
    *,
    field: str = "text",
) -> tuple[list[dict[str, Any]], int]:
    """把前 n_dups 个文档各复制一份（精确重复），复制体紧跟原行放在最前部。

    纯函数、确定性：
    - 输出前 2*n_dups 行 = n_dups 个文档各出现两次（背靠背）→ dedup 无论 cap≥2*n_dups 都能命中。
    - 复制体的 text 与原行**逐字相同**（真实文本，非合成）→ minhash_lsh_key 必同键 → 必被 dedup 合并。
    - 若有 id 列，复制体 id 追加 "__dup" 后缀保持表主键唯一（dedup 按 text 不看 id）。
    返回 (新行列表, 实际注入的重复数)。要求 len(rows) >= 2*n_dups 且各行有非空 field。
    """
    if n_dups < 0:
        raise ValueError("n_dups 必须 >= 0")
    usable = [r for r in rows if str(r.get(field) or "").strip()]
    if n_dups == 0:
        return list(usable), 0
    if len(usable) < 2 * n_dups:
        raise ValueError(
            f"可用行数 {len(usable)} < 2*n_dups {2 * n_dups}：源语料不足以注入 {n_dups} 个重复对"
        )
    id_key = _id_key(usable[0])
    head: list[dict[str, Any]] = []
    for i in range(n_dups):
        orig = dict(usable[i])
        dup = dict(usable[i])  # 精确复制真实文本
        if id_key is not None and dup.get(id_key) is not None:
            dup[id_key] = f"{dup[id_key]}__dup{i}"
        head.append(orig)
        head.append(dup)
    # tail 从第 n_dups 行起、末尾去掉 n_dups 行给复制体腾位 → 总行数守恒 = len(usable)。
    tail = [dict(r) for r in usable[n_dups: len(usable) - n_dups]]
    return head + tail, n_dups


def _read_lance_rows(path: str) -> list[dict[str, Any]]:
    import lance
    return lance.dataset(path).to_table().to_pylist()


def _write_lance_rows(rows: list[dict[str, Any]], out: str) -> None:
    import lance
    import pyarrow as pa

    _clean_lance_for_overwrite(out)
    lance.write_dataset(pa.Table.from_pylist(rows), out, mode="overwrite")


def _write_jsonl_mirror(rows: list[dict[str, Any]], out_lance: str) -> str:
    """写 DJ baseline 读的 JSONL mirror。两引擎同源：Daft 读 .lance、DataJuicer 读 .jsonl。

    命名必须是 `<fixture_id>.jsonl`——对齐 build_lance_fixture.py 的**文本** fixture 约定，
    也是 tasks/pipeline_text_fineweb_minhash_lsh_v1.json 里 input.jsonl_mirror 显式写死的名字。
    ⚠️ 不要写成 `.mirror.jsonl`：那是 canonical **媒体**表的 sibling 约定。input_loader 里
    显式 jsonl_mirror 优先于 sibling 推导，名字对不上直接 FileNotFoundError。
    """
    import json

    mirror = str(Path(out_lance).with_suffix("")) + ".jsonl"
    with open(mirror, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return mirror


def _clean_lance_for_overwrite(uri: str) -> None:
    import shutil
    if "://" in uri:
        return
    p = Path(uri)
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    elif p.exists():
        p.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description="build dedup fixture with known exact duplicates")
    ap.add_argument("--source", required=True, help="真实语料 Lance（源，不改动）")
    ap.add_argument("--out", required=True, help="输出 dedup fixture Lance 路径")
    ap.add_argument("--sample-rows", type=int, default=2000,
                    help="从源取前 N 行作 fixture 主体（含注入的重复；应 >= golden cap）")
    ap.add_argument("--inject-dups", type=int, default=50, help="注入的精确重复文档数 D（=dedup 应删行数）")
    ap.add_argument("--field", default="text", help="去重依据的文本列名")
    args = ap.parse_args()

    src_rows = _read_lance_rows(args.source)
    base = src_rows[: max(args.sample_rows, 2 * args.inject_dups)]
    out_rows, injected = inject_exact_dups(base, args.inject_dups, field=args.field)
    # 截到 sample_rows（注入的重复对全在最前 2*D 行内，cap 截断不会切掉它们）
    out_rows = out_rows[: args.sample_rows]

    _write_lance_rows(out_rows, args.out)
    mirror = _write_jsonl_mirror(out_rows, args.out)
    print(f"[dedup-fixture] JSONL mirror（DJ baseline 读）-> {mirror}")

    unique_expected = len(out_rows) - injected
    print(f"[dedup-fixture] ✅ {args.source} → {args.out}")
    print(f"[dedup-fixture]   total_rows={len(out_rows)} injected_exact_dups={injected} "
          f"expected_post_dedup_unique={unique_expected}")
    print(f"[dedup-fixture]   golden 期望：kept={unique_expected}>0, dropped={injected}>0 → has_kept_and_dropped ✓")
    print(f"[dedup-fixture]   下一步：python scripts/data/build_input_fingerprint_sidecar.py --input {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
