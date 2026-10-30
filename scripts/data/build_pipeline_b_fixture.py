#!/usr/bin/env python3
"""非破坏性生成 Pipeline B MinHash-LSH Parquet fixture。"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from paths import resolve_data_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="fixtures/text_fineweb_edu_s0.lance")
    ap.add_argument("--output-dir", default="fixtures/pipeline_b")
    ap.add_argument("--rows", type=int, default=None)
    args = ap.parse_args()
    import lance
    import pyarrow as pa
    import pyarrow.parquet as pq

    cap = args.rows or int(os.environ.get("VOLC_INPUT_ROW_CAP", "1000"))
    source = resolve_data_path(args.source)
    source_texts = lance.dataset(str(source)).to_table(columns=["text"]).column("text").to_pylist()
    if not source_texts:
        raise ValueError(f"source fixture contains no rows: {source}")
    texts = [source_texts[i % len(source_texts)] for i in range(cap)]
    rows = []
    for i, raw in enumerate(texts):
        text = str(raw or "")
        rows.append({"doc_id": f"doc-{i:012d}", "text": text})
        if i % 10 == 0:
            rows.append({"doc_id": f"near-{i:012d}", "text": text + " small near duplicate suffix"})
    out = resolve_data_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=pa.schema([("doc_id", pa.string()), ("text", pa.string())])), out / "documents.parquet")
    print(f"[pipeline-b-fixture] source_rows={len(texts)} documents={len(rows)} output={out}")


if __name__ == "__main__":
    main()
