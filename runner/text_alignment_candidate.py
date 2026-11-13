"""Explicit DJ-aligned clean/dedup/chunk candidate; never changes legacy routing."""
from __future__ import annotations

import json
import time
from pathlib import Path

from ops.text_alignment_candidate import (
    DJ_ALIGNED_MAPPER_PARAMS, make_dj_chunker, make_dj_doc_hash, make_dj_mapper,
    native_replace_steps, text_dep_versions,
)


def candidate_frame(rows: list[dict], pipeline: list[dict], *, native_expressions: bool = False):
    import daft
    from daft import DataType, col

    if not rows or any(not isinstance(r.get("text"), str) or "source_doc_id" not in r for r in rows):
        raise ValueError("nonempty rows with source_doc_id and string text required")
    if len({str(r["source_doc_id"]) for r in rows}) != len(rows):
        raise ValueError("source_doc_id must be unique before chunk expansion")
    text_dep_versions(s["dj_ops"] for s in pipeline)
    df = daft.from_pylist([{**r, "_candidate_order": i} for i, r in enumerate(rows)])
    routes = []
    expanded = False
    for step in pipeline:
        op, params = step["dj_ops"], step.get("params")
        if op == "document_deduplicator":
            if expanded:
                raise ValueError("dedup must precede chunk expansion")
            fn = daft.func(return_dtype=DataType.string())(make_dj_doc_hash(params))
            df = df.with_column("_candidate_hash", fn(col("text")))
            first = df.groupby("_candidate_hash").agg(col("_candidate_order").min())
            df = df.join(first.select("_candidate_order"), on="_candidate_order", how="semi").exclude("_candidate_hash")
            route = "dj_hash_first_input_row"
        elif op == "text_chunk_mapper":
            if expanded:
                raise ValueError("only one chunk expansion supported")
            dtype = DataType.list(DataType.struct({"chunk_index": DataType.int64(), "text": DataType.string()}))
            fn = daft.func(return_dtype=dtype)(make_dj_chunker(params))
            df = df.with_column("_candidate_chunks", fn(col("text")))
            df = df.explode(col("_candidate_chunks")).where(col("_candidate_chunks").not_null())
            df = df.with_column("chunk_index", col("_candidate_chunks")["chunk_index"])
            df = df.with_column("text", col("_candidate_chunks")["text"]).exclude("_candidate_chunks")
            expanded, route = True, "dj_chunk_expand"
        elif op in DJ_ALIGNED_MAPPER_PARAMS:
            replacements = native_replace_steps(op, params) if native_expressions else None
            if replacements is not None:
                expr = col("text")
                for pattern, replacement in replacements:
                    expr = expr.regexp_replace(pattern, replacement)
                df, route = df.with_column("text", expr), "dj_equivalent_native_expression"
            else:
                fn = daft.func(return_dtype=DataType.string())(make_dj_mapper(op, params))
                df, route = df.with_column("text", fn(col("text"))), "dj_object_udf"
        else:
            raise ValueError(f"unsupported candidate operator: {op}; not silently skipped")
        routes.append({"op": op, "implementation": route})
    if not expanded:
        df = df.with_column("chunk_index", daft.lit(0))
    return df.sort(["_candidate_order", "chunk_index"]).select("source_doc_id", "chunk_index", "text"), routes


def main() -> int:
    import argparse
    import daft

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="JSONL with source_doc_id and text")
    parser.add_argument("--out", type=Path, required=True, help="New Lance directory (never overwritten)")
    parser.add_argument("--executor", choices=("ray", "local"), default="ray")
    parser.add_argument("--native-expressions", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".metrics.json").exists():
        raise FileExistsError(args.out)
    task = json.loads(args.task.read_text())
    if task.get("candidate_kind") != "dj_clean_dedup_chunk":
        raise ValueError("explicit dj_clean_dedup_chunk candidate task required")
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    daft.set_runner_ray() if args.executor == "ray" else daft.set_runner_native()
    start = time.perf_counter()
    df, routes = candidate_frame(rows, task["pipeline"], native_expressions=args.native_expressions)
    df.write_lance(str(args.out), mode="create")
    elapsed = time.perf_counter() - start
    import lance

    result = lance.dataset(str(args.out)).to_table()
    metrics = {"task_id": task["task_id"], "candidate": True, "formal": False, "executor": args.executor,
               "input_documents": len(rows), "output_documents": len(set(result["source_doc_id"].to_pylist())),
               "output_chunks": result.num_rows, "failures": 0, "elapsed_s": elapsed, "routes": routes,
               "scope": "clean/dedup/chunk only; not TXT-02 MinHash or a complete quality-filter pipeline"}
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
