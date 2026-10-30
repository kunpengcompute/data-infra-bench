"""候选 Pipeline B：Daft 原生 MinHash-LSH 模糊去重。

Python 只构造 lazy plan。MinHash、band 展开、候选分组、代表选择、join、
聚合和 Parquet I/O 均使用 Daft 原生表达式/关系算子，不使用 Python UDF。
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any

import daft
from daft import col, lit

from paths import resolve_data_path
from runner.native_expr import column_names, hash64, lower, regexp_replace, strip
from runner.pipeline_builder import init_daft_runner
from runner.timing_utils import merge_timing_metrics


def _apply_row_cap(df: daft.DataFrame) -> tuple[daft.DataFrame, int | None]:
    raw = os.environ.get("VOLC_INPUT_ROW_CAP", "").strip()
    if not raw:
        return df, None
    cap = int(raw)
    if cap <= 0:
        raise ValueError("VOLC_INPUT_ROW_CAP must be positive when set")
    return df.limit(cap), cap


def _read_documents(resolved_input: dict[str, Any]) -> daft.DataFrame:
    if resolved_input["kind"] == "parquet":
        return daft.read_parquet(str(resolved_input["parquet_path"]))
    if resolved_input["kind"] == "lance":
        return daft.read_lance(str(resolved_input["lance_path"]))
    raise ValueError("Pipeline B requires parquet or lance input")


def run_pipeline_b(
    task: dict[str, Any],
    resolved_input: dict[str, Any],
    *,
    cluster_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    profile = cluster_profile or {}
    runner_backend, ray_init_s = init_daft_runner(profile)
    started = time.perf_counter()
    docs = _read_documents(resolved_input)
    missing = {"doc_id", "text"} - set(column_names(docs))
    if missing:
        raise ValueError("Pipeline B schema missing: " + ", ".join(sorted(missing)))
    docs, row_cap = _apply_row_cap(docs)
    into_partitions = int(profile.get("into_partitions") or 0)
    if into_partitions:
        docs = docs.into_partitions(into_partitions)

    params = task.get("params") or {}
    num_hashes = int(params.get("num_hashes", 64))
    ngram_size = int(params.get("ngram_size", 5))
    bands = int(params.get("bands", 8))
    if num_hashes <= 0 or bands <= 0 or num_hashes % bands:
        raise ValueError("num_hashes must be positive and divisible by bands")
    rows_per_band = num_hashes // bands

    normalized = regexp_replace(lower(strip(col("text"))), r"\s+", " ")
    docs = (
        docs.select("doc_id", "text")
        .with_column("normalized_text", normalized)
        .where(col("normalized_text").not_null() & (col("normalized_text").length() > lit(0)))
        .with_column(
            "minhash_signature",
            col("normalized_text").minhash(
                num_hashes=num_hashes,
                ngram_size=ngram_size,
                seed=int(params.get("seed", 1)),
                hash_function="xxhash3_64",
            ),
        )
    )

    # 以原生 list slice + hash 构造 band。Python 循环只展开固定计划，不处理数据。
    band_frames = []
    for band_idx in range(bands):
        start = band_idx * rows_per_band
        band_frames.append(
            docs.select("doc_id", "minhash_signature")
            .with_column("band_idx", lit(band_idx))
            .with_column(
                "band_hash",
                hash64(col("minhash_signature").slice(start, start + rows_per_band)),
            )
            .select("doc_id", "band_idx", "band_hash")
        )
    expanded = band_frames[0]
    for frame in band_frames[1:]:
        expanded = expanded.union_all(frame)

    band_representatives = expanded.groupby("band_idx", "band_hash").agg(
        col("doc_id").min().alias("band_rep")
    )
    labels = (
        expanded.join(band_representatives, on=["band_idx", "band_hash"], how="inner")
        .groupby("doc_id")
        .agg(col("band_rep").min().alias("component_rep"))
    )
    deduped = (
        docs.join(labels, on="doc_id", how="inner")
        .where(col("doc_id") == col("component_rep"))
        .select("doc_id", "normalized_text", "minhash_signature", "component_rep")
    )

    plan = io.StringIO()
    deduped.explain(show_all=True, file=plan)
    udf_markers = sum(plan.getvalue().lower().count(x) for x in ("python udf", "pyudf", "actorpoolproject"))
    if udf_markers:
        raise AssertionError(f"Pipeline B physical plan contains {udf_markers} Python UDF markers")

    # 先写出主结果，再从已物化的小结果做验收，避免每个 count action 都重跑整条
    # MinHash + 8-band union + shuffle 计划。
    input_rows = row_cap or int(resolved_input.get("rows") or 0)
    output_root = resolve_data_path((task.get("output") or {}).get("path", "outputs/pipeline_b_data"))
    run_dir = output_root / f"run-{time.time_ns()}"
    deduped.write_parquet(str(run_dir / "deduped"), write_mode="append", compression="snappy")
    output_rows = daft.read_parquet(str(run_dir / "deduped" / "**" / "*.parquet")).count_rows()
    readback_rows = output_rows

    execute_s = time.perf_counter() - started
    total_s = ray_init_s + execute_s
    ops = ["native_normalize_minhash", "native_lsh_banding", "candidate_groupby", "representative_join", "parquet_write_readback"]
    return merge_timing_metrics(
        {
            "elapsed_s": total_s,
            "input_rows": input_rows,
            "output_rows": output_rows,
            "pipeline_ops": ops,
            "impl": "daft-native-minhash-lsh-zero-udf",
            "runner_backend": runner_backend,
            "dataset_uri": resolved_input.get("dataset_uri"),
            "candidate_buckets": None,
            "readback_rows": readback_rows,
            "output_uri": str(run_dir),
            "invariants": {"python_udf_nodes": 0, "physical_plan_udf_markers": udf_markers},
        },
        operator_timings=[],
        api_timings={"ray": {"elapsed_s": ray_init_s}, "daft": {"plan_and_execute_s": execute_s, "into_partitions": into_partitions or None}},
        timing_breakdown={"engine": "daft_ray", "total_s": round(total_s, 6), "buckets": {"ray_init_s": round(ray_init_s, 6), "pipeline_execute_s": round(execute_s, 6)}},
    )
