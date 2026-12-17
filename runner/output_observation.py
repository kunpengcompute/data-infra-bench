"""Consume real output columns and retain comparison evidence, without equality gates."""
from __future__ import annotations

import base64
import difflib
import math
import time


def _preview(value, depth=0):
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return value[:512]
    if isinstance(value, bytes):
        return {"bytes": len(value), "base64_prefix": base64.b64encode(value[:32]).decode()}
    if depth >= 2:
        return str(value)[:128]
    if isinstance(value, (list, tuple)):
        return {"length": len(value), "first_values": [_preview(x, depth+1) for x in value[:8]]}
    if isinstance(value, dict):
        return {str(k): _preview(v, depth+1) for k, v in list(value.items())[:16]}
    return str(value)[:512]


def _arrow_preview(array, index, depth=0):
    """Slice nested/binary values before Python conversion (frames can be huge)."""
    return _scalar_preview(array[index], depth)


def _scalar_preview(scalar, depth):
    import pyarrow as pa
    if not scalar.is_valid:
        return None
    kind = scalar.type
    if pa.types.is_binary(kind) or pa.types.is_large_binary(kind) or pa.types.is_fixed_size_binary(kind):
        buffer = scalar.as_buffer()
        return {"bytes": len(buffer), "base64_prefix": base64.b64encode(memoryview(buffer)[:32]).decode()}
    if pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind):
        values = scalar.values
        return {"length": len(values), "first_values": [] if depth >= 2 else
                [_arrow_preview(values, i, depth+1) for i in range(min(8, len(values)))]}
    if pa.types.is_struct(kind):
        if depth >= 2:
            return {"type": "struct", "fields": len(kind)}
        return {field.name: _scalar_preview(scalar[field.name], depth+1) for field in list(kind)[:16]}
    return _preview(scalar.as_py(), depth)


def observe_dataframe(df, *, sample_limit=16, results_buffer_size=2):
    """Stream every selected column, count actual rows, keep only a bounded preview.

    Unlike df.count_rows(), partition iteration requests actual projected values;
    a cardinality-preserving mapper therefore cannot disappear from the query.
    Buffers are bounded by partition count, not an absolute per-partition byte cap.
    """
    if sample_limit < 0:
        raise ValueError("output_sample_limit must be nonnegative")
    import pyarrow as pa
    import pyarrow.compute as pc

    start = time.perf_counter()
    rows, parts, payload_bytes = 0, 0, 0
    columns, samples = {}, []
    summary_s = 0.0
    for partition in df.iter_partitions(results_buffer_size=results_buffer_size):
        # Native returns MicroPartition; Ray returns its ObjectRef.
        if not hasattr(partition, "to_arrow"):
            import ray
            partition = ray.get(partition)
        table = partition.to_arrow()
        tick = time.perf_counter()
        rows += table.num_rows
        parts += 1
        payload_bytes += table.nbytes
        for field, array in zip(table.schema, table.columns):
            record = columns.setdefault(field.name, {"dtype": str(field.type), "null_rows": 0,
                                                      "non_null_rows": 0, "arrow_bytes": 0})
            record["null_rows"] += array.null_count
            record["non_null_rows"] += len(array)-array.null_count
            record["arrow_bytes"] += array.nbytes
            if pa.types.is_integer(field.type) or pa.types.is_floating(field.type):
                bounds = pc.min_max(array).as_py()
                for name in ("min", "max"):
                    value = bounds[name]
                    if value is not None and (not isinstance(value, float) or math.isfinite(value)):
                        key = "numeric_"+name
                        if key not in record:
                            record[key] = value
                        else:
                            record[key] = (min if name == "min" else max)(record[key], value)
        remaining = sample_limit-len(samples)
        if remaining > 0:
            samples.extend({field.name: _arrow_preview(table.column(field.name), i)
                            for field in list(table.schema)[:16]}
                           for i in range(min(remaining, table.num_rows)))
        summary_s += time.perf_counter()-tick
        del table, partition
    return {"rows": rows, "columns": columns, "partitions": parts, "arrow_bytes": payload_bytes,
            "samples": samples, "sample_limit": sample_limit, "sample_selection": "first_streamed_rows",
            "sample_order_stable": False, "statistics_scope": "full_output",
            "materialization": "stream_projected_columns", "summary_s": summary_s,
            "elapsed_s": time.perf_counter()-start, "equality_required": False}


def compare_observations(left, right, *, id_field=None):
    """Descriptive similarity only: differing rows/values never fail a benchmark."""
    a, b = int(left["rows"]), int(right["rows"])
    result = {"left_rows": a, "right_rows": b, "row_delta": b-a,
              "left_statistics_scope": left.get("statistics_scope", "unknown"),
              "right_statistics_scope": right.get("statistics_scope", "unknown"),
              "row_relative_difference": abs(a-b)/max(a, b) if max(a, b) else 0.0,
              "row_count_ratio": b/a if a else (1.0 if not b else None),
              "same_row_count": a == b, "equality_required": False,
              "data_equivalence": "not_determined_by_row_count", "columns": {}}
    for name in sorted(set(left.get("columns", {})) | set(right.get("columns", {}))):
        result["columns"][name] = {"left": left.get("columns", {}).get(name),
                                     "right": right.get("columns", {}).get(name)}
    if id_field:
        la = {str(r[id_field]): r for r in left.get("samples", []) if id_field in r}
        rb = {str(r[id_field]): r for r in right.get("samples", []) if id_field in r}
        common = sorted(set(la) & set(rb))
        pairs = []
        for key in common:
            for column in sorted(set(la[key]) & set(rb[key])):
                av, bv = la[key][column], rb[key][column]
                item = {"id": key, "column": column, "equal_preview": av == bv}
                if isinstance(av, str) and isinstance(bv, str):
                    item["text_preview_similarity"] = difflib.SequenceMatcher(None, av, bv).ratio()
                pairs.append(item)
        result["sample_comparison"] = {"scope": "bounded_truncated_preview_only",
                                       "common_sample_ids": len(common), "pairs": pairs}
    return result
