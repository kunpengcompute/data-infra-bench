from unittest.mock import patch

import daft
import pytest

from runner.pipeline_builder import _apply_execution_group, run_daft_text_pipeline


def test_official_flags_do_not_disable_native_and_per_op_override_works():
    pipeline = [{"dj_ops": "clean_email_mapper"}, {"dj_ops": "whitespace_normalization_mapper"}]
    metrics = run_daft_text_pipeline(
        {"kind": "synthetic_text", "field": "text", "data": ["x@y.com\nhello"], "rows": 1}, pipeline,
        cluster_profile={"use_ray": False, "operator_mode": "native", "official_text_ops": True,
                         "operator_implementations": {"whitespace_normalization_mapper": "udf"}})
    routes = metrics["operator_execution"]
    assert routes[0]["implementation"] == "dj_equivalent_native_expression"
    assert routes[1]["implementation"] == "python_udf"
    assert routes[1]["requested"] == "udf"
    assert metrics["output_rows"] == 1


def test_native_size_is_wired_through_pipeline_on_lance_metadata(tmp_path):
    import lance
    import pyarrow as pa
    uri = str(tmp_path/"inputs.lance")
    lance.write_dataset(pa.table({"path": ["not-opened-a", "not-opened-b"], "bytes": [10, 100]}), uri)
    with patch("runner.pipeline_builder.resolve_filter_fn", side_effect=AssertionError("UDF must not run")):
        result = run_daft_text_pipeline(
            {"kind": "lance", "field": "path", "lance_path": uri, "rows": 2},
            [{"dj_ops": "image_size_filter", "params": {"min_size": 20, "max_size": 200}}],
            cluster_profile={"use_ray": False, "native_expressions": True, "official_media_ops": True})
    assert result["output_rows"] == 1
    assert result["operator_execution"][0]["implementation"] == "native_metadata_size_filter"
    assert result["filter_execution"][0]["mode"] == "native_expr"


def test_requested_native_without_available_route_is_recorded_as_fallback():
    result = run_daft_text_pipeline(
        {"kind": "synthetic_text", "field": "text", "data": ["abc"], "rows": 1},
        [{"dj_ops": "fix_unicode_mapper"}], cluster_profile={"use_ray": False, "operator_mode": "native"})
    assert result["operator_execution"][0]["native_fallback"]
    assert result["operator_execution"][0]["implementation"] == "python_udf"


def test_custom_native_text_parameters_are_not_ignored():
    def custom(value):
        return "custom:"+value
    step = {"dj_ops": "clean_links_mapper", "params": {"pattern": "x", "repl": "y"}}
    records = []
    with patch("runner.pipeline_builder.resolve_mapper_fn", return_value=custom):
        df, field = _apply_execution_group(daft.from_pydict({"text": ["x"]}), "text", "mapper", [step],
                     native_length_filter=False, native_expressions=True, operator_execution=records)
    assert df.to_pydict()[field] == ["custom:x"]
    assert records[0]["native_fallback"]


def test_native_rules_preserve_legacy_whitespace_and_chunk_udfs():
    from registry import resolve_mapper_fn
    from ops.text_ops import MAPPER_REGISTRY
    from ops.datajuicer_cpu_text_ops import dj_sentence_split

    assert resolve_mapper_fn("whitespace_normalization_mapper")("a\nb") == "a b"
    assert MAPPER_REGISTRY["text_chunk_mapper"] is dj_sentence_split
