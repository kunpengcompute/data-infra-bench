"""Execution and observation, rather than row-equality gates, protect benchmarks."""
import json
from pathlib import Path
from unittest.mock import patch

import daft
from daft import col
import pytest

from runner.output_observation import compare_observations, observe_dataframe
from runner.pipeline_builder import run_daft_text_pipeline


@pytest.mark.parametrize("sink", [False, True])
def test_end_materialization_executes_mapper_and_observes_values(tmp_path, sink):
    marker = tmp_path/"calls.txt"
    def mapper(value):
        with marker.open("a") as out:
            out.write("called\n")
        return value+"_executed"
    pipeline = [{"dj_ops": "whitespace_normalization_mapper"}]
    if sink:
        pipeline.append({"dj_ops": "write_lance", "params": {"uri": str(tmp_path/"unused.lance")}})
    with patch("runner.pipeline_builder.resolve_mapper_fn", return_value=mapper):
        metrics = run_daft_text_pipeline(
            {"kind": "synthetic_text", "field": "text", "data": ["one", "two"], "rows": 2},
            pipeline, cluster_profile={"use_ray": False, "materialize_policy": "end",
                                       "include_write_lance_in_elapsed": False})
    assert marker.read_text().splitlines() == ["called", "called"]
    assert metrics["output_rows"] == 2
    observation = metrics["output_observation"]
    assert observation["rows"] == 2
    assert observation["materialization"] == "stream_projected_columns"
    assert {next(iter(row.values())) for row in observation["samples"]} == {"one_executed", "two_executed"}


def test_mapper_exception_is_not_pruned_away():
    def broken(value):
        raise RuntimeError("real mapper failed")
    with patch("runner.pipeline_builder.resolve_mapper_fn", return_value=broken):
        with pytest.raises(Exception, match="real mapper failed"):
            run_daft_text_pipeline({"kind": "synthetic_text", "field": "text", "data": ["one"], "rows": 1},
                [{"dj_ops": "whitespace_normalization_mapper"}],
                cluster_profile={"use_ray": False, "materialize_policy": "end"})


def test_observe_empty_null_and_bounded_binary_values():
    df = daft.from_pydict({"id": [1, 2, 3], "text": ["abc", None, "de"],
                           "blob": [b"a"*1000, b"b", None]})
    result = observe_dataframe(df, sample_limit=1)
    assert result["rows"] == 3
    assert len(result["samples"]) == 1
    assert result["columns"]["text"]["null_rows"] == 1
    assert result["columns"]["id"]["numeric_max"] == 3
    assert result["samples"][0]["blob"]["bytes"] == 1000
    json.dumps(result, allow_nan=False)
    assert observe_dataframe(df.limit(0))["rows"] == 0


def test_row_differences_are_evidence_not_failure():
    a = observe_dataframe(daft.from_pydict({"id": [1, 2], "text": ["same", "near text"]}))
    b = observe_dataframe(daft.from_pydict({"id": [1, 2, 3], "text": ["same", "near texts", "new"]}))
    result = compare_observations(a, b, id_field="id")
    assert result["row_delta"] == 1
    assert result["row_relative_difference"] == pytest.approx(1/3)
    assert result["sample_comparison"]["common_sample_ids"] == 2
    assert result["data_equivalence"] == "not_determined_by_row_count"
    assert result["equality_required"] is False


def test_nested_tensor_preview_is_sliced_before_python_expansion():
    import pyarrow as pa
    from runner.output_observation import _arrow_preview
    array = pa.array([{"pixels": list(range(10000)), "payload": b"x"*1000000}])
    preview = _arrow_preview(array, 0)
    assert preview["pixels"]["length"] == 10000
    assert preview["pixels"]["first_values"] == list(range(8))
    assert preview["payload"]["bytes"] == 1000000
    assert len(json.dumps(preview)) < 512


def test_comparison_cli_accepts_legacy_dj_row_counts(tmp_path, monkeypatch, capsys):
    from scripts.validation.compare_output_observations import main
    left, right = tmp_path/"left.json", tmp_path/"right.json"
    left.write_text(json.dumps({"metrics": {"output_rows": 100}}))
    right.write_text(json.dumps({"metrics": {"output_rows": 98}}))
    monkeypatch.setattr("sys.argv", ["compare", str(left), str(right)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["row_relative_difference"] == .02
    assert result["left_statistics_scope"] == "rows_only"
    assert result["equality_required"] is False
