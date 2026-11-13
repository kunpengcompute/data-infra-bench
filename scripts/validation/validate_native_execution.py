"""Real 2-CPU Ray check for projected outputs, operator selection and propagation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    import daft
    from daft import col
    import lance
    import pyarrow as pa
    import ray
    from runner.pipeline_builder import run_daft_text_pipeline
    from runner.output_observation import compare_observations
    from runner.ray_profile import ray_init_args

    temporary_ray_dir = tempfile.mkdtemp(prefix="native-review-", dir="/tmp")
    init_args = ray_init_args(2)
    init_args.update(object_store_memory=256*1024**2, _memory=1024**3, _temp_dir=temporary_ray_dir)
    init_args.setdefault("runtime_env", {}).setdefault("env_vars", {}).update(
        PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="2")
    ray.init(address="local", include_dashboard=False, **init_args)
    daft.set_runner_ray()
    profile = {"use_ray": True, "ray_num_cpus": 2, "materialize_policy": "end",
               "output_sample_limit": 8}
    # Reuse the explicitly started real Ray/Daft runner for the serial cases.
    # Daft 0.7.2 refuses setting a runner twice in one process. Only its repeated
    # initializer is suppressed; query execution, UDFs and Ray are not mocked.
    import runner.pipeline_builder as builder
    def run_daft_text_pipeline(*args, **kwargs):
        with patch.object(builder, "init_daft_runner", return_value=("daft_ray", 0.0)):
            return builder.run_daft_text_pipeline(*args, **kwargs)
    results = {"functional_only": True, "runner": "ray", "ray_cpus": 2}
    try:
        old_marker = out/"count-only-calls.txt"
        @daft.func(return_dtype=daft.DataType.string())
        def traced(value: str) -> str:
            with old_marker.open("a") as f:
                f.write("called\n")
            return value+"_decoded"
        old = daft.from_pydict({"text": ["one", "two"]}).with_column("text", traced(col("text")))
        count = old.count_rows()
        calls = len(old_marker.read_text().splitlines()) if old_marker.exists() else 0
        results["old_count_only"] = {"rows": count, "mapper_calls": calls, "pruning_reproduced": calls == 0}

        marker = out/"new-mapper-calls.txt"
        def mapper(value):
            with marker.open("a") as f:
                f.write("called\n")
            return value+"_decoded"
        with patch("runner.pipeline_builder.resolve_mapper_fn", return_value=mapper):
            result = run_daft_text_pipeline(
                {"kind": "synthetic_text", "field": "text", "data": ["one", "two"], "rows": 2},
                [{"dj_ops": "whitespace_normalization_mapper"}], cluster_profile=profile)
        assert result["output_rows"] == 2
        assert len(marker.read_text().splitlines()) == 2
        assert {next(iter(r.values())) for r in result["output_observation"]["samples"]} == {"one_decoded", "two_decoded"}
        results["new_projected_output"] = result

        data = {"kind": "synthetic_text", "field": "text", "data": ["x@y.com\nhello", "plain text"], "rows": 2}
        chain = [{"dj_ops": "clean_email_mapper"}, {"dj_ops": "whitespace_normalization_mapper"}]
        for mode in ("native", "udf"):
            results["text_"+mode] = run_daft_text_pipeline(data, chain,
                                      cluster_profile={**profile, "operator_mode": mode, "official_text_ops": True})
        assert all(r["implementation"] == "dj_equivalent_native_expression"
                   for r in results["text_native"]["operator_execution"])
        assert all(r["implementation"] == "python_udf" for r in results["text_udf"]["operator_execution"])
        results["text_comparison"] = compare_observations(results["text_native"]["output_observation"],
                                                           results["text_udf"]["output_observation"])

        image_uri = str(out/"image-metadata.lance")
        lance.write_dataset(pa.table({"path": ["metadata-only-a", "metadata-only-b"], "bytes": [10, 100]}), image_uri)
        results["image_size"] = run_daft_text_pipeline(
            {"kind": "lance", "field": "path", "lance_path": image_uri, "rows": 2},
            [{"dj_ops": "image_size_filter", "params": {"min_size": 20, "max_size": 200}}],
            cluster_profile={**profile, "operator_mode": "native", "official_media_ops": True})
        assert results["image_size"]["output_rows"] == 1
        assert results["image_size"]["operator_execution"][0]["implementation"] == "native_metadata_size_filter"

        texts = [" ".join("alpha"+str(i) for i in range(20))]*2 + [" ".join("beta"+str(i) for i in range(20))]
        uri = str(out/"minhash-input.lance")
        lance.write_dataset(pa.table({"text": texts, "source_doc_id": [0, 1, 2]}), uri)
        os.environ.pop("VOLC_DEDUP_NATIVE_PROPAGATION", None)
        results["minhash"] = run_daft_text_pipeline(
            {"kind": "lance", "field": "text", "id_field": "source_doc_id", "lance_path": uri, "rows": 3},
            [{"dj_ops": "document_minhash_deduplicator", "params": {"window_size": 5,
              "num_permutations": 64, "num_bands": 8, "num_rows_per_band": 8}}], cluster_profile=profile)
        barrier = results["minhash"]["eager_barriers"][0]
        assert barrier["propagation_backend"] == "current_runner"
        assert results["minhash"]["runner_backend"] == "daft_ray"
        assert results["minhash"]["output_rows"] == 2
        assert ray.is_initialized()
        results["ok"] = True
    except Exception as exc:
        results.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        (out/"verification.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
        ray.shutdown()


if __name__ == "__main__":
    main()
