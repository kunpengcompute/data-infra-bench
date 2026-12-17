from __future__ import annotations

import json

from scripts.pipelines.emit_run_manifest import (
    build_manifest,
    build_run_manifest_entry,
    derive_filter_counts,
    find_write_lance_sink,
    normalize_pipeline_id,
    parse_parent_link,
)


def _filter_task():
    return {"task_id": "pipeline_text_fineweb_full_min@v0", "pipeline": [
        {"dj_ops": "whitespace_normalization_mapper", "category": "mapper"},
        {"dj_ops": "text_length_filter", "category": "filter"},
        {"dj_ops": "write_lance", "category": "sink", "params": {"output_uri": "o.lance"}},
    ]}


def test_derive_filter_counts_from_real_rows():
    # filter-only pipeline：kept=output, dropped=input-output（真实测得，非伪造）
    kept, dropped = derive_filter_counts(_filter_task(), {"input_rows": 100000, "output_rows": 99898})
    assert kept == 99898 and dropped == 102


def test_derive_skips_when_no_filter():
    kept, dropped = derive_filter_counts(
        {"pipeline": [{"dj_ops": "m", "category": "mapper"}]}, {"input_rows": 100, "output_rows": 100})
    assert kept is None and dropped is None


def test_derive_skips_when_structural_present():
    # 含 explode/structural → 行数变化不纯来自 filter，不推导（避免误标）
    task = {"pipeline": [{"dj_ops": "f", "category": "filter"},
                         {"dj_ops": "explode_mapper", "category": "structural"}]}
    kept, dropped = derive_filter_counts(task, {"input_rows": 20, "output_rows": 64})
    assert kept is None and dropped is None


def test_filter_counts_auto_derived_in_entry():
    _, entry = build_run_manifest_entry(
        _filter_task(), result_doc={"status": "ok", "metrics": {"input_rows": 100000, "output_rows": 99898}})
    assert entry["filter_kept"] == 99898 and entry["filter_dropped"] == 102


def test_explicit_filter_counts_override_derivation():
    _, entry = build_run_manifest_entry(
        _filter_task(), result_doc={"status": "ok", "metrics": {"input_rows": 100000, "output_rows": 99898}},
        filter_kept=5, filter_dropped=7)
    assert entry["filter_kept"] == 5 and entry["filter_dropped"] == 7


def _task(task_id: str = "pipeline_text_vectorize_full_min@v0"):
    return {
        "task_id": task_id,
        "pipeline": [
            {"dj_ops": "whitespace_normalization_mapper", "category": "mapper"},
            {
                "dj_ops": "write_lance",
                "category": "sink",
                "params": {"output_uri": "fixtures/out.lance", "mode": "overwrite"},
            },
        ],
    }


def test_normalize_pipeline_id_from_versioned_task_id_and_path():
    assert normalize_pipeline_id("pipeline_text_vectorize_full_min@v0") == "pipeline_text_vectorize_full_min"
    assert normalize_pipeline_id("tasks/pipeline_pdf_full_min_v1.json") == "pipeline_pdf_full_min_v1"


def test_find_write_lance_sink_uses_last_sink():
    task = _task()
    task["pipeline"].append(
        {
            "dj_ops": "write_lance",
            "category": "sink",
            "params": {"output_uri": "fixtures/final.lance"},
        }
    )
    assert find_write_lance_sink(task) == "fixtures/final.lance"


def test_build_entry_from_task_sink_and_runner_result_facts_only():
    result = {
        "status": "ok",
        "metrics": {
            "output_rows": 32,
            "input_fingerprint": "fp-123",
            "checksum_rollup": "sha256-rollup",
        },
    }
    pid, entry = build_run_manifest_entry(_task(), result_doc=result)
    assert pid == "pipeline_text_vectorize_full_min"
    assert entry["status"] == "ok"
    assert entry["lance_outputs"] == {"main": "fixtures/out.lance"}
    assert entry["primary_output"] == "main"
    assert entry["output_rows"] == 32
    assert entry["fingerprints"] == {
        "input_fingerprint": "fp-123",
        "checksum_rollup": "sha256-rollup",
    }
    assert "filter_kept" not in entry
    assert "filter_dropped" not in entry


def test_manual_two_layer_outputs_and_parent_link_override_sink():
    link = parse_parent_link(
        "audio_segments.parent_id->media_objects:segments.parent_id->objects.id"
    )
    pid, entry = build_run_manifest_entry(
        {"task_id": "audio_asr_prep_canonical@v0", "pipeline": []},
        status="ok",
        lance_outputs={
            "objects": "fixtures/canonical/librispeech_audio.lance",
            "segments": "fixtures/derived/audio_segments.lance",
        },
        primary_output="segments",
        parent_links=[link],
        notes=["filter counts unavailable; leave absent"],
    )
    assert pid == "audio_asr_prep_canonical"
    assert entry["lance_outputs"]["objects"].endswith("librispeech_audio.lance")
    assert entry["primary_output"] == "segments"
    assert entry["parent_links"] == [
        {
            "name": "audio_segments.parent_id->media_objects",
            "child": "segments",
            "child_key": "parent_id",
            "parent": "objects",
            "parent_key": "id",
        }
    ]
    assert "filter_kept" not in entry
    assert entry["notes"] == ["filter counts unavailable; leave absent"]


def test_explicit_filter_counts_are_preserved_when_provided():
    _, entry = build_run_manifest_entry(
        _task("pipeline_text_fineweb_full_min@v0"),
        status="ok",
        filter_kept=99898,
        filter_dropped=102,
    )
    assert entry["filter_kept"] == 99898
    assert entry["filter_dropped"] == 102


def test_build_manifest_from_task_file(tmp_path):
    task_path = tmp_path / "pipeline_text_vectorize_full_min.json"
    task_path.write_text(json.dumps(_task()), encoding="utf-8")
    result_path = tmp_path / "result.json"
    result_doc = {"status": "ok", "metrics": {"output_rows": 8}}
    result_path.write_text(json.dumps(result_doc), encoding="utf-8")

    manifest = build_manifest([task_path], result_doc=result_doc)

    assert sorted(manifest) == ["pipeline_text_vectorize_full_min"]
    assert manifest["pipeline_text_vectorize_full_min"]["output_rows"] == 8
    assert manifest["pipeline_text_vectorize_full_min"]["lance_outputs"]["main"] == "fixtures/out.lance"


def test_dj_result_without_own_output_is_not_given_the_task_sink():
    """DJ 从不执行 write_lance：任务固定 sink 路径上的文件不是它写的，不能归给它。"""
    result = {"status": "ok", "engine_id": "datajuicer_native",
              "metrics": {"output_rows": 5, "sink_ops_skipped": ["write_lance"]}}
    _, entry = build_run_manifest_entry(_task(), result_doc=result)
    assert "lance_outputs" not in entry
    assert any("not written by this run" in n for n in entry["notes"])


def test_daft_fair_run_that_skipped_the_sink_is_not_given_it():
    result = {"status": "ok", "engine_id": "daft_ray",
              "metrics": {"output_rows": 5, "api_timings": {"lance": {"write_policy": "skipped_for_fair_e2e"}}}}
    _, entry = build_run_manifest_entry(_task(), result_doc=result)
    assert "lance_outputs" not in entry


def test_run_outputs_override_task_sink_and_carry_versions():
    result = {"status": "ok", "engine_id": "datajuicer_native",
              "metrics": {"output_rows": 5, "run_outputs": {
                  "main": {"path": "/runs/dj_x/run_output_main.lance", "version": 1, "rows": 5}}}}
    _, entry = build_run_manifest_entry(_task(), result_doc=result)
    assert entry["lance_outputs"] == {"main": "/runs/dj_x/run_output_main.lance"}
    assert entry["lance_output_versions"] == {"main": 1}
