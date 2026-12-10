import json
from pathlib import Path

import pytest

from ops.text_alignment_candidate import check_params, make_dj_chunker, make_dj_mapper, text_dep_versions


def test_unknown_chunk_size_rejected_instead_of_silently_ignored():
    with pytest.raises(ValueError, match="chunk_size"):
        check_params("text_chunk_mapper", {"chunk_size": 256})


def test_candidate_does_not_replace_legacy_whitespace_or_chunk():
    from registry import resolve_mapper_fn
    from ops.text_ops import MAPPER_REGISTRY
    from ops.datajuicer_cpu_text_ops import dj_sentence_split

    assert resolve_mapper_fn("whitespace_normalization_mapper")("a\nb") == "a b"
    assert MAPPER_REGISTRY["text_chunk_mapper"] is dj_sentence_split


def test_dj_whitespace_preserves_internal_newlines():
    fn = make_dj_mapper("whitespace_normalization_mapper")
    assert fn(" a\n\tb ") == "a\n b"


def test_real_dj_chunk_expansion_and_native_switch_match():
    from runner.text_alignment_candidate import candidate_frame

    rows = [{"source_doc_id": "a", "text": "aa\nbb\ncc"},
            {"source_doc_id": "b", "text": "aa\nbb\ncc"},
            {"source_doc_id": "empty", "text": ""}]
    pipeline = [{"dj_ops": "whitespace_normalization_mapper"},
                {"dj_ops": "document_deduplicator"},
                {"dj_ops": "text_chunk_mapper", "params": {"max_len": 4, "overlap_len": 0}}]
    expected = [{"source_doc_id": "a", **chunk} for chunk in make_dj_chunker(pipeline[-1]["params"])(rows[0]["text"])]
    assert len(expected) > 1
    expected += [{"source_doc_id": "empty", **chunk}
                 for chunk in make_dj_chunker(pipeline[-1]["params"])("")]
    outputs = []
    for native in (False, True):
        frame, routes = candidate_frame(rows, pipeline, native_expressions=native)
        outputs.append(frame.to_pylist())
        assert routes[0]["implementation"] == ("dj_equivalent_native_expression" if native else "dj_object_udf")
    assert outputs[0] == outputs[1] == expected


def test_existing_text_tasks_are_not_upgraded_by_candidate():
    root = Path(__file__).resolve().parents[1]
    task = json.loads((root / "tasks/pipeline_text_fineweb_minhash_lsh_v1.json").read_text())
    assert task["task_id"].endswith("@v1")
    params = next(s["params"] for s in task["pipeline"] if s["dj_ops"] == "document_minhash_deduplicator")
    assert (params["num_permutations"], params["num_bands"]) == (64, 8)


@pytest.mark.parametrize("op,text", [("clean_email_mapper", "email a@example.com\n\u4e2d\u6587"),
                                    ("punctuation_normalization_mapper", "\u2014\u3002\uff01\u2018a\u2019")])
def test_candidate_native_expression_matches_actual_dj_for_registered_replacements(op, text):
    from runner.text_alignment_candidate import candidate_frame

    rows = [{"source_doc_id": "a", "text": text}]
    pipeline = [{"dj_ops": op}]
    udf, _ = candidate_frame(rows, pipeline)
    native, _ = candidate_frame(rows, pipeline, native_expressions=True)
    assert native.to_pylist() == udf.to_pylist()
    assert native.to_pylist()[0]["text"] == make_dj_mapper(op)(text)


def test_candidate_dependency_mismatch_is_loud_without_changing_baseline(monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "wrong-version")
    with pytest.raises(RuntimeError, match="selectolax==0.4.10"):
        text_dep_versions(["clean_html_mapper"])


def test_candidate_cli_writes_real_lance_and_refuses_overwrite(tmp_path):
    import subprocess
    import sys
    import lance

    task = tmp_path / "task.json"
    task.write_text(json.dumps({"task_id": "alignment_probe@v1", "candidate_kind": "dj_clean_dedup_chunk",
                                "pipeline": [{"dj_ops": "whitespace_normalization_mapper"},
                                             {"dj_ops": "text_chunk_mapper", "params": {"max_len": 4}}]}))
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"source_doc_id": "a", "text": "aa\nbb\ncc"}) + "\n")
    out = tmp_path / "candidate.lance"
    command = [sys.executable, "-m", "runner.text_alignment_candidate", "--task", str(task),
               "--input", str(source), "--out", str(out), "--executor", "local"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    actual = lance.dataset(str(out)).to_table().to_pylist()
    expected = [{"source_doc_id": "a", **r} for r in make_dj_chunker({"max_len": 4})("aa\nbb\ncc")]
    assert actual == expected
    meta = json.loads(out.with_suffix(".metrics.json").read_text())
    assert meta["output_chunks"] == len(expected) and meta["formal"] is False
    duplicate = subprocess.run(command, capture_output=True, text=True)
    assert duplicate.returncode != 0 and "FileExistsError" in duplicate.stderr
