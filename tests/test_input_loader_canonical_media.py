from __future__ import annotations

import json

import pytest

from runner.input_loader import resolve_task_input


@pytest.mark.parametrize(
    ("modality", "source", "expected_key"),
    [
        ("image", "laion_subset", "image_path"),
        ("audio", "librispeech", "audio_path"),
        ("video", "msrvtt", "video_path"),
    ],
)
def test_resolve_canonical_media_lance_metadata(tmp_path, monkeypatch, modality, source, expected_key):
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    canon = tmp_path / "fixtures" / "canonical"
    base = f"{source}_{modality}"
    lance_dir = canon / f"{base}.lance"
    lance_dir.mkdir(parents=True)
    mirror = canon / f"{base}.mirror.jsonl"
    mirror.write_text("{}\n", encoding="utf-8")
    meta = canon / f"{base}.mirror.meta.json"
    meta.write_text(
        json.dumps({
            "source_lance_path": str(lance_dir),
            "dataset_fingerprint": "a" * 64,
            "row_count": 1,
            "checksum_rollup": "b" * 64,
        }),
        encoding="utf-8",
    )

    task = {
        "input": {
            "kind": "lance",
            "modality": modality,
            "field": "file_path",
            "path": f"fixtures/canonical/{base}.lance",
        }
    }
    ri = resolve_task_input(task)

    assert ri["kind"] == "lance"
    assert ri["modality"] == modality
    assert ri["field"] == "file_path"
    assert ri["jsonl_path"] == mirror
    assert ri["input_fingerprint"] == "a" * 64
    assert ri["checksum_rollup"] == "b" * 64
    assert ri["path_keys"] == ["file_path", expected_key]
