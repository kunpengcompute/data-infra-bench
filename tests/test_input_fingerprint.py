"""输入内容指纹 + file_manifest inline 指纹 + sidecar 构建器单测。

不需 daft；Lance 用 lance+pyarrow 现写现读（dev venv --system-site-packages 已装）。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from runner.input_fingerprint import content_fingerprint_generic
from runner.input_loader import resolve_task_input

_REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    import lance  # noqa: F401
    _HAS_LANCE = True
except Exception:  # pragma: no cover
    _HAS_LANCE = False


def test_fingerprint_deterministic_and_order_independent():
    a = [{"text": "hello", "id": 1}, {"text": "world", "id": 2}]
    b = [{"id": 2, "text": "world"}, {"id": 1, "text": "hello"}]  # 乱序 + key 乱序
    assert content_fingerprint_generic(a) == content_fingerprint_generic(b)
    assert len(content_fingerprint_generic(a)) == 64


def test_fingerprint_changes_on_content_change():
    a = [{"text": "hello"}]
    b = [{"text": "hell0"}]  # 一个字节差
    assert content_fingerprint_generic(a) != content_fingerprint_generic(b)


def test_fingerprint_empty_is_nonempty_constant():
    assert content_fingerprint_generic([]) == "0" * 64


def test_file_manifest_input_carries_fingerprint(tmp_path):
    # build_file_manifest_input 应把 manifest 内容指纹填入 resolved_input
    from runner.input_loader import build_file_manifest_input
    mf = tmp_path / "m.jsonl"
    rows = [{"file_path": "/a.jpg", "sample_id": "s0", "sha256": "aa", "bytes": 1},
            {"file_path": "/b.jpg", "sample_id": "s1", "sha256": "bb", "bytes": 2}]
    mf.write_text("\n".join(json.dumps(r) for r in rows))
    out = build_file_manifest_input({"manifest_path": str(mf), "field": "file_path"})
    assert out["kind"] == "file_manifest"
    assert out.get("input_fingerprint") == content_fingerprint_generic(rows)
    assert len(out["input_fingerprint"]) == 64


def test_file_manifest_fingerprint_stable_under_amplification(tmp_path):
    # N 放大不改逻辑数据集身份 → 指纹从唯一行算，放大前后一致
    from runner.input_loader import build_file_manifest_input
    mf = tmp_path / "m.jsonl"
    rows = [{"file_path": "/a.jpg", "sample_id": "s0"}, {"file_path": "/b.jpg", "sample_id": "s1"}]
    mf.write_text("\n".join(json.dumps(r) for r in rows))
    base = build_file_manifest_input({"manifest_path": str(mf), "field": "file_path"})
    amp = build_file_manifest_input({"manifest_path": str(mf), "field": "file_path"}, target_rows=100)
    assert amp["rows"] == 100 and base["rows"] == 2
    assert amp["input_fingerprint"] == base["input_fingerprint"]


def test_file_manifest_declared_rows_expands_but_never_truncates(tmp_path):
    """manifest task 的 rows 既能扩容，也不能把真实输入缩回旧 smoke 行数。"""
    from runner.input_loader import build_file_manifest_input

    small = tmp_path / "small.jsonl"
    small.write_text(
        '\n'.join(json.dumps({"file_path": f"/x/{i}.bin"}) for i in range(2)),
        encoding="utf-8",
    )
    expanded = build_file_manifest_input({"manifest_path": str(small), "rows": 7})
    assert expanded["rows"] == 7
    assert expanded["unique_rows"] == 2
    assert expanded["repeat_factor"] == 3.5
    assert expanded["target_rows"] == 7

    large = tmp_path / "large.jsonl"
    large.write_text(
        '\n'.join(json.dumps({"file_path": f"/x/{i}.bin"}) for i in range(5)),
        encoding="utf-8",
    )
    not_truncated = build_file_manifest_input({"manifest_path": str(large), "rows": 2})
    assert not_truncated["rows"] == 5
    assert not_truncated["unique_rows"] == 5
    assert not_truncated["repeat_factor"] == 1.0


def test_run_task_always_records_file_manifest_scale_provenance(monkeypatch):
    """即使未放大，结果也要可见真实唯一行数，避免把启动时间误读为规模无关。"""
    from runner import run_perf_suite as suite

    resolved = {
        "kind": "file_manifest",
        "rows": 50,
        "unique_rows": 2,
        "repeat_factor": 25.0,
        "target_rows": 50,
    }
    monkeypatch.setattr(suite, "resolve_task_input", lambda *_args, **_kwargs: resolved)
    monkeypatch.setattr(suite, "run_engine_daft_ray", lambda *_args, **_kwargs: {"input_rows": 50})

    result = suite.run_task({"pipeline": []}, "daft_ray")
    assert result["input_rows"] == 50
    assert result["unique_input_rows"] == 2
    assert result["repeat_factor"] == 25.0
    assert result["target_rows"] == 50


@pytest.mark.skipif(not _HAS_LANCE, reason="需要 lance")
def test_builder_writes_sidecar_for_lance(tmp_path):
    import lance
    import pyarrow as pa
    lp = tmp_path / "text.lance"
    lance.write_dataset(pa.table({"text": ["a", "b", "c"]}), str(lp), mode="overwrite")
    r = subprocess.run([sys.executable, "scripts/data/build_input_fingerprint_sidecar.py",
                        "--input", str(lp)], cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    sidecar = tmp_path / "text.mirror.meta.json"
    assert sidecar.is_file()
    meta = json.loads(sidecar.read_text())
    assert len(meta["dataset_fingerprint"]) == 64 and meta["row_count"] == 3
    # 幂等：不 --force 跳过
    r2 = subprocess.run([sys.executable, "scripts/data/build_input_fingerprint_sidecar.py",
                         "--input", str(lp)], cwd=_REPO_ROOT, capture_output=True, text=True)
    assert "跳过" in r2.stdout


def test_builder_writes_sidecar_for_jsonl(tmp_path):
    mf = tmp_path / "pdf_manifest.jsonl"
    mf.write_text('{"file_path":"/x.pdf","sha256":"aa"}\n{"file_path":"/y.pdf","sha256":"bb"}\n')
    r = subprocess.run([sys.executable, "scripts/data/build_input_fingerprint_sidecar.py",
                        "--input", str(mf)], cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    sidecar = tmp_path / "pdf_manifest.mirror.meta.json"
    assert sidecar.is_file()
    assert json.loads(sidecar.read_text())["row_count"] == 2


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
