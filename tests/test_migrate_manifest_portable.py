"""manifest 绝对→相对迁移工具单测(默认 dry-run 不就地改;设计裁定 2026-08-05 裁定)。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_spec = importlib.util.spec_from_file_location(
    "migrate_manifest_to_portable", _REPO / "scripts" / "data" / "migrate_manifest_to_portable.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def test_classify_all_branches(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    assert M._classify(str(tmp_path / "raw" / "x.jpg")) == ("converted", "raw/x.jpg")   # 根内绝对→相对
    assert M._classify("/elsewhere/y.jpg") == ("skipped_outside_root", "/elsewhere/y.jpg")
    assert M._classify("https://h/z.jpg") == ("skipped_uri", "https://h/z.jpg")
    assert M._classify("s3://b/z.jpg") == ("skipped_uri", "s3://b/z.jpg")
    assert M._classify("") == ("skipped_empty", "")
    assert M._classify("raw/already.jpg") == ("unchanged", "raw/already.jpg")


def _write_manifest(tmp_path, rows):
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_dry_run_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "x.jpg").write_bytes(b"jpg")
    m = _write_manifest(tmp_path, [{"file_path": str(tmp_path / "raw" / "x.jpg")}])
    res = M.migrate_one(m, "file_path", out_dir=None)          # dry-run
    assert res["counts"]["converted"] == 1 and res["counts"]["missing"] == 0
    assert res["written"] is None                             # 不写
    assert res["fingerprint_changed"] is True                 # 绝对→相对,指纹变


def test_out_dir_produces_portable_and_reversible(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "x.jpg").write_bytes(b"jpg")
    rows = [{"file_path": str(tmp_path / "raw" / "x.jpg")},   # 根内绝对 → 转
            {"file_path": "/outside/a.jpg"},                  # 根外 → skipped
            {"file_path": "https://h/b.jpg"},                 # URI → skipped
            {"file_path": "raw/x.jpg"}]                       # 已相对 → unchanged(存在)
    m = _write_manifest(tmp_path, rows)
    out = tmp_path / "portable"
    res = M.migrate_one(m, "file_path", out_dir=out)
    c = res["counts"]
    assert c["converted"] == 1 and c["skipped"] == 2 and c["unchanged"] == 1
    written = [json.loads(l) for l in (out / "m.jsonl").read_text().splitlines() if l.strip()]
    assert written[0]["file_path"] == "raw/x.jpg"             # 转成相对
    assert written[1]["file_path"] == "/outside/a.jpg"        # 根外保留
    assert written[2]["file_path"] == "https://h/b.jpg"       # URI 保留
    # 转换后可由 loader 解析且文件存在
    from paths import resolve_data_path
    assert resolve_data_path(written[0]["file_path"]).exists()


def test_missing_file_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    # 根内绝对但文件不存在 → 转相对但 missing(本机缺该文件)
    m = _write_manifest(tmp_path, [{"file_path": str(tmp_path / "raw" / "ghost.jpg")}])
    res = M.migrate_one(m, "file_path", out_dir=None)
    assert res["counts"]["converted"] == 1 and res["counts"]["missing"] == 1


def test_non_file_manifest_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    m = _write_manifest(tmp_path, [{"text": "no file_path here"}])
    res = M.migrate_one(m, "file_path", out_dir=None)
    assert res["is_file_manifest"] is False
