"""build_media_lance 纯行组装单测（纯 stdlib + 临时文件，可本地运行）。

只验证不依赖 daft/lance/pyarrow 的部分：文件发现、canonical 行组装、指纹盖章、
mirror 行 shape、以及 rollup 与现有 file_manifest 口径逐字节一致（防 T4 假阴性）。
Lance/JSONL 写盘（write_canonical_lance）是 I/O 边界，不在此验证。
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

from runner import canonical_contract as cc
from scripts.data import build_media_lance as bml

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_runs_as_script_not_just_import():
    """脚本方式运行（python scripts/data/build_media_lance.py）必须能导入 runner/。

    回归 parents[1]→parents[2] 的 sys.path bug：pytest 从 repo 根跑时 repo 根已在
    path 上，import 方式掩盖了该 bug，只有真正以脚本运行才暴露。--help 触发所有
    顶层 import（runner + scripts.data.build_file_manifest_dataset）而不需要 daft。
    """
    r = subprocess.run(
        [sys.executable, "scripts/data/build_media_lance.py", "--help"],
        cwd=_REPO_ROOT, capture_output=True, text=True,
    )
    assert r.returncode == 0, f"script import failed:\n{r.stderr}"
    assert "build_media_lance" in (r.stdout + r.stderr).lower() or "usage" in r.stdout.lower()


def _make_tree(root, kind="image"):
    """在 root 下造 canonical fixture 结构：<root>/<source>/<kind>/files/*.<ext>"""
    ext = {"image": "jpg", "audio": "wav", "video": "mp4"}[kind]
    d = root / "laion_subset" / kind / "files"
    d.mkdir(parents=True)
    paths = []
    for i, payload in enumerate([b"aaa", b"bbbb", b"cc"]):
        p = d / f"s{i}.{ext}"
        p.write_bytes(payload)
        paths.append(p)
    return paths


# ---- discover_files ----

def test_discover_files_sorted_and_filtered(tmp_path):
    paths = _make_tree(tmp_path, "image")
    # 派生产物应被跳过
    (paths[0].parent / ".dj_derived").mkdir()
    (paths[0].parent / ".dj_derived" / "x.jpg").write_bytes(b"z")
    found = bml.discover_files(tmp_path, "image")
    assert found == sorted(found)
    assert len(found) == 3
    assert all(".dj_derived" not in p.parts for p in found)


# ---- assemble_canonical_rows ----

def test_assemble_rows_schema_fields_and_relpath(tmp_path):
    files = _make_tree(tmp_path, "audio")
    rows = bml.assemble_canonical_rows(
        files, kind="audio", fixture_root=tmp_path,
        source_dataset="laion_subset", split="all",
    )
    assert len(rows) == 3
    r0 = rows[0]
    # rel_path 相对 fixture_root，不含盘符/绝对前缀
    assert r0["rel_path"] == "laion_subset/audio/files/s0.wav"
    assert r0["file_path"].endswith("laion_subset/audio/files/s0.wav")
    assert r0["modality"] == "audio"
    assert r0["source_dataset"] == "laion_subset"
    assert r0["sample_id"] == "laion_subset_audio_00000000"
    assert r0["bytes"] == 3  # b"aaa"
    assert len(r0["sha256"]) == 64


def test_relpath_cross_machine_stable(tmp_path):
    """同一 rel_path 在不同 fixture_root 下不变（跨机只换 root，T13）。"""
    files = _make_tree(tmp_path, "image")
    rows = bml.assemble_canonical_rows(
        files, kind="image", fixture_root=tmp_path, source_dataset="laion_subset",
    )
    rels = {r["rel_path"] for r in rows}
    # rel_path 只由 source/kind/files 结构决定，与 tmp_path 绝对前缀无关
    assert rels == {
        "laion_subset/image/files/s0.jpg",
        "laion_subset/image/files/s1.jpg",
        "laion_subset/image/files/s2.jpg",
    }


# ---- stamp_input_fingerprint ----

def test_stamp_fingerprint_uniform_and_valid(tmp_path):
    files = _make_tree(tmp_path, "video")
    rows = bml.assemble_canonical_rows(
        files, kind="video", fixture_root=tmp_path, source_dataset="laion_subset",
    )
    fp = bml.stamp_input_fingerprint(rows)
    # 每行盖同一指纹
    assert all(r["input_fingerprint"] == fp for r in rows)
    assert len(fp) == 64
    # 盖章后每行满足 schema 必填 + 格式
    for r in rows:
        assert cc.validate_row(r) == []


# ---- build_mirror_rows ----

def test_mirror_rows_superset_with_mm_key(tmp_path):
    files = _make_tree(tmp_path, "video")
    rows = bml.assemble_canonical_rows(
        files, kind="video", fixture_root=tmp_path, source_dataset="laion_subset",
    )
    bml.stamp_input_fingerprint(rows)
    mirror = bml.build_mirror_rows(rows, "video")
    m0 = mirror[0]
    # DJ 消费的多模态键
    assert m0["videos"] == [m0["file_path"]]
    assert m0["source_file"] == [m0["file_path"]]
    assert m0["text"] == ""
    # canonical 全字段保留（同源可追溯）
    for k in ("sample_id", "rel_path", "sha256", "bytes", "input_fingerprint"):
        assert m0[k] == rows[0][k]


# ---- rows_from_manifest（promote 现有 manifest，构造上同源）----

def test_rows_from_manifest_reuses_sha_and_rollup_matches_manifest():
    # 模拟 build_file_manifest_dataset.py 产出的 manifest 行
    manifest = [
        {"sample_id": "image_00000000", "file_path": "/de/fixtures/media/image/files/a.jpg",
         "basename": "a.jpg", "bytes": 100, "sha256": "a" * 64, "images": ["/de/.../a.jpg"], "text": ""},
        {"sample_id": "image_00000001", "file_path": "/de/fixtures/media/image/files/b.jpg",
         "basename": "b.jpg", "bytes": 200, "sha256": "b" * 64, "images": ["/de/.../b.jpg"], "text": ""},
    ]
    rows = bml.rows_from_manifest(
        manifest, kind="image", fixture_root="/de", source_dataset="laion_subset",
    )
    assert len(rows) == 2
    # 复用 manifest 的 sha256/bytes，不重新哈希
    assert rows[0]["sha256"] == "a" * 64 and rows[0]["bytes"] == 100
    assert rows[0]["rel_path"] == "fixtures/media/image/files/a.jpg"
    # 与 check_media_parity/manifest 的 rollup 逐字节一致（构造上同源的关键保证）
    expect = hashlib.sha256()
    for s in sorted(m["sha256"] for m in manifest):
        expect.update(s.encode())
    assert cc.checksum_rollup(rows) == expect.hexdigest()
    # 盖章后 schema 通过
    bml.stamp_input_fingerprint(rows)
    assert all(cc.validate_row(r) == [] for r in rows)


def test_attach_blob_bytes_reads_file_into_column(tmp_path):
    # C1：attach_blob_bytes 把 file_path 字节读进 image_bytes 列
    p = tmp_path / "x.jpg"
    p.write_bytes(b"img-payload-123")
    rows = [{"file_path": str(p), "sha256": "a" * 64, "bytes": 15}]
    out = bml.attach_blob_bytes(rows)
    assert out[0]["image_bytes"] == b"img-payload-123"


def test_mirror_rows_exclude_blob_keep_path(tmp_path):
    # C1：blob 不进 JSONL mirror（DJ 按路径读），mm_key 路径仍在
    rows = [{"sample_id": "s0", "file_path": "/x/a.jpg", "rel_path": "a.jpg",
             "sha256": "a" * 64, "bytes": 10, "image_bytes": b"BYTES"}]
    mirror = bml.build_mirror_rows(rows, "image")
    assert "image_bytes" not in mirror[0]
    assert mirror[0]["images"] == ["/x/a.jpg"]


def test_rows_from_manifest_skips_rows_without_file_path():
    manifest = [
        {"file_path": "/de/x.jpg", "sha256": "c" * 64, "bytes": 1},
        {"sha256": "d" * 64, "bytes": 2},  # 无 file_path → 跳过
    ]
    rows = bml.rows_from_manifest(
        manifest, kind="image", fixture_root="/de", source_dataset="s",
    )
    assert len(rows) == 1


# ---- rollup 口径与现有 file_manifest 一致（防 T4 假阴性）----

def test_rollup_matches_file_manifest_convention(tmp_path):
    files = _make_tree(tmp_path, "image")
    rows = bml.assemble_canonical_rows(
        files, kind="image", fixture_root=tmp_path, source_dataset="laion_subset",
    )
    # 复刻 build_file_manifest_dataset.py / check_media_parity.py 的 rollup 口径：
    # sha256(concat sorted shas)，无分隔符
    expect = hashlib.sha256()
    for s in sorted(r["sha256"] for r in rows):
        expect.update(s.encode())
    assert cc.checksum_rollup(rows) == expect.hexdigest()
