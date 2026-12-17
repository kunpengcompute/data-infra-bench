"""canonical_contract 契约原语单测（纯 stdlib，可本地运行）。

覆盖 T11–T15 的可验证部分：fingerprint 确定性/顺序无关、rollup、rel_path 解析、
字段映射、mirror 同源、schema 校验。
"""
from __future__ import annotations

import json

from runner import canonical_contract as cc


def _rows():
    return [
        {"sample_id": "b", "rel_path": "image/scale/files/b.jpg",
         "sha256": "b" * 64, "bytes": 200, "modality": "image", "file_path": "/x/b.jpg"},
        {"sample_id": "a", "rel_path": "image/scale/files/a.jpg",
         "sha256": "a" * 64, "bytes": 100, "modality": "image", "file_path": "/x/a.jpg"},
        {"sample_id": "c", "rel_path": "image/scale/files/c.jpg",
         "sha256": "c" * 64, "bytes": 300, "modality": "image", "file_path": "/x/c.jpg"},
    ]


# ---- T12 content_fingerprint ----

def test_fingerprint_is_64_hex():
    fp = cc.content_fingerprint(_rows())
    assert len(fp) == 64 and all(ch in "0123456789abcdef" for ch in fp)


def test_fingerprint_order_independent():
    rows = _rows()
    shuffled = [rows[2], rows[0], rows[1]]
    assert cc.content_fingerprint(rows) == cc.content_fingerprint(shuffled)


def test_fingerprint_changes_on_content_change():
    rows = _rows()
    base = cc.content_fingerprint(rows)
    rows2 = _rows()
    rows2[0]["sha256"] = "f" * 64  # 内容变
    assert cc.content_fingerprint(rows2) != base
    rows3 = _rows()
    rows3[0]["bytes"] = 999  # bytes 变
    assert cc.content_fingerprint(rows3) != base


def test_fingerprint_no_separator_collision():
    # sample_id="a", rel_path="b"  vs  sample_id="ab", rel_path=""  不应撞
    r1 = [{"sample_id": "a", "rel_path": "b", "sha256": "0" * 64, "bytes": 1}]
    r2 = [{"sample_id": "ab", "rel_path": "", "sha256": "0" * 64, "bytes": 1}]
    assert cc.content_fingerprint(r1) != cc.content_fingerprint(r2)


# ---- checksum_rollup ----

def test_rollup_order_and_path_independent():
    rows = _rows()
    shuffled = [rows[1], rows[2], rows[0]]
    assert cc.checksum_rollup(rows) == cc.checksum_rollup(shuffled)


# ---- T13 resolve_file_path ----

def test_resolve_file_path_joins_root_and_rel():
    p = cc.resolve_file_path("$VOLC_DE_BENCH_ROOT", "media/image/scale/files/x.jpg")
    assert p == "$VOLC_DE_BENCH_ROOT/media/image/scale/files/x.jpg"


def test_resolve_file_path_cross_machine_only_root_changes():
    rel = "media/audio/scale/files/y.wav"
    arm = cc.resolve_file_path("$VOLC_DE_BENCH_ROOT", rel)
    x86 = cc.resolve_file_path("/data/bench_root", rel)
    assert arm.endswith(rel) and x86.endswith(rel)
    assert arm != x86  # 仅根不同


# ---- T15 map_modality_keys ----

def test_map_modality_keys_video():
    out = cc.map_modality_keys({"file_path": "/x/v.mp4", "modality": "video"})
    assert out["video_path"] == "/x/v.mp4" and out["file_path"] == "/x/v.mp4"
    assert "audio_path" not in out and "image_path" not in out


def test_map_modality_keys_audio_image():
    a = cc.map_modality_keys({"file_path": "/x/a.wav"}, modality="audio")
    assert a["audio_path"] == "/x/a.wav"
    i = cc.map_modality_keys({"file_path": "/x/i.jpg", "modality": "image"})
    assert i["image_path"] == "/x/i.jpg"


def test_map_modality_keys_pdf_only_file_path():
    out = cc.map_modality_keys({"file_path": "/x/d.pdf", "modality": "pdf"})
    assert out["file_path"] == "/x/d.pdf"
    assert not any(k in out for k in ("video_path", "audio_path", "image_path"))


# ---- T14 mirror metadata ----

def test_mirror_metadata_roundtrip_same_source():
    rows = _rows()
    fp = cc.content_fingerprint(rows)
    rollup = cc.checksum_rollup(rows)
    meta = cc.build_mirror_metadata(
        source_lance_path="/x/image_scale.lance",
        dataset_fingerprint=fp,
        row_count=len(rows),
        rollup=rollup,
    )
    assert meta["row_count"] == 3 and meta["source_lance_path"] == "/x/image_scale.lance"
    assert "exported_at" in meta
    assert cc.mirror_is_same_source(meta, fp, len(rows), rollup) is True


def test_mirror_metadata_detects_drift():
    rows = _rows()
    fp = cc.content_fingerprint(rows)
    rollup = cc.checksum_rollup(rows)
    meta = cc.build_mirror_metadata(
        source_lance_path="/x/image_scale.lance",
        dataset_fingerprint=fp, row_count=len(rows), rollup=rollup,
    )
    # 行数漂移 / 指纹漂移 都应判不同源
    assert cc.mirror_is_same_source(meta, fp, len(rows) + 1, rollup) is False
    assert cc.mirror_is_same_source(meta, "0" * 64, len(rows), rollup) is False


# ---- T4 check_lance_mirror_parity ----

def test_parity_same_source_no_errors():
    rows = _rows()
    fp = cc.content_fingerprint(rows)
    rollup = cc.checksum_rollup(rows)
    sidecar = cc.build_mirror_metadata(
        source_lance_path="/x/i.lance", dataset_fingerprint=fp,
        row_count=len(rows), rollup=rollup,
    )
    # mirror 是同一行集合的派生（字段可为超集：加个 DJ 键也不影响）
    mirror = [dict(r, images=[r["file_path"]]) for r in rows]
    assert cc.check_lance_mirror_parity(rows, mirror, sidecar) == []
    # 顺序打乱仍同源
    assert cc.check_lance_mirror_parity(rows, list(reversed(mirror)), sidecar) == []


def test_parity_detects_row_count_and_id_drift():
    rows = _rows()
    errs = cc.check_lance_mirror_parity(rows, rows[:2])
    joined = " | ".join(errs)
    assert "row_count mismatch" in joined
    assert "sample_id set mismatch" in joined


def test_parity_detects_content_drift():
    rows = _rows()
    mirror = _rows()
    mirror[0]["sha256"] = "f" * 64  # 同 id 同数量，但内容变
    errs = cc.check_lance_mirror_parity(rows, mirror)
    joined = " | ".join(errs)
    assert "input_fingerprint mismatch" in joined
    assert "checksum_rollup mismatch" in joined


def test_parity_detects_sidecar_drift():
    rows = _rows()
    fp = cc.content_fingerprint(rows)
    rollup = cc.checksum_rollup(rows)
    stale = cc.build_mirror_metadata(
        source_lance_path="/x/i.lance", dataset_fingerprint="0" * 64,
        row_count=len(rows), rollup=rollup,
    )
    errs = cc.check_lance_mirror_parity(rows, rows, stale)
    assert any("sidecar not same-source" in e for e in errs)


# ---- T11 schema 校验 ----

def test_schema_file_is_valid_json_with_required():
    with open(cc.SCHEMA_PATH, encoding="utf-8") as f:
        schema = json.load(f)
    assert schema.get("required")
    assert "input_fingerprint" in schema["required"]
    assert "rel_path" in schema["required"]


def test_validate_row_passes_complete_row():
    row = {
        "sample_id": "a", "source_dataset": "laion", "modality": "image",
        "file_path": "/x/a.jpg", "rel_path": "image/a.jpg",
        "sha256": "a" * 64, "bytes": 100, "split": "all",
        "input_fingerprint": "d" * 64,
    }
    assert cc.validate_row(row) == []


def test_validate_row_flags_missing_and_bad_format():
    bad = {
        "sample_id": "a", "modality": "weird", "sha256": "nothex",
        "bytes": -1, "input_fingerprint": "short",
    }
    errs = cc.validate_row(bad)
    joined = " | ".join(errs)
    assert "missing required field" in joined
    assert "sha256 not 64-hex" in joined
    assert "bytes negative" in joined
    assert "input_fingerprint not 64-hex" in joined
    assert "unknown modality" in joined
