"""Fixed input contract for the seven active pipelines (configs/pipelines/primary7_datasets.json).

Locks: kept/excluded members per extension, idempotent extraction, upstream-name sample IDs that do not
renumber when shards are added, the Common Voice subset dedupe rule, PDF shard/key IDs, streamed text
ordinals, and that the contract, the task versions and the seven-pipeline inventory agree.
"""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from runner import primary7_datasets as p7

REPO = Path(__file__).resolve().parents[1]


def _tar(path: Path, members: dict[str, bytes], gz: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz" if gz else "w") as t:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


def test_contract_tasks_and_inventory_agree():
    contract = p7.load_contract()
    inventory = {r["id"]: r for r in json.loads((REPO / "configs/pipelines/primary_review.json").read_text())["pipelines"]}
    assert set(contract["datasets"]) == set(inventory)
    for name, spec in contract["datasets"].items():
        if spec.get("unchanged"):
            continue
        assert inventory[name]["task"] == spec["task"]
        task = json.loads((REPO / spec["task"]).read_text())
        out = spec["output"]
        if name == "text":
            assert task["input"]["jsonl_mirror"] == out["jsonl_mirror"] and task["input"]["mirror_meta"] == out["mirror_meta"]
        if name == "pdf":
            assert task["deep_entry"]["manifest"] == out["manifest"] == task["input"]["manifest_path"]
        else:
            assert task["input"]["kind"] == "lance" and task["input"]["path"] == out["lance"]
        if name in ("image", "audio", "video"):
            base = out["lance"][: -len(".lance")]
            assert task["input"]["jsonl_mirror"] == base + ".mirror.jsonl"
            assert task["input"]["mirror_meta"] == base + ".mirror.meta.json"
        assert (REPO / inventory[name]["entry"]).is_file()


def test_url_ranges_keep_zero_padding():
    assert p7.expand_url_files(["webvision_train_{00..02}.tar", "x.txt"]) == [
        "webvision_train_00.tar", "webvision_train_01.tar", "webvision_train_02.tar", "x.txt"]
    spec = p7.spec_for("image")
    assert len(p7.expand_url_files(spec["source"]["files"])) == 33


def test_image_extraction_counts_excluded_and_is_idempotent(tmp_path):
    spec = p7.spec_for("image")
    archive = tmp_path / spec["raw_dir"] / "webvision_train_00.tar"
    _tar(archive, {"google_images_resized/q1/a.jpg": b"a", "google_images_resized/q1/b.gif": b"g",
                   "google_images_resized/q2/c.PNG": b"c", "readme.txt": b"r"})
    stats = p7.extract_archive(spec, tmp_path, archive)
    assert (stats["members"], stats["kept"]) == (4, 2)
    assert stats["excluded_by_ext"] == {".gif": 1} and stats["other_ext"] == {".txt": 1}
    assert p7.extract_archive(spec, tmp_path, archive) == stats        # marker reused
    entries, found = p7.discover(spec, tmp_path)
    assert [e["sample_id"] for e in entries] == ["webvision2:google_images_resized/q1/a",
                                                  "webvision2:google_images_resized/q2/c"]
    assert found == {"files_found": 2, "duplicates_dropped": 0}


def test_unsafe_member_paths_are_rejected(tmp_path):
    spec = p7.spec_for("video")
    archive = tmp_path / spec["raw_dir"] / "pixabay_v2_tar" / "folder_01.tar.gz"
    _tar(archive, {"../escape.mp4": b"x"}, gz=True)
    with pytest.raises(ValueError, match="unsafe"):
        p7.extract_archive(spec, tmp_path, archive)


def test_sample_ids_do_not_renumber_when_shards_are_added(tmp_path):
    spec = p7.spec_for("video")
    raw = tmp_path / spec["raw_dir"] / "pixabay_v2_tar"
    _tar(raw / "folder_02.tar.gz", {"folder_02/m.mp4": b"m"}, gz=True)
    for a in p7.list_archives(spec, tmp_path):
        p7.extract_archive(spec, tmp_path, a)
    before = {e["sample_id"] for e in p7.discover(spec, tmp_path)[0]}
    _tar(raw / "folder_01.tar.gz", {"folder_01/a.mp4": b"a"}, gz=True)
    for a in p7.list_archives(spec, tmp_path):
        p7.extract_archive(spec, tmp_path, a)
    after = {e["sample_id"] for e in p7.discover(spec, tmp_path)[0]}
    assert before < after and "open_sora_plan_pixabay:folder_02/m" in before


def test_common_voice_layout_split_and_subset_dedupe(tmp_path):
    spec = p7.spec_for("audio")
    raw = tmp_path / spec["raw_dir"] / "audio"
    _tar(raw / "ab/train/ab_train_0.tar", {"ab_train_0/common_voice_ab_1.mp3": b"1", "ab_train_0/common_voice_ab_2.mp3": b"2"})
    _tar(raw / "ab/validated/ab_validated_0.tar", {"ab_validated_0/common_voice_ab_1.mp3": b"1",
                                                   "ab_validated_0/common_voice_ab_3.mp3": b"3"})
    _tar(tmp_path / spec["raw_dir"] / "audio" / "af.tar", {"stray.mp3": b"s"})   # top-level stray tar is not in archive_glob
    archives = p7.list_archives(spec, tmp_path)
    assert [a.name for a in archives] == ["ab_train_0.tar", "ab_validated_0.tar"]
    for a in archives:
        p7.extract_archive(spec, tmp_path, a)
    entries, found = p7.discover(spec, tmp_path)
    by_id = {e["sample_id"]: e["split"] for e in entries}
    assert by_id == {"common_voice_22_0:common_voice_ab_1": "ab/train", "common_voice_22_0:common_voice_ab_2": "ab/train",
                     "common_voice_22_0:common_voice_ab_3": "ab/validated"}
    assert found["duplicates_dropped"] == 1


def test_pdf_shard_key_ids_manifest_and_check(tmp_path, monkeypatch):
    spec = p7.spec_for("pdf")
    raw = tmp_path / spec["raw_dir"]
    _tar(raw / "pdfa-eng-train-0000.tar", {"100.pdf": b"%PDF-a", "100.json": b"{}", "101.pdf": b"%PDF-b"})
    _tar(raw / "pdfa-eng-train-0001.tar", {"100.pdf": b"%PDF-c", "100.json": b"{}"})
    record = p7.build_files("pdf", root=tmp_path, workers=2)
    assert record["rows"] == 3 and record["excluded_by_ext"] == {".json": 2}
    rows = [json.loads(l) for l in (tmp_path / spec["output"]["manifest"]).read_text().splitlines()]
    assert [r["sample_id"] for r in rows] == ["pdfa-eng-train-0000/100", "pdfa-eng-train-0000/101", "pdfa-eng-train-0001/100"]
    assert all(r["source_id"] == r["sample_id"] and not r["file_path"].startswith("/") for r in rows)
    assert p7.check("pdf", root=tmp_path)["ok"]
    (tmp_path / spec["output"]["manifest"]).write_text(json.dumps(rows[0]) + "\n")
    assert not p7.check("pdf", root=tmp_path)["ok"]


def test_image_build_writes_canonical_lance_and_mirror(tmp_path):
    pytest.importorskip("lance")
    spec = p7.spec_for("image")
    _tar(tmp_path / spec["raw_dir"] / "webvision_train_00.tar", {"g/q1/a.jpg": b"a", "g/q1/b.jpg": b"b"})
    record = p7.build_files("image", root=tmp_path, workers=2)
    assert record["rows"] == 2 and record["input_fingerprint"]
    base = tmp_path / spec["output"]["lance"][: -len(".lance")]
    assert Path(f"{base}.mirror.jsonl").is_file() and Path(f"{base}.mirror.meta.json").is_file()
    import lance
    tbl = lance.dataset(str(tmp_path / spec["output"]["lance"])).to_table()
    assert {"sample_id", "file_path", "rel_path", "sha256", "bytes", "split", "input_fingerprint"} <= set(tbl.column_names)
    assert p7.check("image", root=tmp_path)["ok"]


def test_text_build_keeps_upstream_id_and_ordinals(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pytest.importorskip("lance")
    import pyarrow.parquet as pq
    spec = p7.spec_for("text")
    raw = tmp_path / spec["raw_dir"] / "sample/10BT"
    raw.mkdir(parents=True)
    pq.write_table(pa.table({"text": ["a b", "c d"], "id": ["<u1>", "<u2>"], "score": [1.0, 2.0]}), raw / "000_00000.parquet")
    pq.write_table(pa.table({"text": ["e f"], "id": ["<u3>"], "score": [3.0]}), raw / "001_00000.parquet")
    record = p7.build_text(root=tmp_path, batch_rows=1)
    import lance
    rows = lance.dataset(str(tmp_path / spec["output"]["lance"])).to_table().to_pylist()
    assert [(r["source_doc_id"], r["fineweb_id"]) for r in rows] == [(0, "<u1>"), (1, "<u2>"), (2, "<u3>")]
    assert record["rows"] == 3 and [s["rows_taken"] for s in record["shards"]] == [2, 1]
    manifest = json.loads((tmp_path / spec["output"]["manifest"]).read_text())
    assert manifest["id_field"] == "source_doc_id" and manifest["field"] == "text"
    from runner.input_fingerprint import content_fingerprint_generic
    mirror = [json.loads(l) for l in (tmp_path / spec["output"]["jsonl_mirror"]).read_text().splitlines()]
    meta = json.loads((tmp_path / spec["output"]["mirror_meta"]).read_text())
    assert mirror == rows and content_fingerprint_generic(rows) == meta["dataset_fingerprint"] == record["input_fingerprint"]
    assert p7.build_text(root=tmp_path, limit_rows=2)["rows"] == 2
    assert p7.check("text", root=tmp_path)["ok"]
    (tmp_path / spec["output"]["jsonl_mirror"]).write_text(json.dumps(mirror[0]) + "\n")
    assert not p7.check("text", root=tmp_path)["ok"]


def test_ads_and_vector_are_not_built_here(tmp_path):
    for name in ("ads", "vector"):
        with pytest.raises(ValueError, match="own entry"):
            p7.spec_for(name)


def test_launcher_pdf_manifest_comes_from_task(tmp_path):
    from runner.primary_launch import pdf_manifest_for
    assert pdf_manifest_for(REPO / "tasks/pipeline_pdf_full_min_v1.json") == "fixtures/primary7/pdfa_eng_pdf_manifest.jsonl"
    legacy = tmp_path / "legacy.json"
    legacy.write_text("{}")
    with pytest.raises(ValueError, match="declared manifest"):
        pdf_manifest_for(legacy)
    legacy.write_text(json.dumps({"input": {"manifest_path": "inputs/pdf.jsonl"}}))
    assert pdf_manifest_for(legacy) == "inputs/pdf.jsonl"


def test_vector_v1_builds_in_tier_b_and_searches_only_r1():
    cfg = json.loads((REPO / "configs/lance_vector_search.json").read_text())["tiers"]
    task = json.loads((REPO / "tasks/pipeline_lance_vector_search_v1.json").read_text())
    assert task["tiers"] == ["R1"] and task["build_tier"] == "B"
    assert (cfg["B"]["physical_cores"], cfg["B"]["memory_gib"]) == (16, 32)
    assert (cfg["R1"]["physical_cores"], cfg["R1"]["memory_gib"]) == (12, 6)


def test_selection_keeps_only_members_of_selected_archives(tmp_path):
    pytest.importorskip("lance")
    spec = p7.spec_for("image")
    raw = tmp_path / spec["raw_dir"]
    _tar(raw / "webvision_train_00.tar", {"g/q1/a.jpg": b"a", "g/q1/b.jpg": b"b"})
    _tar(raw / "webvision_train_01.tar", {"g/q2/c.jpg": b"c"})
    p7.build_files("image", root=tmp_path, workers=2)                  # both extracted into the shared directory
    record = p7.build_files("image", root=tmp_path, only=["webvision_train_01.tar"], workers=2)
    import lance
    ids = lance.dataset(str(tmp_path / spec["output"]["lance"])).to_table().column("sample_id").to_pylist()
    assert ids == ["webvision2:g/q2/c"] and record["only"] == ["webvision_train_01.tar"]


def test_per_split_limit_caps_each_locale(tmp_path):
    pytest.importorskip("lance")
    spec = p7.spec_for("audio")
    raw = tmp_path / spec["raw_dir"] / "audio"
    _tar(raw / "ab/dev/ab_dev_0.tar", {f"ab_dev_0/common_voice_ab_{i}.mp3": b"x%d" % i for i in range(5)})
    _tar(raw / "cy/dev/cy_dev_0.tar", {f"cy_dev_0/common_voice_cy_{i}.mp3": b"y%d" % i for i in range(2)})
    _tar(raw / "cy/train/cy_train_0.tar", {"cy_train_0/common_voice_cy_9.mp3": b"z"})
    record = p7.build_files("audio", root=tmp_path, only=["audio/*/dev/*_dev_0.tar"], per_split_limit=3, workers=2)
    import lance
    rows = lance.dataset(str(tmp_path / spec["output"]["lance"])).to_table(columns=["sample_id", "split"]).to_pylist()
    by_split = {}
    for r in rows:
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    assert by_split == {"ab/dev": 3, "cy/dev": 2} and record["per_split_limit"] == 3
    sel = p7.scale_selection(spec)
    assert sel["build"]["only"] == ["audio/*/dev/*_dev_0.tar"] and sel["build"]["per_split_limit"] > 0


def test_scale_estimates_cover_the_five_archive_datasets():
    contract = p7.load_contract()
    assert contract["scale_estimate_basis"]
    for name in ("text", "image", "audio", "video", "pdf"):
        sel = p7.scale_selection(p7.spec_for(name))
        assert sel["download"] and sel["build"] and sel["expected"] and sel["throughput"]


def test_webvision_same_image_with_two_extensions_keeps_the_first_by_path(tmp_path):
    """WebVision 里同一张图同时存成 .jpg 与 .png：按合同去重，保留排序在前者，不让建表失败。"""
    spec = p7.spec_for("image")
    assert spec.get("dedupe")
    base = tmp_path / spec["extract_dir"] / "google_images_resized/q0001"
    base.mkdir(parents=True)
    for name in ("a.jpg", "a.png", "b.jpg"):
        (base / name).write_bytes(name.encode())
    entries, found = p7.discover(spec, tmp_path)
    assert [e["path"].name for e in entries] == ["a.jpg", "b.jpg"] and found["duplicates_dropped"] == 1


def test_extracted_members_with_markers_build_the_same_input_without_the_archives(tmp_path):
    """Storage holding a colleague's processed data (extract_dir + markers, no tars) builds the same record."""
    pytest.importorskip("lance")
    import shutil
    cases = {
        "image": ({"webvision_train_00.tar": {"g/q1/a.jpg": b"a", "g/q1/b.jpg": b"b"},
                   "webvision_train_01.tar": {"g/q2/c.jpg": b"c"}}, ["webvision_train_01.tar"]),
        "audio": ({"audio/ab/dev/ab_dev_0.tar": {"ab_dev_0/common_voice_ab_1.mp3": b"1"},
                   "audio/cy/dev/cy_dev_0.tar": {"cy_dev_0/common_voice_cy_1.mp3": b"2"},
                   "audio/cy/train/cy_train_0.tar": {"cy_train_0/common_voice_cy_9.mp3": b"9"}}, ["audio/*/dev/*_dev_0.tar"]),
        "pdf": ({"pdfa-eng-train-0000.tar": {"100.pdf": b"%PDF-a"}, "pdfa-eng-train-0001.tar": {"100.pdf": b"%PDF-b"}},
                ["pdfa-eng-train-000[1].tar"]),
        "video": ({"pixabay_v2_tar/folder_01.tar.gz": {"folder_01/v1.mp4": b"v1"},
                   "pixabay_v2_tar/folder_02.tar.gz": {"folder_02/v2.mp4": b"v2"}}, ["pixabay_v2_tar/folder_02.tar.gz"]),
    }
    for name, (archives, only) in cases.items():
        spec = p7.spec_for(name)
        first, second = tmp_path / name / "a", tmp_path / name / "b"
        for rel, members in archives.items():
            _tar(first / spec["raw_dir"] / rel, members, gz=rel.endswith(".gz"))
        p7.build_files(name, root=first, workers=2)              # extract everything
        want = p7.build_files(name, root=first, only=only, workers=2)
        shutil.copytree(first / spec["extract_dir"], second / spec["extract_dir"])   # no tars on this side
        assert sorted(a.relative_to(second / spec["raw_dir"]).as_posix() for a in p7.list_archives(spec, second)) \
            == sorted(archives)
        got = p7.build_files(name, root=second, only=only, workers=2)
        assert (got["rows"], got["checksum_rollup"], got["archives"]) == (want["rows"], want["checksum_rollup"], want["archives"])
        assert got["archives_from_markers"] == len(got["archives"]) and want["archives_from_markers"] is None
        assert p7.check(name, root=second)["ok"]


def test_text_reads_the_processed_lance_when_local_shards_fall_short(tmp_path):
    pa = pytest.importorskip("pyarrow")
    lance = pytest.importorskip("lance")
    import pyarrow.parquet as pq
    spec = p7.spec_for("text")
    raw = tmp_path / spec["raw_dir"]
    (raw / "sample/100BT").mkdir(parents=True)
    pq.write_table(pa.table({"text": ["a b", "c d"], "id": ["<u1>", "<u2>"]}), raw / "sample/100BT/000_00000.parquet")
    source = raw / p7.TEXT_LANCE_SOURCE / "fineweb_edu.lance"
    lance.write_dataset(pa.table({"text": ["a b", "c d", "e f", "g h"]}), str(source), max_rows_per_file=1)
    assert p7.build_text(root=tmp_path, limit_rows=2)["source"] == "parquet"          # shards cover the limit
    record = p7.build_text(root=tmp_path, limit_rows=3, batch_rows=1)
    assert record["source"] == "lance" and record["rows"] == 3
    assert record["lance_prefix_check"] == {"parquet_shard": "sample/100BT/000_00000.parquet", "rows": 2,
                                            "rows_compared": 2, "match": True}
    rows = lance.dataset(str(tmp_path / spec["output"]["lance"])).to_table().to_pylist()
    assert [(r["text"], r["source_doc_id"], r["fineweb_id"]) for r in rows] == [("a b", 0, None), ("c d", 1, None), ("e f", 2, None)]
    assert p7.check("text", root=tmp_path)["ok"]
    import shutil
    shutil.rmtree(source)
    lance.write_dataset(pa.table({"text": ["c d", "a b", "e f"], "id": ["<u2>", "<u1>", "<u3>"]}), str(source))
    record = p7.build_text(root=tmp_path, limit_rows=3)
    assert record["lance_prefix_check"]["match"] is False and record["shards"][0]["id_column"] == "id"
