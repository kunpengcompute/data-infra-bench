"""向量检索 fbin 数据源：与 parquet 源产出同一库表；base 与 query 首尾相接；附带 _id 不对齐时拒绝。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runner import vector_bench_data as vd  # noqa: E402

CFG = json.loads((ROOT / "configs" / "lance_vector_search.json").read_text())
REPO, REV = "CohereLabs/wikipedia-2023-11-embed-multilingual-v3", "rev0"
# 与真实仓库相同的排序：语言目录按字母序，分片按编号
SHARDS = [("ab/0000.parquet", 30), ("ace/0000.parquet", 25), ("ace/0001.parquet", 20)]
BASE_ROWS, QUERY_ROWS = 60, 15                   # query 跨在 ace/0000 与 ace/0001 上


def _ids(lang: str, file_no: int, n: int) -> list[str]:
    return [f"20231101.{lang}_{file_no * 1000 + i // 3}_{i % 3}" for i in range(n)]


def _write_fbin(path: Path, vec: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(vd.FBIN_HEADER.pack(*vec.shape))
        f.write(np.ascontiguousarray(vec, dtype="<f4").tobytes())


def _sources(tmp: Path):
    """同一批行写成 HF 原始 parquet（_id + emb）与存储机形态（fbin + ids/ + 对照表 + 下载状态）。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(7)
    hf, fb = tmp / "hf", tmp / "fbin"
    all_vec, files = [], []
    for k, (file, rows) in enumerate(SHARDS):
        lang, no = file.split("/")[0], int(file.split("/")[1][:4])
        vec = rng.standard_normal((rows, vd.VECTOR_DIM)).astype(np.float32)
        ids = pa.array(_ids(lang, no, rows))
        emb = pa.FixedSizeListArray.from_arrays(pa.array(vec.ravel()), vd.VECTOR_DIM)
        for d, table in ((hf, pa.table({"_id": ids, "emb": emb, "text": pa.array(["t"] * rows)})),
                         (fb / "ids", pa.table({"_id": ids}))):
            (d / file).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, d / file)
        all_vec.append(vec)
        files.append([file, rows])
    flat = np.concatenate(all_vec)
    _write_fbin(fb / "base.fbin", flat[:BASE_ROWS])
    _write_fbin(fb / "query.fbin", flat[BASE_ROWS:BASE_ROWS + QUERY_ROWS])
    rowmap = {"repo": REPO, "revision": REV, "dimension": vd.VECTOR_DIM, "base_rows": BASE_ROWS,
              "query_rows": QUERY_ROWS, "files": files}
    (tmp / "rowmap.json").write_text(json.dumps(rowmap), encoding="utf-8")
    (fb / "download_state.json").write_text(json.dumps({"repo": REPO, "revision": REV,
                                                         "files": [f for f, _ in files]}), encoding="utf-8")
    (fb / "ids" / vd.IDS_MANIFEST).write_text(json.dumps({"repo": REPO, "revision": REV}), encoding="utf-8")
    return hf, fb, tmp / "rowmap.json", flat


def _prepare(src: Path, out: Path, source: dict | None, mode: str = "prefix", base_rows: int = 66,
             langs: list[str] | None = None):
    return vd.prepare(src, out, langs=langs, base_rows=base_rows, n_queries=6, mode=mode, seed=3,
                      geo_cfg=CFG["geo"], rows_per_file=32, data_storage_version="2.1", source=source)


def _table(out: Path):
    import lance
    return lance.dataset(str(out / "dataset.lance")).to_table().sort_by("row_id")


def test_fbin_rows_read_across_base_and_query(tmp_path):
    _, fb, _, flat = _sources(tmp_path)
    rows = vd.FbinRows(fb / "base.fbin", fb / "query.fbin")
    assert rows.rows == BASE_ROWS + QUERY_ROWS
    np.testing.assert_array_equal(rows.read(BASE_ROWS - 4, 9), flat[BASE_ROWS - 4:BASE_ROWS + 5])
    with pytest.raises(ValueError, match="超出"):
        rows.read(BASE_ROWS + QUERY_ROWS - 1, 2)


def test_fbin_source_builds_same_dataset_as_parquet(tmp_path):
    pytest.importorskip("lance")
    hf, fb, rowmap, _ = _sources(tmp_path)
    # 66 + 6 = 72 行：跨过 base / query 边界，取到 ace/0001
    m_pq = _prepare(hf, tmp_path / "out_pq", None, langs=["ab", "ace"])
    m_fb = _prepare(fb, tmp_path / "out_fb", {"kind": "fbin", "rowmap": str(rowmap)})
    assert m_fb["selection"]["segments"] == m_pq["selection"]["segments"]
    assert m_fb["counts"] == m_pq["counts"]
    assert _table(tmp_path / "out_fb").equals(_table(tmp_path / "out_pq"))
    for name in ("queries.npy", "queries_sweep_order.npy"):
        np.testing.assert_array_equal(np.load(tmp_path / "out_fb" / name), np.load(tmp_path / "out_pq" / name))
    src = m_fb["source"]
    assert src["kind"] == "fbin" and src["revision"] == REV and src["ids_manifest_present"]
    assert src["base_fbin"]["rows"] == BASE_ROWS and src["query_fbin"]["rows"] == QUERY_ROWS


def test_fbin_stratified_uses_available_rows(tmp_path):
    pytest.importorskip("lance")
    _, fb, rowmap, _ = _sources(tmp_path)
    m = _prepare(fb, tmp_path / "out", {"kind": "fbin", "rowmap": str(rowmap)}, mode="stratified", base_rows=69)
    per_lang = {}
    for s in m["selection"]["segments"]:
        per_lang[s["lang"]] = per_lang.get(s["lang"], 0) + s["count"]
    # 可取行数 ab 30 / ace 45，75 行全取
    assert per_lang == {"ab": 30, "ace": 45}


def test_mapped_parquet_matches_stratified_fbin(tmp_path):
    pytest.importorskip("lance")
    import pyarrow.parquet as pq

    hf, fb, rowmap, _ = _sources(tmp_path)
    args = {"mode": "stratified", "base_rows": 24}
    old = _prepare(fb, tmp_path / "old", {"kind": "fbin", "rowmap": str(rowmap)}, **args)
    # The plan needs only the first shard per language, even though the row map includes more files.
    (hf / "ace/0001.parquet").unlink()
    source = {"kind": "parquet", "rowmap": str(rowmap)}
    new = _prepare(hf, tmp_path / "new", source, **args)
    assert old["selection"] == new["selection"]
    assert new["source"]["revision"] == REV
    assert _table(tmp_path / "old").equals(_table(tmp_path / "new"))
    np.testing.assert_array_equal(np.load(tmp_path / "old/queries.npy"), np.load(tmp_path / "new/queries.npy"))

    shard = hf / "ace/0000.parquet"
    pq.write_table(pq.read_table(shard).slice(0, 24), shard)
    with pytest.raises(ValueError, match="行号对照表要求"):
        _prepare(hf, tmp_path / "wrong", source, **args)


def test_fbin_rejects_misaligned_ids(tmp_path):
    pytest.importorskip("lance")
    import pyarrow as pa
    import pyarrow.parquet as pq

    _, fb, rowmap, _ = _sources(tmp_path)
    pq.write_table(pa.table({"_id": pa.array(_ids("ab", 0, 25))}), fb / "ids" / "ace/0000.parquet")
    with pytest.raises(ValueError, match="不对齐"):
        _prepare(fb, tmp_path / "out", {"kind": "fbin", "rowmap": str(rowmap)})


def test_fbin_rejects_ids_with_wrong_row_count(tmp_path):
    pytest.importorskip("lance")
    import pyarrow as pa
    import pyarrow.parquet as pq

    _, fb, rowmap, _ = _sources(tmp_path)
    pq.write_table(pa.table({"_id": pa.array(_ids("ace", 0, 24))}), fb / "ids" / "ace/0000.parquet")
    with pytest.raises(ValueError, match="行数与对照表"):
        _prepare(fb, tmp_path / "out", {"kind": "fbin", "rowmap": str(rowmap)})


def test_fbin_rejects_other_revision(tmp_path):
    _, fb, rowmap, _ = _sources(tmp_path)
    (fb / "ids" / vd.IDS_MANIFEST).write_text(json.dumps({"repo": REPO, "revision": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="_id 附带文件的来源"):
        _prepare(fb, tmp_path / "out", {"kind": "fbin", "rowmap": str(rowmap)})


def test_fbin_rejects_query_header_mismatch(tmp_path):
    _, fb, rowmap, flat = _sources(tmp_path)
    _write_fbin(fb / "query.fbin", flat[BASE_ROWS:BASE_ROWS + 3])
    with pytest.raises(ValueError, match="query.fbin 文件头"):
        _prepare(fb, tmp_path / "out", {"kind": "fbin", "rowmap": str(rowmap)})


def test_fetch_ids_check_language_and_rows():
    import pyarrow as pa
    sys.path.insert(0, str(ROOT / "scripts" / "data"))
    import fetch_cohere_v3_ids as fetch

    fetch.check_ids(pa.array(_ids("be-x-old", 0, 5)), "be-x-old", 5, "x")
    with pytest.raises(ValueError, match="语种不是 ab"):
        fetch.check_ids(pa.array(_ids("ab", 0, 4) + _ids("abc", 0, 1)), "ab", 5, "x")
    with pytest.raises(ValueError, match="对照表为 6"):
        fetch.check_ids(pa.array(_ids("ab", 0, 5)), "ab", 6, "x")


def test_repo_rowmap_is_consistent_with_fbin_layout():
    doc = vd.load_fbin_rowmap(ROOT / "configs" / "vector" / "cohere_v3_fbin_rowmap.json")
    total = doc["base_rows"] + doc["query_rows"]
    cumulative = np.cumsum([r for _, r in doc["files"]])
    assert cumulative[-1] >= total > cumulative[-2]      # 截止分片正好覆盖到 base + query 的末行
    assert [f for f, _ in doc["files"]] == sorted(f for f, _ in doc["files"])
