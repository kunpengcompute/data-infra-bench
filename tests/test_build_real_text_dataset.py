"""build_real_text_dataset：parquet 与 C4 式 JSON Lines（含 .json.gz）输入。"""
from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

_SPEC = importlib.util.spec_from_file_location(
    "build_real_text_dataset", Path(__file__).resolve().parents[1] / "scripts/data/build_real_text_dataset.py")
B = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(B)


def _c4_shard(path: Path, texts: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"text": t, "timestamp": "2019-04-25", "url": f"https://x/{i}"}) + "\n")


def test_c4_json_gz_shards_are_read_in_order_with_inferred_text_key(tmp_path):
    _c4_shard(tmp_path / "c4-train.00000-of-01024.json.gz", ["a", "", "b"])
    _c4_shard(tmp_path / "c4-train.00001-of-01024.json.gz", ["c", "d"])
    files = B._iter_source_files(tmp_path, None)
    assert [f.name for f in files] == ["c4-train.00000-of-01024.json.gz", "c4-train.00001-of-01024.json.gz"]
    assert list(B._iter_texts(files, None, 10)) == ["a", "b", "c", "d"]      # 空文本跳过
    assert list(B._iter_texts(files, None, 3)) == ["a", "b", "c"]            # --rows 截断跨文件


def test_parquet_preferred_and_formats_not_mixed(tmp_path):
    pq.write_table(pa.table({"content": ["p1", "p2"]}), tmp_path / "x.parquet")
    _c4_shard(tmp_path / "y.json.gz", ["j1"])
    files = B._iter_source_files(tmp_path, None)
    assert [f.name for f in files] == ["x.parquet"]
    assert list(B._iter_texts(files, None, 10)) == ["p1", "p2"]              # 推断 content 列


def test_explicit_missing_column_is_rejected(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps({"body": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not in source schema"):
        list(B._iter_texts([tmp_path / "a.jsonl"], "text", 1))
