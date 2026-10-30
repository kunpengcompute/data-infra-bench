"""image 实体探针/抽取器：lance inline JPEG 抽得到、URL 型 parquet 判 NONE。

有 lance/cv2/numpy/pyarrow 时本地真跑（合成数据）；真实数据由集成运行验证。
"""
from __future__ import annotations

import json

import pytest


def _make_jpeg_bytes(h: int = 16, w: int = 16) -> bytes:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    img = (np.random.rand(h, w, 3) * 255).astype("uint8")
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _build_laion_lance(raw_root, n: int = 4):
    """raw/laion1m_lance/train.lance：含 inline JPEG bytes（模拟 lance-format/laion-1m）。"""
    lance = pytest.importorskip("lance")
    pa = pytest.importorskip("pyarrow")
    ds_path = raw_root / "laion1m_lance" / "train.lance"
    ds_path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({
        "image": [_make_jpeg_bytes() for _ in range(n)],
        "caption": [f"cap {i}" for i in range(n)],
    })
    lance.write_dataset(tbl, str(ds_path))


def _build_url_only_parquet(raw_root, n: int = 4):
    """raw/laion_subset：URL 型 parquet（无 inline bytes）→ 不应被误判为有实体。"""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    d = raw_root / "laion_subset"
    d.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({
        "url": [f"http://example.com/{i}.jpg" for i in range(n)],
        "caption": [f"cap {i}" for i in range(n)],
        "width": [100 + i for i in range(n)],
    })
    pq.write_table(tbl, str(d / "part-000.parquet"))


def test_probe_confirms_lance_entities(tmp_path):
    pytest.importorskip("lance")
    from scripts.data import extract_image_entities as eie

    raw = tmp_path / "raw"
    _build_laion_lance(raw, n=5)
    _build_url_only_parquet(raw, n=3)

    rep = eie.probe_source(raw, "laion1m_lance", "lance", ["**/*.lance"], scan_limit=64)
    assert rep["present"] and rep["decodable_images"] == 5
    assert rep["sample_dims"] and rep["sample_dims"][0] == (16, 16)


def test_probe_url_only_parquet_is_none(tmp_path):
    pytest.importorskip("pyarrow")
    from scripts.data import extract_image_entities as eie

    raw = tmp_path / "raw"
    _build_url_only_parquet(raw, n=4)

    rep = eie.probe_source(raw, "laion_subset", "parquet", ["**/*.parquet"], scan_limit=64)
    assert rep["present"] and rep["decodable_images"] == 0


def test_extract_writes_manifest_from_lance(tmp_path):
    pytest.importorskip("lance")
    from scripts.data import extract_image_entities as eie

    raw = tmp_path / "raw"
    _build_laion_lance(raw, n=6)

    manifest = tmp_path / "fixtures/media/image_manifest.jsonl"
    n = eie.extract(raw, tmp_path / "extracted/images", manifest, limit=4)
    assert n == 4
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert len(rows) == 4
    for r in rows:
        assert r["file_path"].endswith(".jpg")
        assert r["images"] == [r["file_path"]]
        # 落盘文件确实存在且可解码
        b = open(r["file_path"], "rb").read()
        assert eie._decode_dims(b) is not None


def test_extract_url_only_yields_no_manifest(tmp_path):
    pytest.importorskip("pyarrow")
    from scripts.data import extract_image_entities as eie

    raw = tmp_path / "raw"
    _build_url_only_parquet(raw, n=5)
    manifest = tmp_path / "fixtures/media/image_manifest.jsonl"
    n = eie.extract(raw, tmp_path / "extracted/images", manifest, limit=4)
    assert n == 0
    assert not manifest.exists()
