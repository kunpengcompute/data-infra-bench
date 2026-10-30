"""ad_index_lookup_join(P-4 反扩展修复)端到端语义 —— 需真 daft/lance，.venv 自动 skip。

设计裁定 2026-07-22 验收：命中/未命中/文件缺失三态、输入行数==输出行数、join 模式下
_load_nusc_index 调用次数为 0、缺索引明确失败、mapper 与 join 输出语义一致。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

daft = pytest.importorskip("daft")
lance = pytest.importorskip("lance")
pa = pytest.importorskip("pyarrow")

from ops import ad_ops  # noqa: E402
from runner.pipeline_builder import _ad_alignment_meta, _apply_join  # noqa: E402

_REQ = ["file_path", "sample_token", "channel", "modality",
        "timestamp", "aligned", "file_exists", "index_status"]


def _tiny_index(uri: str) -> None:
    # join 键 = 相对路径 filename(samples/CHANNEL/xxx)——与 nusc_rel_key(输入绝对路径)对齐
    tbl = pa.table({
        "filename": ["samples/CAM_FRONT/a.jpg", "sweeps/LIDAR_TOP/b.pcd"],
        "sample_token": ["s1", "s2"], "channel": ["CAM_FRONT", "LIDAR_TOP"],
        "modality": ["camera", "lidar"], "timestamp": [100, 200],
    }, schema=pa.schema([("filename", pa.string()), ("sample_token", pa.string()),
                         ("channel", pa.string()), ("modality", pa.string()), ("timestamp", pa.int64())]))
    lance.write_dataset(tbl, uri, mode="overwrite")


def _touch(base: str, rel: str) -> str:
    p = Path(base) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch()
    return str(p)


def _run_join(tmp: str, rows: list[str]) -> list[dict]:
    uri = os.path.join(tmp, "nusc_index.lance")
    _tiny_index(uri)
    df = daft.from_pydict({"file_path": rows})
    out_df, field = _apply_join(df, "file_path", {
        "dj_ops": "ad_index_lookup_join", "category": "join", "params": {"index_uri": uri}})
    assert field == "ad_index_json"
    return [json.loads(r) for r in out_df.to_pydict()[field]]


def test_join_three_states_and_row_count_preserved():
    with tempfile.TemporaryDirectory() as tmp:
        hit = _touch(tmp, "samples/CAM_FRONT/a.jpg")      # 命中 + 存在
        miss = _touch(tmp, "samples/CAM_FRONT/c.jpg")     # 存在但不在索引
        rows = [hit, "/no/such/sweeps/LIDAR_TOP/b.pcd", miss]  # 中间:命中但文件缺失
        recs = _run_join(tmp, rows)
    assert len(recs) == 3, "输入行数须==输出行数(left-join 不放大/丢行)"
    by_status = {r["index_status"]: r for r in recs}
    assert set(by_status) == {"indexed", "missing_file", "unmatched"}
    assert by_status["indexed"]["sample_token"] == "s1"
    assert by_status["unmatched"]["aligned"] is False
    for r in recs:
        assert list(r.keys()) == _REQ, f"八键固定序: {list(r.keys())}"


def test_join_does_not_call_load_nusc_index(monkeypatch):
    calls = {"n": 0}
    orig = ad_ops._load_nusc_index

    def _spy(root):
        calls["n"] += 1
        return orig(root)

    monkeypatch.setattr(ad_ops, "_load_nusc_index", _spy)
    with tempfile.TemporaryDirectory() as tmp:
        _run_join(tmp, [_touch(tmp, "samples/CAM_FRONT/a.jpg")])
    assert calls["n"] == 0, "join 模式不得触碰 mapper 的 7GB dict 加载"


def test_missing_index_raises_loudly():
    df = daft.from_pydict({"file_path": ["/x/a.jpg"]})
    with pytest.raises(FileNotFoundError, match="索引不存在"):
        _apply_join(df, "file_path", {
            "dj_ops": "ad_index_lookup_join", "category": "join",
            "params": {"index_uri": "/no/such/nusc_index.lance"}})


def test_alignment_meta_records_mode():
    # 设计要求:结果元数据记 alignment_mode(+join 记 index 路径/行数)。模式由 pipeline 算子决定。
    assert _ad_alignment_meta([{"dj_ops": "ad_sensor_align_mapper"}, {"dj_ops": "ad_index_mapper"}]) \
        == {"alignment_mode": "mapper"}
    assert _ad_alignment_meta([{"dj_ops": "clean_html_mapper"}]) is None
    with tempfile.TemporaryDirectory() as tmp:
        uri = os.path.join(tmp, "nusc_index.lance")
        _tiny_index(uri)
        m = _ad_alignment_meta([{"dj_ops": "ad_index_lookup_join", "params": {"index_uri": uri}}])
    assert m["alignment_mode"] == "join" and m["index_uri"] == uri and m["index_rows"] == 2


def test_mapper_and_join_agree_on_same_input():
    # 共用 assemble → 同一命中样本，mapper 路径与 join 路径产出**逐字相同**的 ad_index_json。
    with tempfile.TemporaryDirectory() as tmp:
        fp = _touch(tmp, "samples/CAM_FRONT/a.jpg")
        join_rec = _run_join(tmp, [fp])[0]
        # mapper 路径：align 输出 JSON → dj_ad_index_real
        align_json = json.dumps({"file_path": fp, "sample_token": "s1", "channel": "CAM_FRONT",
                                 "modality": "camera", "timestamp": 100, "aligned": True})
        mapper_rec = json.loads(ad_ops.dj_ad_index_real(align_json))
    assert mapper_rec == join_rec, "mapper 与 join 输出须语义一致(共用 assemble)"
