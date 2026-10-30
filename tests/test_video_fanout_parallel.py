"""video segments Daft 并行 fanout（Phase B 旋钮）单测。

纯函数部分（payload 压缩 / 默认分区数）可本地运行；Daft 执行路径需要 daft，
无 daft 时 importorskip 跳过（对齐 audio 的测试口径）。
"""
from __future__ import annotations

import json

import pytest

import runner.two_layer_video_segments as tv


# ---------- 纯函数：默认分区 ----------

def test_default_partitions_zero_objects():
    assert tv._default_video_fanout_partitions(0, cpu=8) == 1


def test_default_partitions_min_of_objects_and_cpu():
    assert tv._default_video_fanout_partitions(3, cpu=96) == 3   # 对象少 → 按对象数
    assert tv._default_video_fanout_partitions(1000, cpu=96) == 96  # 对象多 → CPU 封顶


# ---------- 纯函数：payload 压缩 ----------

def test_payloads_keep_only_needed_keys_and_survive_bytes():
    survivors = [
        {"sample_id": "a", "file_path": "/x/a.mp4", "bytes": b"\x00\xff", "extra": object()},
        {"object_id": "b", "sample_id": "b2", "file_path": "/x/b.mp4"},
    ]
    payloads = tv._video_fanout_payloads(survivors)  # bytes/extra 列不能让 json 崩
    assert len(payloads) == 2
    p0, p1 = (json.loads(p) for p in payloads)
    assert p0 == {"object_id": "a", "sample_id": "a", "file_path": "/x/a.mp4"}
    assert p1["object_id"] == "b" and p1["file_path"] == "/x/b.mp4"
    # payload 必须足以驱动 physical_segment_object 的 _object_id
    assert tv._object_id(p0) == "a"


# ---------- Daft 路径：串行 vs 并行 同序同集（需 daft；无 daft 时 skip） ----------

def _fake_split_fns(tmp_path):
    """注入型假切分：每对象产 2 个非空'段文件'，确定性命名。"""
    def split_scene(src, thr):
        d = tmp_path / ("scenes_" + str(abs(hash(src)) % 10 ** 8))
        d.mkdir(exist_ok=True)
        for i in range(2):
            f = d / f"seg_{i}.mp4"
            f.write_bytes(b"x" * (10 + i))
        return str(d)

    def list_media(dir_or_file):
        import os
        if os.path.isdir(dir_or_file):
            return sorted(str(p) for p in __import__("pathlib").Path(dir_or_file).iterdir())
        return [dir_or_file]

    def probe_ms(path):
        return 1000

    return split_scene, list_media, probe_ms


def test_daft_fanout_matches_serial(monkeypatch, tmp_path):
    pytest.importorskip("daft")
    split_scene, list_media, probe_ms = _fake_split_fns(tmp_path)
    monkeypatch.setattr(tv, "_default_split_scene", split_scene)
    monkeypatch.setattr(tv, "_default_list_media", list_media)
    monkeypatch.setattr(tv, "_default_probe_ms", probe_ms)
    monkeypatch.setattr(tv, "write_video_segments_lance", lambda rows, uri: None)  # 免 lance 依赖

    survivors = [{"sample_id": f"v{i}", "file_path": f"/in/v{i}.mp4"} for i in range(3)]
    spec = {"scene_threshold": 0.4}

    serial = tv.build_video_segment_rows(
        survivors, spec,
        split_scene_fn=split_scene, list_media_fn=list_media, probe_ms_fn=probe_ms)
    parallel, elapsed, info = tv.daft_video_fanout(
        survivors, spec, str(tmp_path / "out.lance"), use_ray=False)

    assert parallel == serial  # 同序同集（Daft collect 保行序）
    assert info["runner"] == "native" and info["fanout_partitions"] == 1
    assert isinstance(elapsed, float)


def test_daft_fanout_empty_survivors(monkeypatch, tmp_path):
    pytest.importorskip("daft")
    monkeypatch.setattr(tv, "write_video_segments_lance", lambda rows, uri: None)
    rows, _s, info = tv.daft_video_fanout([], {"scene_threshold": 0.4},
                                          str(tmp_path / "o.lance"), use_ray=False)
    assert rows == [] and info["parallel"] is False
