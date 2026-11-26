"""two_layer_video_segments 纯逻辑单测（不 import daft/ffmpeg）。

物理切片 IO 用注入的 fake split/probe fn 覆盖；真 ffmpeg 切片由集成运行验证（与 audio 同规矩）。
"""
from __future__ import annotations

import os

import pytest

from runner import two_layer_video_segments as vs


SCENE_TASK_PIPELINE = [
    {"dj_ops": "video_ffmpeg_wrapped_mapper", "category": "mapper",
     "params": {"global_args": ["-c:v", "libx264"]}},
    {"dj_ops": "video_resize_resolution_mapper", "category": "mapper",
     "params": {"max_width": 1280, "max_height": 720}},
    {"dj_ops": "video_split_by_scene_mapper", "category": "mapper", "params": {"threshold": 0.3}},
    {"dj_ops": "video_duration_filter", "category": "filter",
     "params": {"min_duration": 0.1, "max_duration": 600.0}},
    {"dj_ops": "video_split_by_duration_mapper", "category": "mapper", "params": {"segment_time": 4.0}},
    {"dj_ops": "video_extract_frames_mapper", "category": "mapper",
     "params": {"frame_sampling_method": "all_keyframes"}},
]


def test_partition_splits_object_fanout_frame():
    st = vs.partition_video_segment_pipeline(SCENE_TASK_PIPELINE)
    obj = [vs.step_dj_ops(s) for s in st.object_steps]
    fan = [vs.step_dj_ops(s) for s in st.fanout_steps]
    frm = [vs.step_dj_ops(s) for s in st.frame_steps]
    assert obj == ["video_ffmpeg_wrapped_mapper", "video_resize_resolution_mapper",
                   "video_duration_filter"]
    assert fan == ["video_split_by_scene_mapper", "video_split_by_duration_mapper"]
    assert frm == ["video_extract_frames_mapper"]


def test_partition_skips_write_lance():
    pipe = SCENE_TASK_PIPELINE + [
        {"dj_ops": "write_lance", "category": "sink", "params": {"output_uri": "x.lance"}}]
    st = vs.partition_video_segment_pipeline(pipe)
    assert all(vs.step_dj_ops(s) != "write_lance"
               for s in st.object_steps + st.fanout_steps + st.frame_steps)


def test_partition_requires_fanout():
    with pytest.raises(ValueError):
        vs.partition_video_segment_pipeline([
            {"dj_ops": "video_duration_filter", "category": "filter", "params": {}}])


def test_unknown_op_loud_fail():
    with pytest.raises(KeyError):
        vs.partition_video_segment_pipeline([
            {"dj_ops": "video_totally_unknown_mapper", "category": "mapper", "params": {}}])


def test_segment_spec_from_pipeline():
    st = vs.partition_video_segment_pipeline(SCENE_TASK_PIPELINE)
    spec = vs.segment_spec_from_pipeline(st.fanout_steps)
    assert spec == {"strategy": "scene_duration_split",
                    "scene_threshold": 0.3, "segment_time_s": 4.0}


def test_spec_fingerprint_stable_and_order_independent():
    a = vs.seg_spec_fingerprint({"strategy": "s", "scene_threshold": 0.3, "segment_time_s": 4.0})
    b = vs.seg_spec_fingerprint({"segment_time_s": 4.0, "strategy": "s", "scene_threshold": 0.3})
    assert a == b
    c = vs.seg_spec_fingerprint({"strategy": "s", "scene_threshold": 0.5, "segment_time_s": 4.0})
    assert a != c


def _fake_env(tmp_path, per_object_segments):
    """构造注入 fn：split 产 fake .mp4 文件，probe 返回固定时长。"""
    made: dict[str, list[str]] = {}

    def split_scene(src, threshold):
        return f"scene::{src}"

    def split_duration(scene, segment_time):
        return f"dur::{scene}"

    def list_media(dir_or_file):
        # scene 层：整段作单一 scene；duration 层：产 per_object_segments 个物理片
        if dir_or_file.startswith("scene::"):
            return [dir_or_file]  # 一个 scene
        if dir_or_file.startswith("dur::"):
            src = dir_or_file[len("dur::scene::"):]
            files = []
            for i in range(per_object_segments[src]):
                p = tmp_path / f"{os.path.basename(src)}_seg{i}.mp4"
                p.write_bytes(b"x" * (10 + i))  # bytes>0，各不同
                files.append(str(p))
            made[src] = files
            return files
        return [dir_or_file]

    def probe_ms(path):
        return 4000  # 每段 4s

    return dict(split_scene_fn=split_scene, split_duration_fn=split_duration,
                list_media_fn=list_media, probe_ms_fn=probe_ms)


def test_physical_segment_object_rows(tmp_path):
    inj = _fake_env(tmp_path, {"/v/a.mp4": 3})
    obj = {"sample_id": "obj-a", "file_path": "/v/a.mp4"}
    rows = vs.physical_segment_object(
        obj, {"strategy": "scene_duration_split", "scene_threshold": 0.3, "segment_time_s": 4.0},
        **inj)
    assert len(rows) == 3
    # 字段齐全
    for r in rows:
        assert set(vs.VIDEO_SEGMENT_FIELDS).issubset(r.keys())
        assert r["parent_id"] == "obj-a"
        assert r["modality"] == "video"
        assert r["source_file_path"] == "/v/a.mp4"
        assert r["segment_bytes"] > 0
        assert os.path.exists(r["segment_path"])
        assert r["end_ms"] - r["start_ms"] == r["duration_ms"] == 4000
    # start/end 沿父累计、单调、index 递增
    assert [r["segment_index"] for r in rows] == [0, 1, 2]
    assert [r["start_ms"] for r in rows] == [0, 4000, 8000]
    assert [r["end_ms"] for r in rows] == [4000, 8000, 12000]
    # segment_id 确定性:= sha256(parent|index|spec_fp),各段唯一、可复算
    fp = rows[0]["spec_fingerprint"]
    assert [r["segment_id"] for r in rows] == [vs.segment_id_of("obj-a", i, fp) for i in range(3)]
    assert len({r["segment_id"] for r in rows}) == 3  # 段间唯一


def test_segment_id_deterministic_and_composed():
    a = vs.segment_id_of("obj-a", 0, "fp1")
    assert a == vs.segment_id_of("obj-a", 0, "fp1")            # 可复算(跨重跑稳定)
    assert a != vs.segment_id_of("obj-a", 1, "fp1")            # index 变则变
    assert a != vs.segment_id_of("obj-b", 0, "fp1")            # parent 变则变
    assert a != vs.segment_id_of("obj-a", 0, "fp2")            # spec 变则变
    assert len(a) == 64 and int(a, 16) >= 0                    # sha256 hex


# ---- P-3 C1:frame_id + 代表帧选择(纯逻辑,不解码;真解码由 oracle 验证) ----

def test_frame_id_deterministic_and_sampling_bound():
    sid = vs.segment_id_of("obj-a", 0, "fp1")
    sfp = vs.sampling_fingerprint()
    f = vs.frame_id_of(sid, 0, sfp)
    assert f == vs.frame_id_of(sid, 0, sfp)                       # 可复算
    assert f != vs.frame_id_of(sid, 1, sfp)                       # index 变则变
    assert f != vs.frame_id_of(vs.segment_id_of("obj-a", 1, "fp1"), 0, sfp)  # 段变则变
    assert f != vs.frame_id_of(sid, 0, "other_sampling_fp")       # 采样指纹变 → 主键变(不复用旧键)
    assert len(f) == 64


def test_sampling_fingerprint_stable():
    assert vs.sampling_fingerprint() == vs.sampling_fingerprint() and len(vs.sampling_fingerprint()) == 64


def _f(t, pts=None):  # 造候选帧(pts 默认=t,可显式指定测重复时间戳)
    return {"frame_time_ms": float(t), "source_pts": int(pts if pts is not None else t)}


def test_select_frame_exact_hit():
    # 中点恰落某帧 → 距离 0 命中该帧
    got = vs.select_representative_frame([_f(0), _f(2000), _f(4000)], target_ms=2000)
    assert got["frame_time_ms"] == 2000


def test_select_frame_between_picks_nearest():
    # 中点 1950 落在 1800/2000 之间、更近 2000
    got = vs.select_representative_frame([_f(1800), _f(2000)], target_ms=1950)
    assert got["frame_time_ms"] == 2000
    # 中点 1850 → 更近 1800
    assert vs.select_representative_frame([_f(1800), _f(2000)], target_ms=1850)["frame_time_ms"] == 1800


def test_select_frame_tie_picks_earlier():
    # 等距(中点恰在两帧正中)→ 取较早帧(设计口径)
    got = vs.select_representative_frame([_f(1800), _f(2200)], target_ms=2000)
    assert got["frame_time_ms"] == 1800


def test_select_frame_single_frame_segment():
    got = vs.select_representative_frame([_f(1234)], target_ms=2000)
    assert got["frame_time_ms"] == 1234


def test_select_frame_empty_loud_fail():
    with pytest.raises(ValueError):
        vs.select_representative_frame([], target_ms=2000)


def test_select_frame_duplicate_timestamp_tiebreak_by_pts():
    # 重复时间戳(等距且同时间)→ 第三级按 source_pts 较小,稳定不抖
    cands = [{"frame_time_ms": 2000.0, "source_pts": 200}, {"frame_time_ms": 2000.0, "source_pts": 100}]
    got = vs.select_representative_frame(cands, target_ms=2000)
    assert got["source_pts"] == 100
    # 顺序颠倒仍取同一帧(与输入序无关)
    assert vs.select_representative_frame(list(reversed(cands)), target_ms=2000)["source_pts"] == 100


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_select_frame_non_finite_loud_fail(bad):
    with pytest.raises(ValueError):
        vs.select_representative_frame([{"frame_time_ms": bad, "source_pts": 0}], target_ms=2000)


# ---- P-3 C1:帧行装配 + 失败分流守恒(纯逻辑 / file-missing 不需 av,本机可测) ----

def _seg(sid="seg1", pid="obj-a", path="/v/s.mp4", dur=4000):
    return {"segment_id": sid, "parent_id": pid, "segment_path": path,
            "duration_ms": dur, "spec_fingerprint": "fp1"}


def test_assemble_frame_ok_row():
    seg = _seg()
    res = {"ok": True, "frame_time_ms": 2000.0, "source_pts": 60, "width": 320, "height": 240,
           "jpeg_bytes": b"\xff\xd8jpeg"}
    row = vs.assemble_frame_or_failure(seg, res, "sfp")
    assert row["ok"] and row["parent_id"] == "seg1"         # frame.parent = segment_id
    assert row["root_object_id"] == "obj-a"                 # 溯源到对象
    assert row["frame_index"] == 0 and row["target_time_ms"] == 2000.0
    assert row["frame_id"] == vs.frame_id_of("seg1", 0, "sfp")
    assert row["jpeg_bytes"] == b"\xff\xd8jpeg" and row["sampling_strategy"] == vs._SAMPLING_STRATEGY


def test_assemble_failure_row():
    row = vs.assemble_frame_or_failure(
        _seg(), {"ok": False, "failure_code": vs.FRAME_FAIL_NO_VIDEO_STREAM, "error_detail": "x"}, "sfp")
    assert not row["ok"] and row["failure_code"] == vs.FRAME_FAIL_NO_VIDEO_STREAM
    assert set(vs.VIDEO_FRAME_FAILURE_FIELDS).issubset(row.keys())


def test_decode_file_missing_no_av_needed():
    r = vs.decode_representative_frame("/no/such/seg.mp4", 2000.0)
    assert not r["ok"] and r["failure_code"] == vs.FRAME_FAIL_FILE_MISSING


def test_frame_stage_conservation_all_missing(tmp_path):
    # 全部 segment 文件缺失 → 全失败;成功+失败==段数,frames 空、failures 满(不需 av/真解码)
    pytest.importorskip("lance")
    segs = [_seg(sid=f"s{i}", path=f"/no/seg{i}.mp4") for i in range(5)]
    m = vs.run_video_frame_stage(segs, str(tmp_path / "f.lance"), str(tmp_path / "ff.lance"), use_ray=False)
    assert m["n_frames"] == 0 and m["n_failures"] == 5 and m["n_segments"] == 5
    assert m["n_frames"] + m["n_failures"] == m["n_segments"]        # 守恒
    assert m["failure_breakdown"] == {vs.FRAME_FAIL_FILE_MISSING: 5}


def test_frame_transport_roundtrip_ok_and_failure():
    # ok 行:jpeg_bytes → b64 → json-safe → 还原字节不变(防 "bytes is not JSON serializable" 回归)
    ok = vs.assemble_frame_or_failure(
        _seg(), {"ok": True, "frame_time_ms": 2000.0, "source_pts": 60, "width": 32, "height": 24,
                 "jpeg_bytes": b"\xff\xd8\xff\x00binary\x99"}, "sfp")
    s = vs.frame_row_to_transport(ok)
    assert isinstance(s, str)                                  # daft.func 必须回吐字符串
    import json as _j
    assert "jpeg_bytes" not in _j.loads(s) and "jpeg_b64" in _j.loads(s)
    back = vs.frame_row_from_transport(s)
    assert back["jpeg_bytes"] == b"\xff\xd8\xff\x00binary\x99" and back["frame_id"] == ok["frame_id"]
    # failure 行:无 bytes,原样往返
    fail = vs.assemble_frame_or_failure(_seg(), {"ok": False, "failure_code": vs.FRAME_FAIL_SEEK_FAILED}, "sfp")
    assert vs.frame_row_from_transport(vs.frame_row_to_transport(fail))["failure_code"] == vs.FRAME_FAIL_SEEK_FAILED


def test_frame_sampling_method_guard():
    vs.validate_frame_sampling_method("midpoint")               # task 声明值,放行
    vs.validate_frame_sampling_method("midpoint_seek_nearest")  # 实现名,放行
    for bad in ("all_keyframes", "uniform", None, ""):
        with pytest.raises(ValueError):
            vs.validate_frame_sampling_method(bad)              # 与实现不符 → loud-fail


def test_scene_task_declares_midpoint():
    import json as _j
    from pathlib import Path as _P
    task = _j.loads((_P(__file__).resolve().parents[1] / "tasks/video_scene_split_etl.json").read_text())
    fs = [s for s in task["pipeline"] if s.get("dj_ops") == "video_extract_frames_mapper"]
    assert fs and fs[0]["params"]["frame_sampling_method"] in vs._ACCEPTED_FRAME_SAMPLING


# ---- P-3 C1 边界:VFR + 损坏视频(需 av;无 av 时自动 skip,xarch 环境真跑)----

def _write_video(av, path, frame_times_ms, wh=(64, 48)):
    import fractions

    import numpy as np
    c = av.open(path, "w")
    st = c.add_stream("libx264", rate=30)
    st.width, st.height, st.pix_fmt = wh[0], wh[1], "yuv420p"
    st.time_base = fractions.Fraction(1, 1000)
    for i, tms in enumerate(frame_times_ms):
        f = av.VideoFrame.from_ndarray(np.full((wh[1], wh[0], 3), (i * 40) % 256, np.uint8), format="rgb24")
        f.pts = int(tms); f.time_base = st.time_base
        for p in st.encode(f):
            c.mux(p)
    for p in st.encode():
        c.mux(p)
    c.close()


def test_vfr_seek_picks_nearest_by_time(tmp_path):
    av = pytest.importorskip("av")
    path = str(tmp_path / "vfr.mp4")
    _write_video(av, path, [0, 100, 700, 900])          # 变间隔(VFR):中点在稀疏区
    # oracle:全解码取真实帧时间
    cands = []
    with av.open(path) as cc:
        s = [x for x in cc.streams if x.type == "video"][0]
        tb = float(s.time_base); start = int(s.start_time or 0)
        for fr in cc.decode(s):
            if fr.pts is not None:
                cands.append({"frame_time_ms": (int(fr.pts) - start) * tb * 1000, "source_pts": int(fr.pts)})
    dur = max(c["frame_time_ms"] for c in cands); mid = dur / 2
    res = vs.decode_representative_frame(path, mid)
    orc = vs.select_representative_frame(cands, mid)
    assert res["ok"] and res["source_pts"] == orc["source_pts"]     # seek 选帧 == 全解码 oracle(按真实时间)
    # frame_time_ms 由 pts×time_base 得(非 fps×index 伪造):与 oracle 同源
    chosen = next(c for c in cands if c["source_pts"] == res["source_pts"])
    assert abs(res["frame_time_ms"] - chosen["frame_time_ms"]) < 1e-6


def test_corrupt_video_routes_to_failure(tmp_path):
    pytest.importorskip("av")
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"\x00not a real mp4\xff" * 200)
    r = vs.decode_representative_frame(str(bad), 500.0)
    assert not r["ok"] and r["failure_code"] in (
        vs.FRAME_FAIL_DECODE_ERROR, vs.FRAME_FAIL_NO_VIDEO_STREAM, vs.FRAME_FAIL_EMPTY_DECODE)


def test_frame_stage_mixed_valid_corrupt_conservation(tmp_path):
    av = pytest.importorskip("av")
    pytest.importorskip("lance")
    good = str(tmp_path / "good.mp4"); _write_video(av, good, [0, 250, 500, 750, 1000])
    bad = str(tmp_path / "bad.mp4"); open(bad, "wb").write(b"\x00junk\xff" * 300)
    segs = [
        {"segment_id": "s0", "parent_id": "obj", "segment_path": good, "duration_ms": 1000, "spec_fingerprint": "fp"},
        {"segment_id": "s1", "parent_id": "obj", "segment_path": bad, "duration_ms": 1000, "spec_fingerprint": "fp"},
    ]
    m = vs.run_video_frame_stage(segs, str(tmp_path / "f.lance"), str(tmp_path / "ff.lance"), use_ray=False)
    assert m["n_frames"] == 1 and m["n_failures"] == 1                 # 好段出帧、坏段进 failures
    assert m["n_frames"] + m["n_failures"] == m["n_segments"] == 2     # 守恒
    assert list(m["failure_breakdown"].keys())[0] in (
        vs.FRAME_FAIL_DECODE_ERROR, vs.FRAME_FAIL_NO_VIDEO_STREAM, vs.FRAME_FAIL_EMPTY_DECODE)


def test_empty_source_yields_no_rows(tmp_path):
    inj = _fake_env(tmp_path, {})
    assert vs.physical_segment_object({"sample_id": "x", "file_path": None}, {}, **inj) == []


def test_missing_physical_product_loud_fail(tmp_path):
    def list_media(d):
        return ["/nonexistent/seg.mp4"] if d.startswith("dur::") else [d]
    with pytest.raises(RuntimeError):
        vs.physical_segment_object(
            {"sample_id": "x", "file_path": "/v/a.mp4"},
            {"scene_threshold": 0.3, "segment_time_s": 4.0},
            split_scene_fn=lambda s, t: f"scene::{s}",
            split_duration_fn=lambda s, t: f"dur::{s}",
            list_media_fn=list_media,
            probe_ms_fn=lambda p: 4000)


def test_build_rows_and_counts(tmp_path):
    inj = _fake_env(tmp_path, {"/v/a.mp4": 2, "/v/b.mp4": 3})
    survivors = [{"sample_id": "a", "file_path": "/v/a.mp4"},
                 {"sample_id": "b", "file_path": "/v/b.mp4"}]
    rows = vs.build_video_segment_rows(
        survivors, {"scene_threshold": 0.3, "segment_time_s": 4.0}, **inj)
    assert len(rows) == 5
    counts = vs.video_segment_rows_by_parent(rows)
    assert counts == {"a": 2, "b": 3}


def test_object_id_requires_key():
    with pytest.raises(KeyError):
        vs._object_id({"file_path": "/v/a.mp4"})
    assert vs._object_id({"object_id": 7}) == "7"


# ---- 方案A(2026-08-18):对象层逐行隔离——坏视频不炸批(与音频一致) ----

def test_video_object_chain_empty_src():
    r = vs.run_video_object_chain("", [{"dj_ops": "video_ffmpeg_wrapped_mapper", "category": "mapper"}])
    assert r["status"] == "failed" and r["failure_code"] == vs.VIDEO_OBJ_FAIL_INPUT_MISSING


def test_video_object_chain_isolates_raising_mapper(monkeypatch):
    # mapper 抛异常(如 ffmpeg 崩 / 转码产退化 mp4)→ 链逐行隔离为 failed,不抛/不炸批
    import registry

    def _boom(dj, params, use_official_media_ops=False):
        def f(_x):
            raise RuntimeError("ffmpeg failed (exit 1): boom")
        return f

    monkeypatch.setattr(registry, "resolve_mapper_fn", _boom)
    steps = [{"dj_ops": "video_ffmpeg_wrapped_mapper", "category": "mapper", "params": {}}]
    r = vs.run_video_object_chain("/v/a.mp4", steps)
    assert r["status"] == "failed"                                  # 关键:隔离为 failed,不抛
    assert r["failure_code"] == vs.VIDEO_OBJ_FAIL_FFMPEG
    assert r["at_step"] == "video_ffmpeg_wrapped_mapper"


def test_video_object_stage_always_isolated_no_env_footgun():
    # 防回归:对象层永远逐行隔离——无 env 开关暗门、无列式崩批路径、始终走 run_video_object_chain
    import inspect
    src = inspect.getsource(vs.run_video_object_stage)
    assert "environ.get" not in src                                # 无 env 开关暗门
    assert "_apply_single_step" not in src                         # 列式(单片 raise 穿透 UDF 崩批)已移除
    assert "run_video_object_chain" in src                         # 始终逐行隔离


def test_video_decode_cost_reads_frames_times_pixels(tmp_path):
    av = pytest.importorskip("av")
    small = str(tmp_path / "small.mp4"); _write_video(av, small, [i * 33 for i in range(10)], wh=(64, 48))
    big = str(tmp_path / "big.mp4"); _write_video(av, big, [i * 33 for i in range(30)], wh=(128, 96))
    costs = vs._video_decode_costs([small, big, str(tmp_path / "missing.mp4")])
    assert costs[1] > costs[0] > 0
    assert costs[2] == 0.0  # unreadable: dispatched last, processed (and reported) as usual


@pytest.mark.parametrize("order", ["input", "largest_first"])
def test_object_order_only_changes_dispatch_not_survivor_order(tmp_path, monkeypatch, order):
    pytest.importorskip("daft"); lance = pytest.importorskip("lance"); pa = pytest.importorskip("pyarrow")
    rows = [{"sample_id": f"s{i}", "file_path": f"/v/{i}.mp4", "bytes": i} for i in range(12)]
    uri = str(tmp_path / "objects.lance")
    lance.write_dataset(pa.Table.from_pylist(rows), uri)
    # Reverse-of-input costs: largest_first must dispatch the last row first yet return input order.
    monkeypatch.setattr(vs, "_video_decode_costs", lambda paths: [float(i) for i in range(len(paths))])
    split_only = [s for s in SCENE_TASK_PIPELINE if s["dj_ops"] == "video_split_by_scene_mapper"]
    assert not vs.partition_video_segment_pipeline(split_only).object_steps
    survivors, _, rows_in, _, info = vs.run_video_object_stage(uri, split_only, object_order=order)
    assert rows_in == 12
    assert [s["sample_id"] for s in survivors] == [r["sample_id"] for r in rows]
    assert all("_input_order" not in s for s in survivors)
    assert info["object_order"] == order


def test_object_order_rejects_unknown_value(tmp_path):
    with pytest.raises(ValueError, match="object_order"):
        vs.run_video_object_stage(str(tmp_path / "x.lance"), SCENE_TASK_PIPELINE, object_order="random")


@pytest.mark.parametrize("order", ["input", "largest_first"])
def test_object_order_with_object_chain_restores_input_order(tmp_path, monkeypatch, order):
    pytest.importorskip("daft"); lance = pytest.importorskip("lance"); pa = pytest.importorskip("pyarrow")
    rows = [{"sample_id": f"s{i}", "file_path": f"/v/{i}.mp4", "bytes": i} for i in range(12)]
    uri = str(tmp_path / "objects.lance")
    lance.write_dataset(pa.Table.from_pylist(rows), uri)
    monkeypatch.setattr(vs, "_video_decode_costs", lambda paths: [float(i) for i in range(len(paths))])
    monkeypatch.setattr(vs, "run_video_object_chain",
                        lambda src, steps, official_media_ops=False: {"status": "ok", "path": src + ".out"})
    survivors, _, _, _, info = vs.run_video_object_stage(uri, SCENE_TASK_PIPELINE, object_order=order)
    assert [s["sample_id"] for s in survivors] == [r["sample_id"] for r in rows]
    assert [s["file_path"] for s in survivors] == [r["file_path"] + ".out" for r in rows]
    assert all("_input_order" not in s for s in survivors)
    assert info["object_stage_failures"]["n_ok"] == 12 and info["object_order"] == order
