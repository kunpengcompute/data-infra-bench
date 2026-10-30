"""golden full-mode extractor 单测：真实 Lance 回读（无 daft）+ 注入 reader 纯逻辑。

设计 验收要求的四类 full fail 端到端（extract_observed → check_golden）：
  向量维度错 / parent_id 断链 / Lance 路径缺失 / fingerprint mismatch。
真实 Lance 用 lance+pyarrow 现写现读（dev venv --system-site-packages 已装，不需 daft）。
"""
from __future__ import annotations

import pyarrow as pa
import pytest

from runner.golden_acceptance import check_golden
from runner.golden_extract import extract_observed

try:
    import lance  # noqa: F401
    _HAS_LANCE = True
except Exception:  # pragma: no cover
    _HAS_LANCE = False

_needs_lance = pytest.mark.skipif(not _HAS_LANCE, reason="需要 lance 才能真写真读")


def _contract(**kw):
    base = {"pipeline_id": "p", "required_fingerprints": ["input_fingerprint"]}
    base.update(kw)
    return base


# ---------------- 注入 reader 的纯逻辑（不碰 IO） ----------------

class _FakeView:
    def __init__(self, rows=0, fields=None, columns=None):
        self._rows = rows
        self._fields = fields or []
        self._columns = columns or {}

    def count_rows(self):
        return self._rows

    def schema(self):
        return self._fields

    def column_values(self, name):
        return self._columns[name]


def _reader_of(views):
    # 路径→view：用 str(path) 末段 basename 匹配，测试里 lance_outputs 用假路径
    def _r(path):
        key = str(path).split("/")[-1]
        if key not in views:
            raise FileNotFoundError(key)
        return views[key]
    return _r


def test_extract_vector_from_schema_ok():
    view = _FakeView(rows=10, fields=[pa.field("embedding", pa.list_(pa.float32(), 384))])
    run = {"status": "ok", "lance_outputs": {"main": "x/main.lance"}, "primary_output": "main",
           "fingerprints": {"input_fingerprint": "abc"}}
    obs = extract_observed(run, _contract(vector_columns={"embedding": 384}),
                           lance_reader=_reader_of({"main.lance": view}))
    assert obs["output_rows"] == 10
    assert obs["vector_columns"]["embedding"] == {"dim": 384, "is_fixed_size_list": True}
    assert obs["lance_readable"] is True
    assert check_golden(_contract(vector_columns={"embedding": 384},
                                  lance_outputs=["x/main.lance"]), obs) == []


def test_extract_variable_list_not_fixed_size():
    view = _FakeView(rows=3, fields=[pa.field("embedding", pa.list_(pa.float32()))])
    run = {"status": "ok", "lance_outputs": {"main": "m.lance"}, "primary_output": "main",
           "fingerprints": {"input_fingerprint": "abc"}}
    obs = extract_observed(run, _contract(vector_columns={"embedding": 384}),
                           lance_reader=_reader_of({"m.lance": view}))
    assert obs["vector_columns"]["embedding"]["is_fixed_size_list"] is False
    assert any("fixed_size_list" in e for e in
               check_golden(_contract(vector_columns={"embedding": 384}), obs))


def test_missing_parent_link_evidence_is_broken():
    # contract 要求 parent 链路，但 run manifest 未提供 parent_links → 判断链，不 silent pass
    view = _FakeView(rows=5, fields=[pa.field("parent_id", pa.large_string())])
    run = {"status": "ok", "lance_outputs": {"seg": "seg.lance"}, "primary_output": "seg",
           "fingerprints": {"input_fingerprint": "abc"}}
    obs = extract_observed(run, _contract(parent_link_checks=["seg->obj"]),
                           lance_reader=_reader_of({"seg.lance": view}))
    assert obs["parent_link_ok"] == {}
    assert any("断链" in e for e in
               check_golden(_contract(parent_link_checks=["seg->obj"]), obs))


def test_filter_counts_passthrough():
    view = _FakeView(rows=8, fields=[pa.field("text", pa.large_string())])
    run = {"status": "ok", "lance_outputs": {"main": "o.lance"}, "primary_output": "main",
           "filter_kept": 8, "filter_dropped": 2, "fingerprints": {"input_fingerprint": "abc"}}
    obs = extract_observed(run, _contract(), lance_reader=_reader_of({"o.lance": view}))
    assert obs["filter_kept"] == 8 and obs["filter_dropped"] == 2
    assert check_golden(_contract(expected_filter_effect="has_kept_and_dropped",
                                  required_columns=["text"]), obs) == []


def test_fingerprint_explicit_mismatch_fails():
    view = _FakeView(rows=4, fields=[pa.field("text", pa.large_string())])
    run = {"status": "ok", "lance_outputs": {"main": "o.lance"}, "primary_output": "main",
           "fingerprints_consistent": {"input_fingerprint": False}}
    obs = extract_observed(run, _contract(), lance_reader=_reader_of({"o.lance": view}))
    assert obs["fingerprints_ok"]["input_fingerprint"] is False
    assert any("fingerprint" in e for e in check_golden(_contract(), obs))


# ---------------- P-3 C1 派生代表帧 derived_frame（集合守恒 + 6 类负向） ----------------

_FRAME_FIELDS = [pa.field(n, pa.large_string()) for n in
                 ("frame_id", "parent_id", "source_pts", "sampling_fingerprint")] + \
                [pa.field("jpeg_bytes", pa.large_binary())]   # payload 须二进制(设计裁定 2026-07-30)
_FAIL_FIELDS = [pa.field(n, pa.large_string()) for n in
                ("segment_id", "failure_code", "sampling_fingerprint")]
_DF_SPEC = {
    "segments_output": "segments", "frames_output": "frames", "failures_output": "frame_failures",
    "frame_parent_link": "video_frames.parent_id->video_segments.segment_id",
    "payload_column": "jpeg_bytes", "payload_binary": True, "require_success_frame": True,
    "one_frame_per_valid_segment": True, "conservation_by_segment_id": True,
    "required_frame_columns": ["frame_id", "parent_id", "source_pts", "jpeg_bytes", "sampling_fingerprint"],
    "required_failure_columns": ["segment_id", "failure_code", "sampling_fingerprint"],
    "allowed_failure_codes": ["file_missing", "no_video_stream", "missing_pts", "seek_failed",
                              "empty_decode", "jpeg_encode_failed", "decode_error"],
}


def _df_observed(seg_ids, frame_parents, fail_segs, *, payloads=None, fail_codes=None,
                 frame_fields=None, fail_fields=None):
    if payloads is None:
        payloads = [b"\xff\xd8jpg" for _ in frame_parents]
    if fail_codes is None:
        fail_codes = ["seek_failed" for _ in fail_segs]
    segv = _FakeView(fields=[pa.field("segment_id", pa.large_string())],
                     columns={"segment_id": list(seg_ids)})
    frv = _FakeView(fields=frame_fields or _FRAME_FIELDS,
                    columns={"parent_id": list(frame_parents), "jpeg_bytes": list(payloads)})
    failv = _FakeView(fields=fail_fields or _FAIL_FIELDS,
                      columns={"segment_id": list(fail_segs), "failure_code": list(fail_codes)})
    run = {"status": "ok",
           "lance_outputs": {"segments": "d/segments.lance", "frames": "d/frames.lance",
                             "frame_failures": "d/frame_failures.lance"}}
    obs = extract_observed(run, _contract(derived_frame=_DF_SPEC),
                           lance_reader=_reader_of({"segments.lance": segv, "frames.lance": frv,
                                                    "frame_failures.lance": failv}))
    return obs, check_golden(_contract(derived_frame=_DF_SPEC), obs)


def _frame_errs(errs):
    # 只挑 derived_frame 相关违规(忽略最小 manifest 触发的通用 output_rows/fingerprint 检查)
    kw = ("守恒", "一段一帧", "payload", "缺列", "失败码", "断链", "成功帧", "二进制", "derived_frame")
    return [e for e in errs if any(k in e for k in kw)]


def test_derived_frame_positive_conserved():
    # 3 段:s0/s1 成功帧、s2 失败 → 守恒、一段一帧、payload 非空、码合法、链通
    obs, errs = _df_observed(["s0", "s1", "s2"], ["s0", "s1"], ["s2"])
    df = obs["derived_frame"]
    assert df["conservation_by_segment_id"] and df["one_frame_per_valid_segment"]
    assert df["payload_nonempty"] and df["frame_parent_link_ok"]
    assert _frame_errs(errs) == []   # 无 derived_frame 违规


def test_derived_frame_neg_duplicate_frame_parent():
    _, errs = _df_observed(["s0", "s1", "s2"], ["s0", "s0", "s1"], ["s2"])   # s0 重复帧
    assert any("一段一帧" in e or "守恒" in e for e in errs)


def test_derived_frame_neg_missing_segment():
    _, errs = _df_observed(["s0", "s1", "s2"], ["s0"], ["s1"])               # s2 既无帧也无失败
    assert any("守恒" in e for e in errs)


def test_derived_frame_neg_success_failure_overlap():
    _, errs = _df_observed(["s0", "s1", "s2"], ["s0", "s1"], ["s1", "s2"])   # s1 同时成功+失败
    assert any("守恒" in e for e in errs)


def test_derived_frame_neg_empty_payload():
    _, errs = _df_observed(["s0", "s1"], ["s0", "s1"], [], payloads=[b"ok", b""])  # s1 payload 空
    assert any("payload" in e for e in errs)


def test_derived_frame_neg_illegal_failure_code():
    _, errs = _df_observed(["s0", "s1"], ["s0"], ["s1"], fail_codes=["weird_code"])
    assert any("非法失败码" in e for e in errs)


def test_derived_frame_neg_broken_parent_link():
    _, errs = _df_observed(["s0", "s1", "s2"], ["s0", "s99"], ["s2"])        # s99 不在 segments
    assert any("断链" in e or "一段一帧" in e or "守恒" in e for e in errs)


def test_derived_frame_neg_no_success_frame():
    # 整批抽帧失败:全落 failures、0 成功帧 → 守恒仍成立,但 require_success_frame 拦下(设计裁定 2026-07-30)
    _, errs = _df_observed(["s0", "s1"], [], ["s0", "s1"])
    assert any("无任何成功帧" in e for e in errs)


def test_derived_frame_neg_string_payload_not_binary():
    # payload 列是非空字符串(非二进制 JPEG)→ payload_binary 拦下
    str_fields = [pa.field(n, pa.large_string()) for n in
                  ("frame_id", "parent_id", "source_pts", "jpeg_bytes", "sampling_fingerprint")]
    _, errs = _df_observed(["s0"], ["s0"], [], payloads=["not-bytes"], frame_fields=str_fields)
    assert any("非二进制" in e for e in errs)


def test_derived_frame_neg_missing_frame_column():
    bad_fields = [pa.field(n, pa.large_string()) for n in ("frame_id", "parent_id")]  # 缺 jpeg_bytes 等
    _, errs = _df_observed(["s0"], ["s0"], [], frame_fields=bad_fields)
    assert any("video_frames 缺列" in e for e in errs)


def test_derived_frame_unreadable_when_missing_table():
    # 只给 segments/frames,不给 failures → 三表不全 → 不可回读
    segv = _FakeView(fields=[pa.field("segment_id", pa.large_string())], columns={"segment_id": ["s0"]})
    frv = _FakeView(fields=_FRAME_FIELDS, columns={"parent_id": ["s0"], "jpeg_bytes": [b"x"]})
    run = {"status": "ok", "lance_outputs": {"segments": "d/segments.lance", "frames": "d/frames.lance",
                                             "frame_failures": "d/frame_failures.lance"}}
    obs = extract_observed(run, _contract(derived_frame=_DF_SPEC),
                           lance_reader=_reader_of({"segments.lance": segv, "frames.lance": frv}))
    assert obs["derived_frame"]["readable"] is False
    assert any("不可回读" in e for e in check_golden(_contract(derived_frame=_DF_SPEC), obs))


# ---------------- 真实 Lance 端到端（设计 四类 full fail） ----------------

def _write_lance(tmp_path, name, table):
    import lance
    path = tmp_path / name
    lance.write_dataset(table, str(path), mode="overwrite")
    return path


@_needs_lance
def test_real_vector_dim_ok_and_wrong(tmp_path):
    rows = 6
    emb = [[0.1] * 384 for _ in range(rows)]
    tbl = pa.table({"text": ["t"] * rows,
                    "embedding": pa.array(emb, type=pa.list_(pa.float32(), 384))})
    _write_lance(tmp_path, "main.lance", tbl)
    run = {"status": "ok", "lance_outputs": {"main": "main.lance"}, "primary_output": "main",
           "fingerprints": {"input_fingerprint": "fp"}}
    contract = _contract(vector_columns={"embedding": 384}, required_columns=["text"],
                         lance_outputs=["main.lance"])
    obs = extract_observed(run, contract, root=str(tmp_path))
    assert obs["output_rows"] == rows
    assert obs["lance_readable"] is True
    assert obs["vector_columns"]["embedding"] == {"dim": 384, "is_fixed_size_list": True}
    assert check_golden(contract, obs) == []

    # 维度错：写 16 维，声明 384 → fail
    emb16 = [[0.1] * 16 for _ in range(rows)]
    tbl16 = pa.table({"text": ["t"] * rows,
                      "embedding": pa.array(emb16, type=pa.list_(pa.float32(), 16))})
    _write_lance(tmp_path, "bad.lance", tbl16)
    run_bad = {"status": "ok", "lance_outputs": {"main": "bad.lance"}, "primary_output": "main",
               "fingerprints": {"input_fingerprint": "fp"}}
    obs_bad = extract_observed(run_bad, contract, root=str(tmp_path))
    assert any("维度" in e for e in check_golden(contract, obs_bad))


@_needs_lance
def test_real_parent_link_ok_and_broken(tmp_path):
    _write_lance(tmp_path, "obj.lance", pa.table({"id": ["a", "b", "c"]}))
    _write_lance(tmp_path, "seg.lance",
                 pa.table({"parent_id": ["a", "a", "b"], "segment_index": [0, 1, 0]}))
    run = {"status": "ok",
           "lance_outputs": {"objects": "obj.lance", "segments": "seg.lance"},
           "primary_output": "segments",
           "fingerprints": {"input_fingerprint": "fp"},
           "parent_links": [{"name": "seg->obj", "child": "segments", "child_key": "parent_id",
                             "parent": "objects", "parent_key": "id"}]}
    contract = _contract(parent_link_checks=["seg->obj"], lance_outputs=["seg.lance"])
    obs = extract_observed(run, contract, root=str(tmp_path))
    assert obs["parent_link_ok"]["seg->obj"] is True
    assert check_golden(contract, obs) == []

    # 断链：segment 引用不存在的 parent z
    _write_lance(tmp_path, "seg_bad.lance",
                 pa.table({"parent_id": ["a", "z"], "segment_index": [0, 0]}))
    run_bad = dict(run)
    run_bad["lance_outputs"] = {"objects": "obj.lance", "segments": "seg_bad.lance"}
    obs_bad = extract_observed(run_bad, contract, root=str(tmp_path))
    assert obs_bad["parent_link_ok"]["seg->obj"] is False
    assert any("断链" in e for e in check_golden(contract, obs_bad))


@_needs_lance
def test_real_lance_path_missing_fails(tmp_path):
    run = {"status": "ok", "lance_outputs": {"main": "does_not_exist.lance"},
           "primary_output": "main", "fingerprints": {"input_fingerprint": "fp"}}
    contract = _contract(lance_outputs=["does_not_exist.lance"])
    obs = extract_observed(run, contract, root=str(tmp_path))
    assert obs["lance_readable"] is False
    assert "lance_open_errors" in obs
    assert any("回读" in e for e in check_golden(contract, obs))


@_needs_lance
def test_real_columns_from_schema(tmp_path):
    _write_lance(tmp_path, "o.lance", pa.table({"text": ["x"], "lang": ["en"]}))
    run = {"status": "ok", "lance_outputs": {"main": "o.lance"}, "primary_output": "main",
           "fingerprints": {"input_fingerprint": "fp"}}
    contract = _contract(required_columns=["text", "lang"], lance_outputs=["o.lance"])
    obs = extract_observed(run, contract, root=str(tmp_path))
    assert set(["text", "lang"]) <= set(obs["columns"])
    assert check_golden(contract, obs) == []
    # 缺列：声明要 missing 列 → fail
    assert any("required column" in e for e in
               check_golden(_contract(required_columns=["missing_col"]), obs))
