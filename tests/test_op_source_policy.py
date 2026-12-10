"""op_source_policy 单测（L2）：策略表结构 + **与 14 目标态 pipeline 全覆盖交叉核对**。

关键价值：coverage 测试直接读真实 formal_pipelines + task JSON，保证退场策略表对
「实际用到的每个算子」都有条目——防止 pipeline 加了新算子却漏进策略表（审计 gap）。
"""
from __future__ import annotations

import json
import os

import pytest

from runner import op_source_policy as osp

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LEGACY = {"image_laion_clean", "audio_asr_prep", "video_clip_etl"}


def _target_pipeline_ops() -> set[str]:
    """14 目标态 pipeline（去 legacy）的全部算子名集合，从真实配置读取。"""
    fp = json.load(open(os.path.join(_REPO, "configs/pipelines/formal_pipelines.json")))
    ops: set[str] = set()
    for name in fp["pipelines"]:
        if name in _LEGACY:
            continue
        tpath = os.path.join(_REPO, "tasks", f"{name}.json")
        if not os.path.isfile(tpath):
            continue
        t = json.load(open(tpath))
        for o in (t.get("operators") or t.get("pipeline") or t.get("ops") or []):
            ops.add(o.get("dj_ops") or o.get("op") or o.get("name") if isinstance(o, dict) else o)
    return {o for o in ops if o}


# ---- 全覆盖（防审计 gap）----

def test_policy_covers_every_target_pipeline_op():
    used = _target_pipeline_ops()
    missing = sorted(used - set(osp.OP_SOURCE_POLICY))
    assert missing == [], f"这些算子出现在 pipeline 但漏在 OP_SOURCE_POLICY: {missing}"


def test_source_for_unknown_raises():
    with pytest.raises(KeyError):
        osp.source_for("nonexistent_mapper")


# ---- 新方向不变式：Daft 侧不得再以 dj_wrap 为目标 ----

def test_no_op_targets_dj_wrap_on_daft_side():
    # retire_from 可以是 dj_wrap（现状要退），但 daft 目标绝不能是 "dj_wrap"
    assert "dj_wrap" not in osp._DAFT
    # 曾被 fair_e2e 包成 DJ 的（image shape/aspect/size、text whitespace/language_id...）
    # 其 Daft 目标必须已改为 native/udf
    for op in ("image_shape_filter", "whitespace_normalization_mapper", "language_id_score_filter"):
        assert osp.daft_impl(op) in ("native", "udf")
        assert osp.source_for(op).retire_from == "dj_wrap"


# ---- daft_only 分类与审计一致（结构性无 DJ）----

def test_daft_only_set_matches_audit():
    daft_only = {k for k in osp.OP_SOURCE_POLICY if osp.is_daft_only(k)}
    # vectorize / pdf / ad / dataflow 是结构性无 DJ
    for op in ("bge_vectorize_mapper", "image_clip_vectorize_mapper",
               "pdf_parse_mapper", "h265_frame_offset_compute", "anti_join", "write_lance"):
        assert op in daft_only
    # 文本清洗类必须有 DJ 基线（不是 daft_only）
    for op in ("clean_html_mapper", "text_length_filter", "audio_nmf_snr_filter"):
        assert op not in daft_only


def test_dj_baseline_ops_are_the_comparable_set():
    base = osp.dj_baseline_ops()
    assert "clean_html_mapper" in base and "video_duration_filter" in base
    assert "write_lance" not in base and "pdf_parse_mapper" not in base


# ---- V2 待核实项显式登记 ----

def test_v2_pending_ops_registered():
    v2 = osp.v2_pending_ops()
    assert {"image_blur_mapper", "image_face_count_filter", "download_file_mapper"} <= v2


# ---- GPU 缓做项标注 ----

def test_gpu_deferred_marked():
    for op in ("image_aesthetics_filter", "video_aesthetics_filter",
               "image_text_similarity_filter", "video_captioning_from_vlm_mapper"):
        assert osp.daft_impl(op) == "gpu_deferred"
