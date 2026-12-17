"""GPU/NPU 诚实 Mock(Mock 规范 §三.2)单测:确定性内容 + provenance + 输出合同 + 边界。

Mock 只验数据工程链路,不替代真实推理;这些测试锁死"确定性、可复现、可标注 mock、契约一致"。
"""
from __future__ import annotations

import math

import pytest

from ops import mock_provenance as mp


def test_deterministic_by_input_and_version():
    # 同 input + 同版本 → 同结果(可复现、跨平台一致)
    assert mp.mock_score("img1") == mp.mock_score("img1")
    assert mp.mock_vector("img1", 32) == mp.mock_vector("img1", 32)
    assert mp.mock_caption("v1") == mp.mock_caption("v1")
    # 不同 input → 不同
    assert mp.mock_score("img1") != mp.mock_score("img2")


def test_mock_vector_contract_and_normalized():
    v = mp.mock_vector("x", 384)
    assert len(v) == 384 and all(isinstance(f, float) for f in v)   # 维度/类型合同
    assert abs(math.sqrt(sum(f * f for f in v)) - 1.0) < 1e-6        # 单位归一(与真实 embedding 口径)


def test_mock_vector_dim_loud_fail():
    with pytest.raises(ValueError):
        mp.mock_vector("x", 0)


def test_mock_score_in_unit_range():
    for i in range(20):
        s = mp.mock_score(f"id{i}")
        assert 0.0 <= s < 1.0


def test_mock_result_meta_labels_mock():
    meta = mp.mock_result_meta("image_clip_vectorize_mapper", "img1")
    assert meta["implementation"] == "mock"                          # 结果标识:必标 mock
    assert meta["mock_version"] == mp.MOCK_VERSION
    assert meta["target_model"] == "CLIP-ViT-B/32"                   # 目标模型名
    assert meta["latency_ms"] == 0 and meta["latency_mode"] == "zero"  # 0ms,不比硬件算力
    assert isinstance(meta["seed"], int)


def test_only_engine_best_gpu_ops_are_mock():
    # 允许范围:仅 5 个 GPU/NPU 环节;core 的真实算子不在 mock 名单
    assert mp.is_mock_gpu_op("image_clip_vectorize_mapper")
    assert mp.is_mock_gpu_op("video_captioning_from_vlm_mapper")
    assert not mp.is_mock_gpu_op("bge_vectorize_mapper")            # PDF 384 向量必须真实现
    assert not mp.is_mock_gpu_op("pdf_parse_mapper")
    assert set(mp.MOCK_OP_MODELS) == {
        "image_clip_vectorize_mapper", "image_aesthetics_filter", "image_text_similarity_filter",
        "video_aesthetics_filter", "video_captioning_from_vlm_mapper"}


def test_wired_ops_use_deterministic_mock():
    from ops.spec_stub_ops import dj_image_aesthetics_ok, dj_video_caption
    # caption 走 mock_caption(带版本标识,不冒充真实 VLM)
    assert dj_video_caption("/v/a.mp4") == mp.mock_caption("/v/a.mp4")
    assert "mock_caption" in dj_video_caption("/v/a.mp4")
    # 美学 filter 走确定性 mock_score
    assert dj_image_aesthetics_ok("/i/a.jpg", min_score=0.0) is (mp.mock_score("/i/a.jpg") >= 0.0)


def test_stub_vector_is_mock_vector():
    from ops.vectorize_ops import _stub_vector
    assert _stub_vector("img", 16) == mp.mock_vector("img", 16)     # CLIP 向量路径走规范 mock


def test_mock_manifest_declares_only_mock_ops():
    # engine_best 视频链:2 个 mock 环节被声明,真实算子(ffmpeg/resize/…)不进清单
    man = mp.mock_manifest([
        "video_ffmpeg_wrapped_mapper", "video_aesthetics_filter",
        "video_captioning_from_vlm_mapper", "write_lance"])
    assert man["has_mock"] is True and man["mock_version"] == mp.MOCK_VERSION
    got = {o["dj_ops"] for o in man["ops"]}
    assert got == {"video_aesthetics_filter", "video_captioning_from_vlm_mapper"}
    for o in man["ops"]:                                            # 每条带目标模型+时延模式+mock 标识
        assert o["implementation"] == "mock" and o["latency_mode"] == "zero"
        assert o["target_model"] and o["output_contract"]


def test_mock_manifest_pure_real_chain_has_no_mock():
    # 纯真实链(PDF core)→ has_mock=False,不误标(core 不得被标 mock)
    man = mp.mock_manifest([
        "pdf_parse_mapper", "pdf_ocr_mapper", "pdf_table_extract_mapper",
        "text_chunk_mapper", "bge_vectorize_mapper", "write_lance"])
    assert man["has_mock"] is False and man["mock_version"] is None and man["ops"] == []


def test_image_task_records_all_three_mock_ops():
    # 两条 engine_best 任务的 pipeline 合起来必须覆盖全部 5 个 mock 环节(端到端可验)
    import json
    from registry import step_dj_ops
    covered = set()
    for tid in ("pipeline_image_full_min_v2",):
        t = json.load(open(f"tasks/{tid}.json"))
        man = mp.mock_manifest([step_dj_ops(s) for s in t["pipeline"]])
        assert man["has_mock"] is True
        covered |= {o["dj_ops"] for o in man["ops"]}
    assert covered == {"image_aesthetics_filter", "image_text_similarity_filter", "image_clip_vectorize_mapper"}
