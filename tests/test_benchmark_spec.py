"""可执行 Benchmark Spec(C2)单测:六模态代表链、未知算子失败、稳定序列化、七条全覆盖。

纯逻辑(读 task/registry/classification,不跑 daft/ffmpeg)。
"""
from __future__ import annotations

import pytest

from runner import benchmark_spec as bs


def test_full_coverage_seven_pipelines():
    allspec = bs.compile_all()
    assert allspec["n_pipelines"] == 7
    assert len(allspec["pipelines"]) == 7
    for entry in bs.load_inventory():
        spec = bs.compile_case_spec(entry["case_id"])
        assert spec["task"] == entry["task"]
        assert spec == allspec["pipelines"][spec["pipeline_id"]]
    # 每个执行算子都有来源、资源形状、层级归属(DoD)
    for spec in allspec["pipelines"].values():
        assert spec["layer"] in ("core_business", "framework_parity", "engine_best", "specialized")
        assert spec["modality"] in ("text", "audio", "video", "image", "pdf", "ad", "vector")
        assert spec["operators"], spec["pipeline_id"]
        for op in spec["operators"]:
            assert op["business_stage"] and op["micro_ops"]        # 层级归属
            assert op["resource_shape"]                            # 资源形状
            assert "daft_impl" in op["source"]                     # 来源


@pytest.mark.parametrize("pid,modality", [
    ("pipeline_text_fineweb_minhash_lsh_v1", "text"),
    ("audio_asr_prep_canonical_v1", "audio"),
    ("video_scene_split_etl_v1", "video"),
    ("pipeline_image_full_min_v2", "image"),
    ("pipeline_pdf_full_min_v1", "pdf"),
    ("pipeline_ad_video", "ad"),
])
def test_six_modality_representative(pid, modality):
    spec = bs.compile_pipeline_spec(pid)
    assert spec["modality"] == modality
    assert spec["n_operators"] == len(spec["operators"])
    # 算子按 task 顺序(order 递增、连续)
    assert [op["order"] for op in spec["operators"]] == list(range(spec["n_operators"]))
    # 结构分类复用(有 primary_axis)
    assert spec["structural"]["primary_axis"]


def test_scene_split_frame_extract_hierarchy():
    # video_extract_frames_mapper 应归 video_frame_extract 阶段、带 decode/seek/frame_encode 微标签
    spec = bs.compile_pipeline_spec("video_scene_split_etl_v1")
    fx = next(op for op in spec["operators"] if op["execution_op"] == "video_extract_frames_mapper")
    assert fx["business_stage"] == "video_frame_extract"
    assert "decode" in fx["micro_ops"] and "frame_encode" in fx["micro_ops"]


def test_unknown_op_loud_fail(monkeypatch):
    # task 里塞未知 dj_ops → 编译 loud fail(不静默放行)。只伪造目标 task,分类文件保持真实。
    import json
    from pathlib import Path

    from registry import OPERATOR_CATALOG
    assert "totally_unknown_op" not in OPERATOR_CATALOG
    _orig = Path.read_text

    def _fake(self, *a, **k):
        if self.name == "video_scene_split_etl_v1.json":
            return json.dumps({"pipeline": [{"dj_ops": "totally_unknown_op"}]})
        return _orig(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", _fake)
    with pytest.raises(KeyError):
        bs.compile_pipeline_spec("video_scene_split_etl_v1")


def test_missing_business_metadata_loud_fail(monkeypatch):
    # 某算子缺 business_stage → loud fail
    import dataclasses

    from registry import OPERATOR_CATALOG
    dj = "video_extract_frames_mapper"
    stripped = dataclasses.replace(OPERATOR_CATALOG[dj], business_stage=None, micro_ops=())
    monkeypatch.setitem(OPERATOR_CATALOG, dj, stripped)
    with pytest.raises(ValueError):
        bs.compile_pipeline_spec("video_scene_split_etl_v1")


def test_stable_serialization_deterministic():
    a = bs.to_stable_json(bs.compile_all())
    b = bs.to_stable_json(bs.compile_all())
    assert a == b                                                  # 稳定、可 diff
    # 键已排序(可 diff 友好)
    assert '"business_operator"' in a and '"n_operators"' in a


def test_unresolvable_modality_loud_fail():
    with pytest.raises(ValueError):
        bs._modality_of("something_without_modality_x")


def test_pipeline_not_in_layers_loud_fail():
    with pytest.raises(ValueError):
        bs.compile_pipeline_spec("text_web_clean")                 # legacy_debug,不在 七条


def test_attach_operator_timings_by_order_and_dj_ops():
    spec = bs.compile_pipeline_spec("video_scene_split_etl_v1")
    n = spec["n_operators"]
    # 造 timings:order 0 匹配、order 1 dj_ops 故意写错(应不挂)、其余缺
    ops = spec["operators"]
    timings = [
        {"order": 0, "dj_ops": ops[0]["execution_op"], "elapsed_s": 1.5},
        {"order": 1, "dj_ops": "wrong_op", "elapsed_s": 9.9},
    ]
    out = bs.attach_operator_timings(spec, timings)
    assert out["operators"][0]["elapsed_s"] == 1.5                 # order+dj_ops 对齐 → 挂上
    assert out["operators"][1]["elapsed_s"] is None                # dj_ops 不符 → 不错挂
    assert all(out["operators"][i]["elapsed_s"] is None for i in range(2, n))  # 缺 → None,不编造
    assert out["timings_attached"] is True
    # micro_ops 仍是标签,未被拆成耗时
    assert isinstance(out["operators"][0]["micro_ops"], list) and "elapsed_s" not in str(out["operators"][0]["micro_ops"])


def test_attach_timings_empty_is_none():
    spec = bs.compile_pipeline_spec("pipeline_pdf_full_min_v1")
    out = bs.attach_operator_timings(spec, [])
    assert out["timings_attached"] is False
    assert all(op["elapsed_s"] is None for op in out["operators"])
