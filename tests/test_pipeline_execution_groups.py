"""执行组切分（物理融合）的边界规则。

关键口径：融合是**物理执行**优化，不改变逻辑算子——9 个算子仍是 9 个算子，
只是连续的、可融合的 mapper 在运行时合成一个 UDF，减少 Ray stage 与 actor 数。

边界规则：
- filter / deduplicator 永远是硬边界（不跨越，保证过滤语义与归因）
- **确有官方 DJ 实现**的 mapper 单独成组当边界（2026-07-20 改；此前是 official_* 一开就全局
  禁用融合，过宽——官方表覆盖极少，链上多数 mapper 会回退 stand-in 却被整条禁用）
"""
from __future__ import annotations

import pytest

pytest.importorskip("daft", reason="pipeline_builder 顶层 import daft")

from runner.pipeline_builder import _pipeline_execution_groups  # noqa: E402


def _m(op):
    return {"dj_ops": op, "category": "mapper"}


def _f(op):
    return {"dj_ops": op, "category": "filter"}


def _kinds(groups):
    return [(k, [s["dj_ops"] for s in steps]) for k, steps in groups]


def test_fuse_off_keeps_every_mapper_separate():
    pipe = [_m("clean_html_mapper"), _m("clean_links_mapper"), _f("text_length_filter")]
    got = _kinds(_pipeline_execution_groups(pipe, fuse_mappers=False))
    assert got == [
        ("mapper", ["clean_html_mapper"]),
        ("mapper", ["clean_links_mapper"]),
        ("filter", ["text_length_filter"]),
    ]


def test_fuse_on_merges_consecutive_mappers():
    pipe = [_m("clean_html_mapper"), _m("clean_links_mapper"), _f("text_length_filter")]
    got = _kinds(_pipeline_execution_groups(pipe, fuse_mappers=True))
    assert got == [
        ("fused_mappers", ["clean_html_mapper", "clean_links_mapper"]),
        ("filter", ["text_length_filter"]),
    ]


def test_filter_is_hard_boundary_not_crossed():
    pipe = [_m("clean_html_mapper"), _f("text_length_filter"), _m("clean_links_mapper"),
            _m("clean_email_mapper")]
    got = _kinds(_pipeline_execution_groups(pipe, fuse_mappers=True))
    # filter 前只有单个 mapper（不成融合块），filter 后两个 mapper 才融合
    assert got == [
        ("mapper", ["clean_html_mapper"]),
        ("filter", ["text_length_filter"]),
        ("fused_mappers", ["clean_links_mapper", "clean_email_mapper"]),
    ]


def test_official_backed_mapper_is_boundary_but_rest_still_fuses():
    """核心回归：链上有官方算子时，只有它单独成组，其余仍融合（而非整条禁用）。"""
    from ops.datajuicer_official_text_ops import OFFICIAL_TEXT_MAPPERS

    assert "whitespace_normalization_mapper" in OFFICIAL_TEXT_MAPPERS, "前提变了，用例需更新"

    pipe = [_m("clean_html_mapper"), _m("clean_links_mapper"),
            _m("whitespace_normalization_mapper"),   # 官方实现 → 边界
            _m("clean_email_mapper"), _m("clean_copyright_mapper")]
    got = _kinds(_pipeline_execution_groups(
        pipe, fuse_mappers=True, official_text_ops=True))
    assert got == [
        ("fused_mappers", ["clean_html_mapper", "clean_links_mapper"]),
        ("mapper", ["whitespace_normalization_mapper"]),
        ("fused_mappers", ["clean_email_mapper", "clean_copyright_mapper"]),
    ]


def test_official_flag_off_lets_that_mapper_fuse_normally():
    """未开 official 开关时，同一个算子解析到 stand-in，可正常参与融合。"""
    pipe = [_m("clean_html_mapper"), _m("whitespace_normalization_mapper"),
            _m("clean_email_mapper")]
    got = _kinds(_pipeline_execution_groups(
        pipe, fuse_mappers=True, official_text_ops=False))
    assert got == [("fused_mappers", ["clean_html_mapper",
                                      "whitespace_normalization_mapper",
                                      "clean_email_mapper"])]


def test_logical_operator_count_is_preserved_by_fusion():
    """融合不得吞掉逻辑算子：无论开关如何，组内 step 总数恒等于原 pipeline 长度。"""
    pipe = [_m("clean_html_mapper"), _m("clean_links_mapper"),
            _m("whitespace_normalization_mapper"), _f("text_length_filter"),
            _m("clean_email_mapper")]
    for fuse in (False, True):
        for official in (False, True):
            groups = _pipeline_execution_groups(
                pipe, fuse_mappers=fuse, official_text_ops=official)
            total = sum(len(steps) for _k, steps in groups)
            assert total == len(pipe), f"fuse={fuse} official={official} 丢了算子"
