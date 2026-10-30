"""phase-2（udf_concurrency）适用性判定的回归。

口径（设计 review 2026-07-21）：FineWeb、image_coco、ad 可跑 phase-2；image_laion 跳过（纯 filter）；
vectorize、pdf 等含 vector-emit 的等 Daft UDF 迁移。纯逻辑，.venv 可跑。
"""
from __future__ import annotations

from scripts.bench.phase2_axis import phase2_eligible, phase2_pool_count


def test_pure_filter_chain_skipped():
    # image_laion_clean：3 个 filter，无 string mapper → 跳过
    ok, reason = phase2_eligible(
        ["image_shape_filter", "image_aspect_ratio_filter", "image_size_filter"])
    assert ok is False and "并发不适用" in reason


def test_vector_emit_pipeline_skipped_pending_migration():
    # vectorize：含 bge_vectorize_mapper（vector-emit）→ 跳过等迁移
    ok, reason = phase2_eligible(
        ["whitespace_normalization_mapper", "text_length_filter", "bge_vectorize_mapper"])
    assert ok is False and "迁移" in reason


def test_mapper_bearing_pipeline_eligible():
    # image_coco：含 image_blur_mapper（string mapper）→ 适用
    ok, reason = phase2_eligible(
        ["image_shape_filter", "image_aspect_ratio_filter", "image_blur_mapper",
         "image_deduplicator", "image_face_count_filter"])
    assert ok is True and "image_blur_mapper" in reason


def test_fineweb_eligible():
    ok, _ = phase2_eligible(
        ["clean_html_mapper", "clean_links_mapper", "language_id_score_filter",
         "document_deduplicator", "text_chunk_mapper"])
    assert ok is True


def test_ad_metadata_mappers_eligible():
    # ad_nuscenes：ad_sensor_align/ad_index 是 mapper(cpu,io) 无 vector-emit → 适用
    ok, _ = phase2_eligible(["ad_sensor_align_mapper", "ad_index_mapper"])
    assert ok is True


def test_pdf_with_vector_skipped():
    ok, reason = phase2_eligible(
        ["pdf_parse_mapper", "text_chunk_mapper", "bge_vectorize_mapper"])
    assert ok is False and "迁移" in reason


def test_pool_count_equals_concurrable_mapper_count():
    # sweep 用池数×max_conc 给 ray_cpus 定天花板；每个可并发 mapper = 一个 actor 池。
    # 5 mapper + 1 filter，其中 language_id 是 model 过滤(不算) → 3 个纯 string mapper 池。
    n = phase2_pool_count(
        ["clean_html_mapper", "clean_links_mapper", "clean_email_mapper",
         "language_id_score_filter", "text_length_filter"])
    assert n == 3, n


def test_pool_count_zero_when_not_eligible():
    # 纯 filter → 0；含 vector-emit → 0（都不参与 actor 天花板）
    assert phase2_pool_count(["image_shape_filter", "image_size_filter"]) == 0
    assert phase2_pool_count(
        ["whitespace_normalization_mapper", "bge_vectorize_mapper"]) == 0
