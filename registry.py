"""
算子注册表：dj_ops → 元数据 + Python 可调用工厂。

职责：
1. OPERATOR_CATALOG：P0 文本算子业务元数据（业务算子名称 las_name 与相似度）
2. resolve_mapper_fn / resolve_filter_fn：供 pipeline_builder 与 probe_timing 调用
3. assert_pipeline_supported：跑 benchmark 前校验 task.pipeline[]

扩展新算子：在此注册 + ops/text_ops.py 实现 + task JSON pipeline 引用。
"""
from __future__ import annotations

import dataclasses as _dataclasses
import inspect
import os
from dataclasses import dataclass
from typing import Any, Callable

from ops.text_ops import (
    MAPPER_REGISTRY,
    make_character_repetition_filter,
    make_alphanumeric_filter,
    make_language_id_score_filter,
    make_text_length_filter,
    make_words_num_filter,
)
from ops.video_ops import VIDEO_FILTER_REGISTRY, VIDEO_MAPPER_REGISTRY
from ops.audio_ops import AUDIO_FILTER_REGISTRY, AUDIO_MAPPER_REGISTRY
from ops.image_ops import IMAGE_FILTER_REGISTRY, IMAGE_MAPPER_REGISTRY
from ops.spec_stub_ops import SPEC_STUB_FILTER_REGISTRY, SPEC_STUB_MAPPER_REGISTRY
from ops.vectorize_ops import VECTORIZE_MAPPER_REGISTRY

# 合并所有 mapper 注册表
_ALL_MAPPER_REGISTRY: dict[str, Callable[[str], str]] = {}
_ALL_MAPPER_REGISTRY.update(MAPPER_REGISTRY)
_ALL_MAPPER_REGISTRY.update(VIDEO_MAPPER_REGISTRY)
_ALL_MAPPER_REGISTRY.update(AUDIO_MAPPER_REGISTRY)
_ALL_MAPPER_REGISTRY.update(IMAGE_MAPPER_REGISTRY)
_ALL_MAPPER_REGISTRY.update(VECTORIZE_MAPPER_REGISTRY)
_ALL_MAPPER_REGISTRY.update(SPEC_STUB_MAPPER_REGISTRY)

_ALL_FILTER_REGISTRY: dict[str, Callable[[str], bool]] = {}
_ALL_FILTER_REGISTRY.update(VIDEO_FILTER_REGISTRY)
_ALL_FILTER_REGISTRY.update(AUDIO_FILTER_REGISTRY)
_ALL_FILTER_REGISTRY.update(IMAGE_FILTER_REGISTRY)
_ALL_FILTER_REGISTRY.update(SPEC_STUB_FILTER_REGISTRY)


@dataclass(frozen=True)
class OperatorMeta:
    """单个 dj_ops 的静态描述（不参与运行时逻辑）。"""

    dj_ops: str
    las_name: str
    category: str  # mapper | filter
    similarity: int  # 与对应业务算子的相似度 0–100
    similarity_tier: str
    resource_shape: tuple[str, ...] = ("cpu",)
    barrier: str = "none"  # 未来 stage 物化点标记
    # C2 可执行 Benchmark Spec:OperatorMeta 是唯一算子元数据源,此处扩可选字段。
    business_stage: str | None = None       # 业务阶段(clean/dedup/vectorize/transcode/segment/...)
    micro_ops: tuple[str, ...] = ()          # 微操作**可审计标签**(decode/ffmpeg_spawn/resize/model_encode/…),非独立耗时


# P0 文本算子元数据（volc_to_dj_mapping.csv 高相似度子集）
OPERATOR_CATALOG: dict[str, OperatorMeta] = {
    "clean_html_mapper": OperatorMeta(
        dj_ops="clean_html_mapper",
        las_name="html 标签移除",
        category="mapper",
        similarity=100,
        similarity_tier="等价",
    ),
    "clean_links_mapper": OperatorMeta(
        dj_ops="clean_links_mapper",
        las_name="文本链接移除",
        category="mapper",
        similarity=100,
        similarity_tier="等价",
    ),
    "whitespace_normalization_mapper": OperatorMeta(
        dj_ops="whitespace_normalization_mapper",
        las_name="空白字符标准化器",
        category="mapper",
        similarity=100,
        similarity_tier="等价",
    ),
    "punctuation_normalization_mapper": OperatorMeta(
        dj_ops="punctuation_normalization_mapper",
        las_name="特定字符替换",
        category="mapper",
        similarity=98,
        similarity_tier="等价",
    ),
    "fix_unicode_mapper": OperatorMeta(
        dj_ops="fix_unicode_mapper",
        las_name="unicode 修复",
        category="mapper",
        similarity=100,
        similarity_tier="等价",
    ),
    "clean_email_mapper": OperatorMeta(
        dj_ops="clean_email_mapper",
        las_name="Email 地址清理",
        category="mapper",
        similarity=100,
        similarity_tier="等价",
    ),
    "clean_copyright_mapper": OperatorMeta(
        dj_ops="clean_copyright_mapper",
        las_name="版权声明移除",
        category="mapper",
        similarity=100,
        similarity_tier="等价",
    ),
    "text_length_filter": OperatorMeta(
        dj_ops="text_length_filter",
        las_name="文本长度计算器",
        category="filter",
        similarity=92,
        similarity_tier="高度近似",
    ),
    "alphanumeric_filter": OperatorMeta(
        dj_ops="alphanumeric_filter",
        las_name="字符占比计算器",
        category="filter",
        similarity=92,
        similarity_tier="高度近似",
    ),
    "sentence_split_mapper": OperatorMeta(
        dj_ops="sentence_split_mapper",
        las_name="文本 chunk 切分（基于句子结构）",
        category="mapper",
        similarity=95,
        similarity_tier="等价",
    ),
    "text_chunk_mapper": OperatorMeta(
        dj_ops="text_chunk_mapper",
        las_name="文本 chunk 切分",
        category="mapper",
        similarity=90,
        similarity_tier="高度近似",
    ),
    "language_id_score_filter": OperatorMeta(
        dj_ops="language_id_score_filter",
        las_name="文本语种识别",
        category="filter",
        similarity=93,
        similarity_tier="高度近似",
    ),
    "character_repetition_filter": OperatorMeta(
        dj_ops="character_repetition_filter",
        las_name="字符重复比例过滤",
        category="filter",
        similarity=88,
        similarity_tier="高度近似",
    ),
    "words_num_filter": OperatorMeta(
        dj_ops="words_num_filter",
        las_name="词数过滤",
        category="filter",
        similarity=90,
        similarity_tier="高度近似",
    ),
    "perplexity_filter": OperatorMeta(
        dj_ops="perplexity_filter",
        las_name="困惑度过滤（KenLM，最小 stub）",
        category="filter",
        similarity=80,
        similarity_tier="stub",
        resource_shape=("cpu", "model"),
    ),
    # ── 视频算子 (DB 指定) ──
    "video_extract_frames_mapper": OperatorMeta(
        dj_ops="video_extract_frames_mapper",
        las_name="视频关键帧抽取",
        category="mapper",
        similarity=96,
        similarity_tier="等价",
    ),
    "video_resize_resolution_mapper": OperatorMeta(
        dj_ops="video_resize_resolution_mapper",
        las_name="视频分辨率调整（离线）",
        category="mapper",
        similarity=98,
        similarity_tier="等价",
    ),
    "video_ffmpeg_wrapped_mapper": OperatorMeta(
        dj_ops="video_ffmpeg_wrapped_mapper",
        las_name="视频 FFmpeg 通用处理（拼接/去音轨）",
        category="mapper",
        similarity=86,
        similarity_tier="高度近似",
    ),
    "video_split_by_key_frame_mapper": OperatorMeta(
        dj_ops="video_split_by_key_frame_mapper",
        las_name="视频片段切分（关键帧）",
        category="mapper",
        similarity=98,
        similarity_tier="等价",
    ),
    "video_split_by_scene_mapper": OperatorMeta(
        dj_ops="video_split_by_scene_mapper",
        las_name="视频分镜",
        category="mapper",
        similarity=96,
        similarity_tier="等价",
    ),
    "video_split_by_duration_mapper": OperatorMeta(
        dj_ops="video_split_by_duration_mapper",
        las_name="视频按时长切分",
        category="mapper",
        similarity=94,
        similarity_tier="高度近似",
    ),
    "video_duration_filter": OperatorMeta(
        dj_ops="video_duration_filter",
        las_name="视频时长过滤",
        category="filter",
        similarity=92,
        similarity_tier="高度近似",
    ),
    "video_resolution_filter": OperatorMeta(
        dj_ops="video_resolution_filter",
        las_name="视频分辨率过滤",
        category="filter",
        similarity=92,
        similarity_tier="高度近似",
    ),
    "video_motion_score_filter": OperatorMeta(
        dj_ops="video_motion_score_filter",
        las_name="视频运动分过滤",
        category="filter",
        similarity=70,
        similarity_tier="近似",
    ),
    "video_aesthetics_filter": OperatorMeta(
        dj_ops="video_aesthetics_filter",
        las_name="视频美学过滤（GPU，最小 stub）",
        category="filter",
        similarity=0,
        similarity_tier="GPU/stub",
        resource_shape=("gpu", "model"),
    ),
    "video_captioning_from_vlm_mapper": OperatorMeta(
        dj_ops="video_captioning_from_vlm_mapper",
        las_name="视频 VLM Caption（GPU，最小 stub）",
        category="mapper",
        similarity=0,
        similarity_tier="GPU/stub",
        resource_shape=("gpu", "model"),
    ),
    # ── 音频算子 (DB 指定) ──
    "audio_ffmpeg_wrapped_mapper": OperatorMeta(
        dj_ops="audio_ffmpeg_wrapped_mapper",
        las_name="音频 FFmpeg 通用处理（拼接/转码/切分）",
        category="mapper",
        similarity=88,
        similarity_tier="高度近似",
    ),
    "audio_duration_filter": OperatorMeta(
        dj_ops="audio_duration_filter",
        las_name="音频时长过滤",
        category="filter",
        similarity=92,
        similarity_tier="高度近似",
    ),
    "audio_nmf_snr_filter": OperatorMeta(
        dj_ops="audio_nmf_snr_filter",
        las_name="音频信噪比过滤",
        category="filter",
        similarity=65,
        similarity_tier="近似",
    ),
    # ── 图像算子 (spec 2026.06-5) ──
    "image_shape_filter": OperatorMeta(
        dj_ops="image_shape_filter",
        las_name="图像尺寸过滤",
        category="filter",
        similarity=92,
        similarity_tier="高度近似",
    ),
    "image_aspect_ratio_filter": OperatorMeta(
        dj_ops="image_aspect_ratio_filter",
        las_name="图像宽高比过滤",
        category="filter",
        similarity=92,
        similarity_tier="高度近似",
    ),
    "image_size_filter": OperatorMeta(
        dj_ops="image_size_filter",
        las_name="图像文件大小过滤",
        category="filter",
        similarity=92,
        similarity_tier="高度近似",
    ),
    "image_blur_mapper": OperatorMeta(
        dj_ops="image_blur_mapper",
        las_name="图像模糊检测",
        category="mapper",
        similarity=80,
        similarity_tier="近似",
    ),
    "image_face_count_filter": OperatorMeta(
        dj_ops="image_face_count_filter",
        las_name="图像人脸数量过滤",
        category="filter",
        similarity=80,
        similarity_tier="近似",
    ),
    "download_file_mapper": OperatorMeta(
        dj_ops="download_file_mapper",
        las_name="URL/文件物化（最小 stub）",
        category="mapper",
        similarity=70,
        similarity_tier="stub",
        resource_shape=("cpu", "io"),
    ),
    "image_aesthetics_filter": OperatorMeta(
        dj_ops="image_aesthetics_filter",
        las_name="图像美学过滤（GPU，最小 stub）",
        category="filter",
        similarity=0,
        similarity_tier="GPU/stub",
        resource_shape=("gpu", "model"),
    ),
    "image_text_similarity_filter": OperatorMeta(
        dj_ops="image_text_similarity_filter",
        las_name="图文相似度过滤（GPU，最小 stub）",
        category="filter",
        similarity=0,
        similarity_tier="GPU/stub",
        resource_shape=("gpu", "model"),
    ),
    "image_clip_vectorize_mapper": OperatorMeta(
        dj_ops="image_clip_vectorize_mapper",
        las_name="图像 CLIP 向量化（GPU，最小 stub）",
        category="mapper",
        similarity=0,
        similarity_tier="GPU/stub",
        resource_shape=("gpu", "model"),
    ),
    # ── 向量化 (业务链末步，Daft 栈专属；DJ 核心无对应算子) ──
    "vectorize_mapper": OperatorMeta(
        dj_ops="vectorize_mapper",
        las_name="文本向量化（句向量 embedding）",
        category="mapper",
        similarity=0,
        similarity_tier="Daft专属（DJ核心无对应）",
        resource_shape=("cpu", "model"),
    ),
    "bge_vectorize_mapper": OperatorMeta(
        dj_ops="bge_vectorize_mapper",
        las_name="文本/PDF BGE 向量化（GPU，最小 stub）",
        category="mapper",
        similarity=0,
        similarity_tier="GPU/stub",
        resource_shape=("gpu", "model"),
    ),
    "pdf_parse_mapper": OperatorMeta(
        dj_ops="pdf_parse_mapper",
        las_name="PDF 文本解析（最小 stub）",
        category="mapper",
        similarity=0,
        similarity_tier="stub",
        resource_shape=("cpu", "io"),
    ),
    "pdf_ocr_mapper": OperatorMeta(
        dj_ops="pdf_ocr_mapper",
        las_name="PDF OCR（最小 stub）",
        category="mapper",
        similarity=0,
        similarity_tier="stub",
        resource_shape=("cpu", "io"),
    ),
    "pdf_table_extract_mapper": OperatorMeta(
        dj_ops="pdf_table_extract_mapper",
        las_name="PDF 表格抽取（最小 stub）",
        category="mapper",
        similarity=0,
        similarity_tier="stub",
        resource_shape=("cpu", "io"),
    ),
    "ad_sensor_align_mapper": OperatorMeta(
        dj_ops="ad_sensor_align_mapper",
        las_name="nuScenes 多传感器对齐（最小 stub）",
        category="mapper",
        similarity=0,
        similarity_tier="stub",
        resource_shape=("cpu", "io"),
    ),
    "ad_index_mapper": OperatorMeta(
        dj_ops="ad_index_mapper",
        las_name="nuScenes 索引/分片（最小 stub）",
        category="mapper",
        similarity=0,
        similarity_tier="stub",
        resource_shape=("cpu", "io"),
    ),
    # ── 去重 (全局 barrier；DJ 有原生 Deduplicator) ──
    "document_deduplicator": OperatorMeta(
        dj_ops="document_deduplicator",
        las_name="文档精确去重",
        category="deduplicator",
        similarity=95,
        similarity_tier="高度近似",
        barrier="exact_dedup",
    ),
    "document_minhash_deduplicator": OperatorMeta(
        dj_ops="document_minhash_deduplicator",
        las_name="文档 MinHash 近似去重",
        category="deduplicator",
        similarity=85,
        similarity_tier="近似",
        barrier="minhash_dedup",
    ),
    "image_deduplicator": OperatorMeta(
        dj_ops="image_deduplicator",
        las_name="图像精确/近重复去重",
        category="deduplicator",
        similarity=88,
        similarity_tier="近似",
        resource_shape=("cpu", "io"),
        barrier="image_dedup",
    ),
    # ── 结构算子 (Daft 原生；DJ 无单算子对应，spec 标 NULL) ──
    "explode": OperatorMeta(
        dj_ops="explode",
        las_name="行展开（一行→多行）",
        category="structural",
        similarity=100,
        similarity_tier="等价",
        resource_shape=("cpu", "io"),
        barrier="explode",
    ),
    # ── 入湖 sink (Daft/Lance SDK；DJ 无对应，spec 标 NULL=write_lance) ──
    "write_lance": OperatorMeta(
        dj_ops="write_lance",
        las_name="写回 Lance（manifest checkpoint / 入湖）",
        category="sink",
        similarity=100,
        similarity_tier="等价",
        resource_shape=("cpu", "io"),
        barrier="lance_sink",
    ),
    # ── Join (Daft 原生；X-1 增量 checkpoint anti-join，spec 标 NULL) ──
    "anti_join": OperatorMeta(
        dj_ops="anti_join",
        las_name="反连接（过滤已处理样本）",
        category="join",
        similarity=100,
        similarity_tier="等价",
        resource_shape=("cpu", "io"),
        barrier="anti_join",
    ),
    # AD 样本索引对齐：left-join 列式 nuScenes 索引表 → 组装 ad_index_json。
    # 替代 ad_sensor_align_mapper 的逐行 7GB dict 查（反扩展修复）。Daft only。
    "ad_index_lookup_join": OperatorMeta(
        dj_ops="ad_index_lookup_join",
        las_name="样本索引对齐（left-join 列式 nuScenes 索引）",
        category="join",
        similarity=100,
        similarity_tier="等价",
        resource_shape=("cpu", "io"),
        barrier="ad_index_lookup_join",
    ),
}

# PDF 三个抽取算子早已是真实现（pdfplumber / tesseract），元数据描述随之更正。
for _dj, _las in (("pdf_parse_mapper", "PDF 文本层解析（pdfplumber 行级块）"),
                  ("pdf_ocr_mapper", "PDF OCR 兜底（pdf2image + tesseract 带坐标）"),
                  ("pdf_table_extract_mapper", "PDF 表格检测与抽取（pdfplumber find_tables）")):
    OPERATOR_CATALOG[_dj] = _dataclasses.replace(OPERATOR_CATALOG[_dj], las_name=_las,
                                                 similarity_tier="Daft专属（DJ核心无对应）")


def _daft_only(dj_ops: str, las_name: str, category: str,
               resource_shape: tuple[str, ...] = ("cpu", "io")) -> OperatorMeta:
    return OperatorMeta(dj_ops=dj_ops, las_name=las_name, category=category, similarity=0,
                        similarity_tier="Daft专属（DJ核心无对应）", resource_shape=resource_shape)


# 两层 / 分阶段执行器里的算子（音频切分、AD 视频处理、Lance 向量检索）。category 与各任务声明一致
# （assert_pipeline_supported 逐步核对）。实现绑定见文末 OP_IMPLS。
for _m in (
    _daft_only("audio_segment_mapper", "音频按切分规格物理切段（ffmpeg）", "fanout"),
    # AD 构建与入湖（A–E）
    _daft_only("nusc_h265_rosbag_build", "nuScenes 原图 → H.265 → rosbag 构建", "source", ("cpu", "encode", "io")),
    _daft_only("rosbag_manifest_read", "rosbag 清单读取（冻结 bag 清单）", "source"),
    _daft_only("rosbag_topic_extract", "rosbag 相机 topic 解包（每帧一行）", "mapper"),
    _daft_only("h265_nal_parse", "H.265 NAL 起始码切分与类型判定", "mapper"),
    _daft_only("h265_frame_offset_compute", "H.265 帧序号、offset 与 GOP 起止", "mapper"),
    _daft_only("h265_frame_offset_index", "H.265 帧 offset 索引（旧任务名）", "mapper"),
    _daft_only("h265_stream_assemble", "按流拼 Annex-B 码流与 sha256", "aggregate"),
    _daft_only("video_frame_quality_join", "帧表 join sample_data 与质量失败码", "join"),
    # AD 视频处理（F–I）
    _daft_only("ad_video_request_builder", "多相机历史请求生成（r1/r2/t10）", "mapper"),
    _daft_only("ad_video_rt10_sampling", "随机 clip × 10 Hz 时间格请求采样（rt10）", "mapper"),
    _daft_only("ad_video_media_reference_import", "引擎 media-reference 表导入（计时外）", "source"),
    _daft_only("ad_video_frame_lookup_join", "请求 ⋈ 帧索引", "join"),
    _daft_only("ad_video_gop_deduplicate", "批内 (stream, GOP) 去重", "aggregate"),
    _daft_only("ad_video_adjacent_gop_coalesce", "同批同流相邻 GOP 区间合并", "window"),
    _daft_only("ad_video_pyav_b1_decode", "PyAV 逐目标 GOP 区间解码（B1 旧路线）", "udf", ("cpu", "decode")),
    _daft_only("ad_video_pyav_b2_decode", "PyAV 唯一 GOP 解码（B2 对照）", "udf", ("cpu", "decode")),
    _daft_only("ad_video_pyav_seq_decode", "PyAV 从流起点顺序解码（无索引对照）", "udf", ("cpu", "decode")),
    _daft_only("ad_video_media_engine_decode", "Lance 动态库引擎 read_frames_batch 解码", "udf", ("cpu", "decode")),
    _daft_only("ad_video_b1_container_build", "B1 容器准备（stream.bin 封装 CFR MP4，计时外）", "source"),
    _daft_only("ad_video_b1_container_decode", "B1 维护者 Lance + PyAV seek 解码", "udf", ("cpu", "decode")),
    _daft_only("ad_video_worker_tensor_assemble", "公共缩放 + worker 内张量组装", "udf", ("cpu", "resize")),
    _daft_only("ad_video_tensor_assemble", "driver 上 NumPy 张量组装（停表点）", "mapper"),
    # Lance 向量检索
    _daft_only("lance_vector_index_build", "Lance 向量索引构建（IVF 系列）", "stage", ("cpu", "memory")),
    _daft_only("lance_vector_search", "Lance 向量检索（nprobes 扫描、召回与端到端）", "stage", ("cpu", "memory")),
):
    OPERATOR_CATALOG[_m.dj_ops] = _m


# ── C2 可执行 Benchmark Spec:业务阶段 + 微操作标签──
# 微操作是**可审计标签**(不是独立耗时);business_stage 是粗粒度业务阶段。合并进 OperatorMeta(唯一源),
# 不新建第二套注册表。缺此表的 dj_ops → spec 编译时 loud fail(见 runner/benchmark_spec.py)。
_BUSINESS_META: dict[str, tuple[str, tuple[str, ...]]] = {
    # text 清洗/规范/切分
    "clean_html_mapper": ("text_clean", ("regex", "strip_markup")),
    "clean_links_mapper": ("text_clean", ("regex",)),
    "clean_email_mapper": ("text_clean", ("regex",)),
    "clean_copyright_mapper": ("text_clean", ("regex",)),
    "fix_unicode_mapper": ("text_normalize", ("unicode_normalize",)),
    "whitespace_normalization_mapper": ("text_normalize", ("whitespace",)),
    "punctuation_normalization_mapper": ("text_normalize", ("punctuation",)),
    "sentence_split_mapper": ("text_segment", ("sentence_split",)),
    "text_chunk_mapper": ("text_segment", ("chunk",)),
    # text 过滤
    "text_length_filter": ("text_filter", ("filter_predicate", "length")),
    "alphanumeric_filter": ("text_filter", ("filter_predicate", "char_ratio")),
    "character_repetition_filter": ("text_filter", ("filter_predicate", "ngram")),
    "words_num_filter": ("text_filter", ("filter_predicate", "word_count")),
    "language_id_score_filter": ("text_filter", ("model_encode", "filter_predicate", "lang_id")),
    "perplexity_filter": ("text_filter", ("model_encode", "filter_predicate", "perplexity")),
    # text 去重 / join
    "document_deduplicator": ("text_dedup", ("hash", "exact_dedup", "hash_shuffle")),
    "document_minhash_deduplicator": ("text_dedup", ("minhash", "hash_shuffle")),
    "anti_join": ("join", ("join_shuffle", "hash_shuffle")),
    # 向量化
    "vectorize_mapper": ("vectorize", ("model_encode", "vector_emit")),
    "bge_vectorize_mapper": ("vectorize", ("model_encode", "vector_emit")),
    "image_clip_vectorize_mapper": ("vectorize", ("image_decode", "model_encode", "vector_emit")),
    # audio
    "audio_ffmpeg_wrapped_mapper": ("audio_transcode", ("ffmpeg_spawn", "decode", "transcode")),
    "audio_duration_filter": ("audio_filter", ("ffprobe", "filter_predicate", "duration")),
    "audio_nmf_snr_filter": ("audio_filter", ("decode", "snr", "filter_predicate")),
    # video 转码/切分/抽帧/过滤/打分
    "video_ffmpeg_wrapped_mapper": ("video_transcode", ("ffmpeg_spawn", "decode", "transcode")),
    "video_resize_resolution_mapper": ("video_transcode", ("ffmpeg_spawn", "decode", "resize")),
    "video_split_by_scene_mapper": ("video_segment", ("ffmpeg_spawn", "decode", "scene_detect")),
    "video_split_by_duration_mapper": ("video_segment", ("ffmpeg_spawn", "segment_slice")),
    "video_split_by_key_frame_mapper": ("video_segment", ("ffmpeg_spawn", "keyframe_slice")),
    "video_extract_frames_mapper": ("video_frame_extract", ("decode", "seek", "frame_encode")),
    "video_duration_filter": ("video_filter", ("ffprobe", "filter_predicate", "duration")),
    "video_resolution_filter": ("video_filter", ("ffprobe", "filter_predicate", "resolution")),
    "video_motion_score_filter": ("video_filter", ("decode", "motion", "filter_predicate")),
    "video_aesthetics_filter": ("video_score", ("decode", "model_encode", "filter_predicate")),
    "video_captioning_from_vlm_mapper": ("video_caption", ("decode", "model_encode", "vlm")),
    # image
    "image_size_filter": ("image_filter", ("image_decode", "filter_predicate", "size")),
    "image_shape_filter": ("image_filter", ("image_decode", "filter_predicate", "shape")),
    "image_aspect_ratio_filter": ("image_filter", ("image_decode", "filter_predicate", "aspect")),
    "image_face_count_filter": ("image_filter", ("image_decode", "face_detect", "filter_predicate")),
    "image_blur_mapper": ("image_transform", ("image_decode", "blur")),
    "image_deduplicator": ("image_dedup", ("image_decode", "phash", "hash_shuffle")),
    "image_aesthetics_filter": ("image_score", ("image_decode", "model_encode", "filter_predicate")),
    "image_text_similarity_filter": ("image_score", ("image_decode", "model_encode", "filter_predicate")),
    # pdf
    "pdf_parse_mapper": ("pdf_parse", ("pdf_parse", "io")),
    "pdf_ocr_mapper": ("pdf_ocr", ("ocr", "io")),
    "pdf_table_extract_mapper": ("pdf_table", ("table_extract", "io")),
    # ad
    "ad_index_mapper": ("ad_index", ("index_build", "io")),
    "ad_sensor_align_mapper": ("ad_align", ("sensor_align", "io")),
    "ad_index_lookup_join": ("ad_join", ("index_lookup", "join_shuffle", "io")),
    # audio 切分
    "audio_segment_mapper": ("audio_segment", ("ffmpeg_spawn", "segment_slice")),
    # ad video 构建 / 入湖 / 视频处理
    "nusc_h265_rosbag_build": ("ad_build", ("image_decode", "h265_encode", "rosbag_write")),
    "rosbag_manifest_read": ("ad_ingest", ("manifest_read", "io")),
    "rosbag_topic_extract": ("ad_ingest", ("rosbag_parse", "io")),
    "h265_nal_parse": ("ad_ingest", ("nal_parse",)),
    "h265_frame_offset_compute": ("ad_ingest", ("window_scan", "offset_index")),
    "h265_frame_offset_index": ("ad_ingest", ("window_scan", "offset_index")),
    "h265_stream_assemble": ("ad_ingest", ("list_agg", "stream_write", "hash")),
    "video_frame_quality_join": ("ad_ingest", ("join_shuffle", "filter_predicate")),
    "ad_video_request_builder": ("ad_request", ("request_plan",)),
    "ad_video_rt10_sampling": ("ad_request", ("request_plan", "random_sample")),
    "ad_video_media_reference_import": ("ad_media_prep", ("media_import", "io")),
    "ad_video_frame_lookup_join": ("ad_lookup", ("join_shuffle", "index_lookup")),
    "ad_video_gop_deduplicate": ("ad_gop_plan", ("hash_shuffle", "dedup")),
    "ad_video_adjacent_gop_coalesce": ("ad_gop_plan", ("window_scan", "range_merge")),
    "ad_video_pyav_b1_decode": ("ad_decode", ("blob_read", "h265_decode")),
    "ad_video_pyav_b2_decode": ("ad_decode", ("blob_read", "h265_decode")),
    "ad_video_pyav_seq_decode": ("ad_decode", ("blob_read", "h265_decode")),
    "ad_video_media_engine_decode": ("ad_decode", ("blob_read", "h265_decode", "native_engine")),
    "ad_video_b1_container_build": ("ad_media_prep", ("ffmpeg_spawn", "mux", "io")),
    "ad_video_b1_container_decode": ("ad_decode", ("blob_read", "demux", "h265_decode")),
    "ad_video_worker_tensor_assemble": ("ad_tensor", ("swscale_resize", "tensor_copy")),
    "ad_video_tensor_assemble": ("ad_tensor", ("tensor_copy",)),
    # Lance 向量检索
    "lance_vector_index_build": ("vector_index", ("kmeans", "quantize", "lance_write")),
    "lance_vector_search": ("vector_search", ("ann_search", "rerank", "recall_eval")),
    # 摄入 / fanout / sink
    "download_file_mapper": ("ingest", ("download_io",)),
    "explode": ("fanout", ("explode_fanout", "hash_shuffle")),
    "write_lance": ("sink", ("lance_write", "io")),
}
# 合并进 OperatorMeta(frozen → replace);业务元数据落在唯一源上,不另起注册表。
for _dj, (_stage, _micro) in _BUSINESS_META.items():
    if _dj in OPERATOR_CATALOG:
        OPERATOR_CATALOG[_dj] = _dataclasses.replace(
            OPERATOR_CATALOG[_dj], business_stage=_stage, micro_ops=_micro)


def _PDF_REAL_REGISTRY():
    from ops.pdf_ops import PDF_REAL_MAPPER_REGISTRY
    return PDF_REAL_MAPPER_REGISTRY


def _AD_REAL_REGISTRY():
    from ops.ad_ops import AD_REAL_MAPPER_REGISTRY
    return AD_REAL_MAPPER_REGISTRY


def _real_op_active(dj_ops: str, env_var: str) -> bool:
    """D2：该真实算子是否生效。默认**跟随 op_source_policy**（非 stub → 真实现）；
    env_var=0 强制占位（smoke 逃生口）、=1 强制真（覆盖 policy）。"""
    override = os.environ.get(env_var)
    if override == "0":
        return False
    if override == "1":
        return True
    from runner.op_source_policy import is_stub_op
    return not is_stub_op(dj_ops)


# 真实现仅由 official DJ 提供的算子（重模型，无法 native/udf 复刻）：perplexity=sentencepiece+KenLM。
# policy 收口(非 stub)后走 official 真实现，缺模型 loud fail，独立于 use_official 全局开关。
_OFFICIAL_ONLY_REAL_FILTERS = frozenset({"perplexity_filter"})

# Daft 文本 pipeline 逐行解析的文本 filter（resolve_filter_fn 的文本分支 + 仅官方版为真的 filter）。
# golden 据此要求正式 Daft 结果对这些 filter 带完整的运行期记录（filter_execution）。
TEXT_FILTER_OPS = frozenset({
    "text_length_filter", "alphanumeric_filter", "language_id_score_filter",
    "character_repetition_filter", "words_num_filter",
}) | _OFFICIAL_ONLY_REAL_FILTERS


def _bind_params(base: Callable[..., Any], params: dict[str, Any] | None) -> Callable[[str], Any]:
    p = params or {}
    if not p:
        return base
    sig = inspect.signature(base)
    accepts_kwargs = any(
        prm.kind == inspect.Parameter.VAR_KEYWORD for prm in sig.parameters.values()
    )
    if accepts_kwargs:
        bound = dict(p)
    else:
        bound = {k: v for k, v in p.items() if k in sig.parameters}
    if not bound:
        return base

    def _fn(s: str, _base: Callable[..., Any] = base, _kw: dict[str, Any] = bound) -> Any:
        return _base(s, **_kw)

    # 记录被绑定的真实实现，供结果记录和桩检查追溯。不用 __wrapped__：inspect.signature 会顺着它
    # 拿到 base 的签名，UDF 包装据签名识别参数时就不再是单参函数。
    _fn.volc_bound_impl = base
    return _fn


def resolve_filter_fn(
    dj_ops: str,
    params: dict[str, Any] | None,
    *,
    use_official_text_ops: bool = False,
    use_official_media_ops: bool = False,
) -> Callable[[str], bool]:
    """根据 dj_ops 与 task 中的 params 构造 filter  Callable[str, bool]。"""
    p = params or {}
    # D2：perplexity 等"真实现仅 official 版"的算子——policy 收口后走真实现（KenLM，缺模型 loud
    # fail），独立于 use_official 全局开关。env VOLC_REAL_TEXT_OPS=0 强制占位(smoke)、=1 强制真。
    if dj_ops in _OFFICIAL_ONLY_REAL_FILTERS and _real_op_active(dj_ops, "VOLC_REAL_TEXT_OPS"):
        from ops.datajuicer_official_text_ops import OFFICIAL_TEXT_FILTERS

        return _bind_params(OFFICIAL_TEXT_FILTERS[dj_ops], p)
    if use_official_text_ops:
        from ops.datajuicer_official_text_ops import OFFICIAL_TEXT_FILTERS

        if dj_ops in OFFICIAL_TEXT_FILTERS:
            return _bind_params(OFFICIAL_TEXT_FILTERS[dj_ops], p)
    if use_official_media_ops:
        from ops.datajuicer_official_media_ops import OFFICIAL_MEDIA_FILTERS

        if dj_ops in OFFICIAL_MEDIA_FILTERS:
            return _bind_params(OFFICIAL_MEDIA_FILTERS[dj_ops], p)
    if dj_ops == "text_length_filter":
        return make_text_length_filter(
            min_len=int(p.get("min_len", 5)),
            max_len=int(p.get("max_len", 100_000)),
        )
    if dj_ops == "alphanumeric_filter":
        return make_alphanumeric_filter(min_ratio=float(p.get("min_ratio", 0.3)))
    if dj_ops == "language_id_score_filter":
        return make_language_id_score_filter(
            lang=p.get("lang"),
            min_score=float(p.get("min_score", 0.8)),
        )
    if dj_ops == "character_repetition_filter":
        return make_character_repetition_filter(
            max_ratio=float(p.get("max_ratio", 0.6)),
            ngram=int(p.get("ngram", 1)),
        )
    if dj_ops == "words_num_filter":
        return make_words_num_filter(
            min_num=int(p.get("min_num", 1)),
            max_num=int(p.get("max_num", 100_000)),
        )
    if dj_ops in _ALL_FILTER_REGISTRY:
        return _bind_params(_ALL_FILTER_REGISTRY[dj_ops], p)
    raise KeyError(f"Unknown filter dj_ops: {dj_ops}")


def resolve_mapper_fn(
    dj_ops: str,
    params: dict[str, Any] | None = None,
    *,
    use_official_text_ops: bool = False,
    use_official_media_ops: bool = False,
) -> Callable[[str], str]:
    """
    返回 mapper Callable[str, str]（覆盖文本/视频/音频全部算子）。

    与 resolve_filter_fn 对称：若提供 params，则将其作为关键字参数绑定到 base
    函数（仅传 base 签名实际接受的键，未知键忽略），使视频/音频算子的
    分辨率、采样、阈值等参数真正生效。无 params 时返回原始函数（零开销）。
    """
    if use_official_text_ops:
        from ops.datajuicer_official_text_ops import OFFICIAL_TEXT_MAPPERS

        if dj_ops in OFFICIAL_TEXT_MAPPERS:
            return _bind_params(OFFICIAL_TEXT_MAPPERS[dj_ops], params)
    if use_official_media_ops:
        from ops.datajuicer_official_media_ops import OFFICIAL_MEDIA_MAPPERS

        if dj_ops in OFFICIAL_MEDIA_MAPPERS:
            return _bind_params(OFFICIAL_MEDIA_MAPPERS[dj_ops], params)
    # D2：PDF/AD 真实算子改**策略驱动**（op_source_policy 非 stub → 用真实现，缺依赖/数据 loud fail）。
    # pdf_parse/ocr/table + ad_* 均已收口(policy udf) → 默认真（非 stub）。三个 PDF 真算子之间
    # 走 JSON envelope 串正文/OCR 文本（见 ops/pdf_ops.py，杜绝 OCR 结果被丢弃）。
    # env `VOLC_REAL_{PDF,AD}_OPS=0` 强制占位（smoke 逃生口）、`=1` 强制真（覆盖 policy）。
    if dj_ops in _PDF_REAL_REGISTRY() and _real_op_active(dj_ops, "VOLC_REAL_PDF_OPS"):
        return _bind_params(_PDF_REAL_REGISTRY()[dj_ops], params)
    if dj_ops in _AD_REAL_REGISTRY() and _real_op_active(dj_ops, "VOLC_REAL_AD_OPS"):
        return _bind_params(_AD_REAL_REGISTRY()[dj_ops], params)
    if dj_ops not in _ALL_MAPPER_REGISTRY:
        raise KeyError(f"Unknown mapper dj_ops: {dj_ops}. Known: {sorted(_ALL_MAPPER_REGISTRY)}")
    base = _ALL_MAPPER_REGISTRY[dj_ops]
    return _bind_params(base, params)


def assert_pipeline_supported(pipeline: list[dict[str, Any]]) -> None:
    """校验 pipeline 每步 dj_ops 已注册且 category 与 catalog 一致。"""
    for step in pipeline:
        dj_ops = step.get("dj_ops") or _dj_ops_from_op_id(step.get("op_id", ""))
        if not dj_ops:
            raise ValueError(f"Pipeline step missing dj_ops/op_id: {step}")
        if dj_ops not in OPERATOR_CATALOG:
            raise KeyError(
                f"dj_ops '{dj_ops}' not in registry catalog. "
                f"Supported: {sorted(OPERATOR_CATALOG)}"
            )
        meta = OPERATOR_CATALOG[dj_ops]
        declared = step.get("category", meta.category)
        if declared != meta.category:
            raise ValueError(
                f"Step category mismatch for {dj_ops}: declared={declared}, catalog={meta.category}"
            )


def _dj_ops_from_op_id(op_id: str) -> str:
    """
    兼容 LAS 风格 op_id，如 text/clean_html@1 → clean_html_mapper。

    若已是 *_mapper / *_filter 后缀则原样返回。
    """
    if not op_id:
        return ""
    name = op_id.split("/")[-1].split("@")[0]
    mapping = {
        "clean_html": "clean_html_mapper",
        "clean_links": "clean_links_mapper",
        "whitespace_normalization": "whitespace_normalization_mapper",
        "clean_email": "clean_email_mapper",
        "clean_copyright": "clean_copyright_mapper",
        "text_length": "text_length_filter",
        "alphanumeric": "alphanumeric_filter",
        "fix_unicode": "fix_unicode_mapper",
        "punctuation_normalization": "punctuation_normalization_mapper",
        "sentence_split": "sentence_split_mapper",
        "text_chunk": "text_chunk_mapper",
        "language_id_score": "language_id_score_filter",
        "character_repetition": "character_repetition_filter",
        "words_num": "words_num_filter",
        "perplexity": "perplexity_filter",
        "vectorize": "vectorize_mapper",
        "bge_vectorize": "bge_vectorize_mapper",
        "video_extract_frames": "video_extract_frames_mapper",
        "video_resize_resolution": "video_resize_resolution_mapper",
        "video_ffmpeg_wrapped": "video_ffmpeg_wrapped_mapper",
        "video_split_by_key_frame": "video_split_by_key_frame_mapper",
        "video_split_by_scene": "video_split_by_scene_mapper",
        "video_split_by_duration": "video_split_by_duration_mapper",
        "video_duration": "video_duration_filter",
        "video_resolution": "video_resolution_filter",
        "video_motion_score": "video_motion_score_filter",
        "video_aesthetics": "video_aesthetics_filter",
        "video_captioning_from_vlm": "video_captioning_from_vlm_mapper",
        "audio_ffmpeg_wrapped": "audio_ffmpeg_wrapped_mapper",
        "audio_duration": "audio_duration_filter",
        "audio_nmf_snr": "audio_nmf_snr_filter",
        "image_shape": "image_shape_filter",
        "image_aspect_ratio": "image_aspect_ratio_filter",
        "image_size": "image_size_filter",
        "image_blur": "image_blur_mapper",
        "image_face_count": "image_face_count_filter",
        "download_file": "download_file_mapper",
        "image_aesthetics": "image_aesthetics_filter",
        "image_text_similarity": "image_text_similarity_filter",
        "image_clip_vectorize": "image_clip_vectorize_mapper",
        "pdf_parse": "pdf_parse_mapper",
        "pdf_ocr": "pdf_ocr_mapper",
        "pdf_table_extract": "pdf_table_extract_mapper",
        "ad_sensor_align": "ad_sensor_align_mapper",
        "ad_index": "ad_index_mapper",
    }
    if name.endswith("_mapper") or name.endswith("_filter"):
        return name
    return mapping.get(name, "")


def step_dj_ops(step: dict[str, Any]) -> str:
    """从 pipeline step dict 解析 dj_ops（优先显式字段）。"""
    dj_ops = step.get("dj_ops") or _dj_ops_from_op_id(step.get("op_id", ""))
    if not dj_ops:
        raise ValueError(f"Cannot resolve dj_ops from step: {step}")
    return dj_ops


def dj_media_key(dj_ops: str) -> str | None:
    """
    返回算子对应的 Data-Juicer 多模态字段键：video_* → 'videos'，audio_* → 'audios'。

    文本算子返回 None（走 text_keys）。用于 dj_native 给媒体 pipeline 选对 JSONL 字段。
    与 DJ config_all.yaml 默认键一致（video_key='videos' / audio_key='audios'）。
    """
    if dj_ops.startswith("video_"):
        return "videos"
    if dj_ops.startswith("audio_"):
        return "audios"
    if dj_ops.startswith("image_"):
        return "images"
    return None


def pipeline_media_key(pipeline: list[dict[str, Any]]) -> str | None:
    """
    判断整条 pipeline 的多模态键：若含视频算子返回 'videos'，含音频算子返回 'audios'，
    纯文本返回 None。混用视频+音频时以首个媒体算子为准（benchmark 不混用）。
    """
    for step in pipeline:
        key = dj_media_key(step_dj_ops(step))
        if key:
            return key
    return None


# ── 非逐行执行器的实现绑定────────────────────────────────────────
# 逐行算子（mapper: str→str / filter: str→bool）仍由 resolve_mapper_fn / resolve_filter_fn 解析。
# 一行变多行、一个文档出多张表、分阶段的执行器（PDF 两层、音视频切分与代表帧、AD 视频处理、
# Lance 向量检索）按「算子名 + 调用契约」在这里取实现，执行器只做编排。task 声明的每一步都必须经
# runner/op_ledger.py 绑定到这里的实现，结果里写 operator_execution，正式入口核对声明 = 执行。
@dataclass(frozen=True)
class ImplRef:
    """target：callable 为 "module:attr"；script 为仓库相对脚本路径；worker_op 为 worker 子命令名。"""

    target: str
    kind: str = "callable"


_PDF = "runner.two_layer_pdf"
_ADV = "runner.ad_video_gop_dataloader"
_ADI = "runner.ad_video_rosbag_ingest"
OP_IMPLS: dict[tuple[str, str], ImplRef] = {
    # PDF：pdf_page = 单页抽取（page 对象 → 块/表），pdf_document = 文档级（块 → chunk、文本 → 向量），
    # pdf_tables = 写派生表。
    ("pdf_parse_mapper", "pdf_page"): ImplRef(f"{_PDF}:_extract_text_layer_blocks"),
    ("pdf_ocr_mapper", "pdf_page"): ImplRef(f"{_PDF}:_ocr_page_blocks"),
    ("pdf_table_extract_mapper", "pdf_page"): ImplRef(f"{_PDF}:_extract_page_tables"),
    ("text_chunk_mapper", "pdf_document"): ImplRef(f"{_PDF}:chunk_blocks"),
    ("bge_vectorize_mapper", "pdf_document"): ImplRef("ops.vectorize_ops:dj_bge_vectorize_vec"),
    ("write_lance", "pdf_tables"): ImplRef(f"{_PDF}:write_pdf_table"),
    # 音频：对象层存活对象 → 按切分规格物理切段并写 audio_segments
    ("audio_segment_mapper", "audio_fanout"): ImplRef("runner.two_layer_audio:daft_audio_fanout"),
    # 视频：切分层（单文件 → 片段目录）与代表帧层（片段 → 中点帧）
    ("video_split_by_scene_mapper", "video_fanout"): ImplRef("ops.video_ops:dj_video_split_by_scene"),
    ("video_split_by_duration_mapper", "video_fanout"): ImplRef("ops.video_ops:dj_video_split_by_duration"),
    ("video_extract_frames_mapper", "video_frame"): ImplRef(
        "runner.two_layer_video_segments:decode_representative_frame"),
    # AD 构建、入湖
    ("nusc_h265_rosbag_build", "ad_stage"): ImplRef("scripts/data/build_nusc_h265_rosbag.py", "script"),
    ("rosbag_manifest_read", "ad_stage"): ImplRef(f"{_ADI}:_a_read"),
    ("rosbag_topic_extract", "ad_stage"): ImplRef(f"{_ADI}:_b_extract"),
    ("h265_nal_parse", "ad_stage"): ImplRef(f"{_ADI}:_c_index"),
    ("h265_frame_offset_compute", "ad_stage"): ImplRef(f"{_ADI}:_c_index"),
    ("h265_frame_offset_index", "ad_stage"): ImplRef(f"{_ADI}:_c_index"),
    ("h265_stream_assemble", "ad_stage"): ImplRef(f"{_ADI}:_c_index"),
    ("video_frame_quality_join", "ad_stage"): ImplRef(f"{_ADI}:_d_quality"),
    ("write_lance", "ad_ingest_tables"): ImplRef(f"{_ADI}:_e_write"),
    # AD 视频处理
    ("ad_video_request_builder", "ad_stage"): ImplRef(f"{_ADV}:build_requests"),
    ("ad_video_rt10_sampling", "ad_stage"): ImplRef("runner.ad_video_sampling:freeze_sampling"),
    ("ad_video_media_reference_import", "ad_stage"): ImplRef(
        "scripts/data/build_ad_video_media_reference.py", "script"),
    ("ad_video_frame_lookup_join", "ad_stage"): ImplRef(f"{_ADV}:_resolved_df"),
    ("ad_video_gop_deduplicate", "ad_stage"): ImplRef(f"{_ADV}:_gop_plan"),
    ("ad_video_adjacent_gop_coalesce", "ad_stage"): ImplRef(f"{_ADV}:_gop_plan"),
    ("ad_video_pyav_b1_decode", "ad_stage"): ImplRef(f"{_ADV}:_make_b1"),
    ("ad_video_pyav_b2_decode", "ad_stage"): ImplRef(f"{_ADV}:_make_b2"),
    ("ad_video_pyav_seq_decode", "ad_stage"): ImplRef(f"{_ADV}:_make_seq"),
    ("ad_video_media_engine_decode", "ad_stage"): ImplRef(f"{_ADV}:_make_e"),
    ("ad_video_b1_container_build", "ad_stage"): ImplRef("runner.ad_video_b1_container:build_b1c_media"),
    ("ad_video_b1_container_decode", "ad_stage"): ImplRef("runner.ad_video_b1_container:_make_b1c"),
    ("ad_video_worker_tensor_assemble", "ad_stage"): ImplRef(f"{_ADV}:_make_tensor_stage"),
    ("ad_video_tensor_assemble", "ad_stage"): ImplRef(f"{_ADV}:assemble_tensors"),
    ("write_lance", "ad_result_table"): ImplRef(f"{_ADV}:_write_lance"),
    # Lance 向量检索：在被测 Lance 环境的 worker 子进程里执行（runner/vector_bench_run.py worker --op）
    ("lance_vector_index_build", "vector_worker"): ImplRef("build", "worker_op"),
    ("lance_vector_search", "vector_worker"): ImplRef("query", "worker_op"),
}


def _load_target(target: str) -> Any:
    import importlib

    module, _, attr = target.partition(":")
    if not module or not attr:
        raise ValueError(f"实现引用须为 module:attr，实际 {target!r}")
    obj: Any = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"实现引用 {target!r} 不可调用")
    return obj


def resolve_impl(dj_ops: str, contract: str, step: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
    """按 (算子名, 调用契约) 取实现，返回 (实现, 来源记录)。

    task 步骤里的 impl_ref（"module:attr"）可替换默认实现，用于独立登记的优化版本；只允许替换已登记的
    callable 绑定，并在来源记录里标为 variant=task_impl_ref。默认实现永远是这里登记的那一份。
    """
    if dj_ops not in OPERATOR_CATALOG:
        raise KeyError(f"dj_ops {dj_ops!r} 不在 OPERATOR_CATALOG")
    ref = OP_IMPLS.get((dj_ops, contract))
    if ref is None:
        known = sorted(c for (d, c) in OP_IMPLS if d == dj_ops)
        raise KeyError(f"{dj_ops!r} 没有 {contract!r} 契约的实现绑定（已登记：{known}）")
    target, variant = ref.target, "default"
    override = (step or {}).get("impl_ref")
    if override:
        if ref.kind != "callable":
            raise ValueError(f"{dj_ops!r}/{contract!r} 是 {ref.kind}，不能用 impl_ref 替换")
        target, variant = str(override), "task_impl_ref"
    impl = _load_target(target) if ref.kind == "callable" else target
    return impl, {"dj_ops": dj_ops, "contract": contract, "kind": ref.kind, "impl": target, "variant": variant}
