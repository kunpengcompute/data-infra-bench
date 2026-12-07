"""
算子实现来源策略表（L2 / C2 退场主脊的可执行形态）——**草案，待 V2/评审签字**。

把算子来源审计的
「目标」列固化成**机器可校验的单一事实源**。新方向 = 架构公平：
  - Daft 侧用**自己的最优实现**（Daft 原生表达式优先，无原生则 KEEP-UDF 真实库），
    **不再为对齐而包 DJ op**（旧 fair_e2e 的 dj_wrap 在 Daft 侧要退场）。
  - DJ 侧用 DJ 原生 op = **性能基线**，仅对 dj_baseline=native/divergent 的算子成立。
  - dj_baseline=missing 的算子是**结构性 Daft-only**（vectorize/pdf/ad/dataflow），不造 DJ 对照。

字段：
  daft        : Daft 侧目标实现 —— native | udf | dataflow | gpu_deferred | stub_todo | driver_python
                （driver_python = Daft 查询物化之后、driver 进程里的 Python/NumPy，既不是 Daft 原生也不是 UDF，
                  端到端计时可以包含，但不得归因给 Daft/Rust）
  dj_baseline : DJ 侧状态 —— native | divergent | gpu | missing
  retire_from : Daft 侧当前实现（该退场的来源）—— stand_in | dj_wrap | stub | None(dataflow 无需退)
  needs_v2    : True=DJ 等价性/语义未定，需对照 data-juicer 源码核实

registry.py / pipeline_builder.py 后续应查本表决定 Daft 侧走哪条实现；本模块纯数据+存取，
不 import daft/DJ，可本地单测（tests/test_op_source_policy.py 交叉核对 14 目标态 pipeline 全覆盖）。
"""
from __future__ import annotations

from dataclasses import dataclass

_DAFT = {"native", "udf", "dataflow", "gpu_deferred", "stub_todo", "driver_python"}
_DJ = {"native", "divergent", "gpu", "missing"}
_RETIRE = {"stand_in", "dj_wrap", "stub", None}


@dataclass(frozen=True)
class OpSource:
    daft: str
    dj_baseline: str
    retire_from: str | None
    needs_v2: bool = False


def _p(daft: str, dj: str, retire: str | None, v2: bool = False) -> OpSource:
    assert daft in _DAFT and dj in _DJ and retire in _RETIRE
    return OpSource(daft, dj, retire, v2)


# 43 个 distinct 算子（覆盖 14 目标态 pipeline 的全部算子链）
OP_SOURCE_POLICY: dict[str, OpSource] = {
    # ---- text ----
    "clean_html_mapper": _p("native", "native", "stand_in"),
    "clean_links_mapper": _p("native", "native", "stand_in"),
    "clean_email_mapper": _p("native", "native", "stand_in"),
    "clean_copyright_mapper": _p("native", "native", "stand_in"),
    "fix_unicode_mapper": _p("udf", "native", "stand_in"),          # ftfy，无原生
    "punctuation_normalization_mapper": _p("native", "native", "stand_in"),
    "whitespace_normalization_mapper": _p("native", "native", "dj_wrap"),
    "sentence_split_mapper": _p("udf", "native", "dj_wrap"),        # nltk
    "text_chunk_mapper": _p("udf", "native", "stand_in"),           # B1 证据:sentence-split 逐段 strip/filter/rejoin,无法干净原生→KEEP-UDF
    "text_length_filter": _p("native", "native", "stand_in"),        # col.length() 已原生
    "alphanumeric_filter": _p("udf", "native", "stand_in"),          # B1 证据:isalnum() Unicode 感知,原生 ASCII 正则会分歧→KEEP-UDF
    "character_repetition_filter": _p("udf", "native", "stand_in"),  # B1 证据:n-gram 直方图无法原生表达→KEEP-UDF
    "words_num_filter": _p("native", "native", "stand_in"),          # B1 已原生:regexp_count(\S+)==str.split() 本机验
    "language_id_score_filter": _p("udf", "native", "dj_wrap"),     # fastText
    "perplexity_filter": _p("udf", "native", None),                 # D2 收口：真 sentencepiece+KenLM(official)，缺模型 loud fail
    "document_deduplicator": _p("dataflow", "native", None),
    "document_minhash_deduplicator": _p("dataflow", "divergent", None),
    "bge_vectorize_mapper": _p("udf", "missing", None),             # D2 收口：真 sentence-transformers(MiniLM 384)→fixed_size_list Lance，缺库 loud fail
    # ---- image ----
    "image_shape_filter": _p("native", "native", "dj_wrap"),
    "image_aspect_ratio_filter": _p("native", "native", "dj_wrap"),
    "image_size_filter": _p("native", "native", "dj_wrap"),
    "image_blur_mapper": _p("udf", "missing", "stand_in", v2=True),      # cv2；DJ 无直接 blur mapper?
    "image_deduplicator": _p("udf", "divergent", "stand_in"),           # 当前 aHash；DJ 常见 phash，pipeline 级可比但逐样本不承诺一致
    "image_face_count_filter": _p("udf", "divergent", "stand_in", v2=True),  # DJ 是 face_ratio 近似
    "image_aesthetics_filter": _p("gpu_deferred", "gpu", "stub"),
    "image_text_similarity_filter": _p("gpu_deferred", "gpu", "stub"),
    "image_clip_vectorize_mapper": _p("gpu_deferred", "missing", "stub"),  # CLIP → vector-in-Lance
    "download_file_mapper": _p("native", "missing", "stub", v2=True),   # daft url.download
    # ---- audio ----
    "audio_ffmpeg_wrapped_mapper": _p("udf", "native", "stand_in"),
    "audio_duration_filter": _p("udf", "native", "stand_in"),
    "audio_nmf_snr_filter": _p("udf", "native", "stand_in"),
    # ---- video ----
    "video_ffmpeg_wrapped_mapper": _p("udf", "native", "stand_in"),
    "video_resize_resolution_mapper": _p("udf", "native", "stand_in"),
    "video_duration_filter": _p("udf", "native", "stand_in"),
    "video_resolution_filter": _p("udf", "native", "stand_in"),
    "video_motion_score_filter": _p("udf", "native", "stand_in"),
    "video_extract_frames_mapper": _p("native", "native", "stand_in"),  # Daft 原生 read video→frames
    "video_split_by_scene_mapper": _p("udf", "native", "stand_in"),
    "video_split_by_duration_mapper": _p("udf", "native", "stand_in"),
    "video_aesthetics_filter": _p("gpu_deferred", "gpu", "stub"),
    "video_captioning_from_vlm_mapper": _p("gpu_deferred", "gpu", "stub"),
    # ---- pdf（DJ 无对应，Daft-only）----
    "pdf_parse_mapper": _p("udf", "missing", None),                 # D2 收口：pdfplumber 真抽正文，缺库 loud fail
    "pdf_ocr_mapper": _p("udf", "missing", None),                   # D2 收口：pdf2image+tesseract 真 OCR（poppler/tesseract 已装，缺库 loud fail）
    "pdf_table_extract_mapper": _p("udf", "missing", None),         # D2 收口：pdfplumber 真抽表格+装配文本，缺库 loud fail
    # ---- ad（DJ 无对应，Daft-only）----
    "ad_sensor_align_mapper": _p("udf", "missing", None),           # D2 收口：真 nuScenes metadata 对齐，缺数据 loud fail
    "ad_index_mapper": _p("udf", "missing", None),                  # D2 收口：真样本索引 + 文件存在校验
    # ---- ad hardcase A–I（runner/ad_hardcase.py；DJ 无对应，Daft-only）----
    "nusc_manifest_read": _p("native", "missing", None),              # A：Daft read_json 冻结 manifest + 窄列
    "nusc_sensor_index_build": _p("dataflow", "missing", None),       # B：sample_data⋈calibrated_sensor⋈sensor⋈ego_pose → Lance 索引
    "ad_index_lookup_join": _p("dataflow", "missing", None),          # C：LAS 样本索引对齐；hardcase 默认走同语义原生实现（PR #5）
    "sensor_time_align": _p("native", "missing", None),               # C：与同 sample LIDAR_TOP 关键帧时差
    "sensor_file_health": _p("native", "missing", None),              # D：存在/字节数/格式头（原生 when 链；stat+文件头小 UDF 在 C）
    "sensor_quality_dedup": _p("native", "missing", None),            # D：when 链失败码 + sample_data_token 去重
    "annotation_quality_dedup": _p("native", "missing", None),        # D：七路完整性 + ann_token 去重 + 质量状态
    "ego_motion_distance_bearing": _p("native", "missing", None),     # E：偏航角速度/转向/距离/方位原生表达式
    "ego_in_intersection": _p("native", "missing", None),             # E：包围盒预筛 + 射线法（explode + groupby 奇偶）
    "box_camera_projection": _p("native", "missing", None),           # E：Daft 表达式，devkit box_in_image 同口径
    "lidar_box_stats": _p("native", "missing", None),                 # E：字节解码小 UDF + 网格 join/精确判定/groupby 原生
    "vru_scene_rule_filter": _p("native", "missing", None),           # F：类别 + 距离 + 可见 + 转弯/路口
    "prev_frame_approach_join": _p("dataflow", "missing", None),      # G：sample.prev + instance_token 自 join
    "event_description": _p("udf", "missing", None),                  # H：模板描述（与模型推理分开）
    "vectorize_mapper": _p("udf", "missing", None),                   # H：LAS 文本向量化（真 sentence-transformers）
    "lance_vector_topk": _p("dataflow", "missing", None),             # I：Lance 向量索引 + Top-K
    "scene_stats_groupby": _p("dataflow", "missing", None),
    "camera_frame_thumbnail": _p("native", "missing", None),          # J：download→decode_image→resize→encode_image
    # ---- ad video 入湖 A–E（runner/ad_video_rosbag_ingest.py；DJ 无对应，Daft-only）----
    "rosbag_manifest_read": _p("native", "missing", None),            # A：冻结 bag 清单（计时外逐文件 sha 复核）
    "rosbag_topic_extract": _p("udf", "missing", None),               # B：rosbags 纯 Python 按 bag 解相机 topic → 每帧一行
    "h265_nal_parse": _p("udf", "missing", None),                     # C：NAL 起始码切分 + 类型判定（IRAP/参数集/开放 GOP）
    "h265_frame_offset_index": _p("native", "missing", None),         # C：窗口 row_number/累积和 → 帧序号、offset、GOP 起止
    "h265_frame_offset_compute": _p("native", "missing", None),       # 同上，pipeline_ad_video 用的名字（offset 作为 frames 表的列，不单列建索引）；旧名留给已交付的 rosbag_ingest 任务
    "h265_stream_assemble": _p("udf", "missing", None),               # C：按流 list_agg → 拼 Annex-B stream.bin + sha256
    "video_frame_quality_join": _p("native", "missing", None),        # D：join sample_data 得 sample_token + when 链失败码
    # ---- ad video dataloader F–I（runner/ad_video_gop_dataloader.py；DJ 无对应，Daft-only）----
    "ad_video_request_builder": _p("native", "missing", None),         # F：sample_token + history → 有序多相机目标
    "ad_video_frame_lookup_join": _p("dataflow", "missing", None),     # F：请求 ⋈ frames 索引
    "ad_video_gop_deduplicate": _p("dataflow", "missing", None),       # G：按 (batch, stream, GOP) 去重
    "ad_video_adjacent_gop_coalesce": _p("dataflow", "missing", None), # G：同 batch/stream 精确相邻 range 合并
    "ad_video_pyav_b1_decode": _p("udf", "missing", None),             # H：逐目标 range 的 PyAV 基线
    "ad_video_pyav_b2_decode": _p("udf", "missing", None),             # H：唯一 GOP 一次的 PyAV 对照
    "ad_video_tensor_assemble": _p("driver_python", "missing", None),  # I：driver 上 NumPy 按请求顺序组装 CPU uint8 RGB24 张量（停表点）
    "ad_video_pyav_seq_decode": _p("udf", "missing", None),            # H：无帧索引对照，从流起点顺序解到组内最后目标
    "ad_video_media_engine_decode": _p("udf", "missing", None),        # H：媒体引擎 read_frames_batch（每个 batch 一行）
    # ---- ad video v2 工作流（tasks/pipeline_ad_video.json active_launch.pipeline）----
    "nusc_h265_rosbag_build": _p("udf", "missing", None),              # 构建：原图 → libx265 → rosbag（单独计时）
    "ad_video_rt10_sampling": _p("driver_python", "missing", None),    # F：rt10 随机 clip × 10 Hz 采样，计时外冻结
    "ad_video_media_reference_import": _p("udf", "missing", None),     # 引擎 media-reference 表导入（计时外）
    "ad_video_b1_container_build": _p("udf", "missing", None),         # B1 容器准备：stream.bin 封装 CFR MP4（计时外）
    "ad_video_b1_container_decode": _p("udf", "missing", None),        # H：维护者 B1（Lance + PyAV seek）
    "ad_video_worker_tensor_assemble": _p("udf", "missing", None),     # I：公共缩放 + worker 内张量组装
    # ---- audio 切分层 / Lance 向量检索 ----
    "audio_segment_mapper": _p("udf", "missing", None),                # 按切分规格 ffmpeg 物理切段（DJ 侧另有物理切片对照）
    "lance_vector_index_build": _p("dataflow", "missing", None),       # Lance 原生建索引（被测版本由 --python 选择）
    "lance_vector_search": _p("dataflow", "missing", None),            # Lance 原生检索
    # ---- 难例挖掘 + 视频取帧联合产线 S2（runner/ad_hardcase_video.py；DJ 无对应）----
    "hc_event_sample_token_dedup": _p("native", "missing", None),      # S2：hc_events.sample_token distinct（计时外）
    # ---- structured dataflow（DJ 无对应）----
    "anti_join": _p("dataflow", "missing", None),
    "explode": _p("dataflow", "missing", None),
    "write_lance": _p("dataflow", "missing", None),
}


def source_for(dj_ops: str) -> OpSource:
    """查某算子的实现来源策略；未登记抛错（防新算子漏进策略表）。"""
    try:
        return OP_SOURCE_POLICY[dj_ops]
    except KeyError:
        raise KeyError(f"op not in OP_SOURCE_POLICY (audit gap): {dj_ops!r}")


def is_daft_only(dj_ops: str) -> bool:
    """该算子是否结构性无 DJ 基线（vectorize/pdf/ad/dataflow）。"""
    return source_for(dj_ops).dj_baseline == "missing"


def daft_impl(dj_ops: str) -> str:
    """Daft 侧目标实现类别。"""
    return source_for(dj_ops).daft


def dj_baseline_ops() -> set[str]:
    """有 DJ 基线（native/divergent）的算子集合——可进双引擎对比。"""
    return {k for k, v in OP_SOURCE_POLICY.items() if v.dj_baseline in ("native", "divergent")}


def v2_pending_ops() -> set[str]:
    """DJ 等价性待核实的算子。"""
    return {k for k, v in OP_SOURCE_POLICY.items() if v.needs_v2}


def is_stub_op(dj_ops: str) -> bool:
    """该算子是否仍是 stub（Daft 目标=stub_todo 或当前实现来自 stub）——core pipeline 禁用。"""
    s = source_for(dj_ops)
    return s.daft == "stub_todo" or s.retire_from == "stub"


def find_stub_ops(op_names) -> list[str]:
    """D2（fail 条件：core 用 stub_todo）：返回 op_names 中仍是 stub 的算子（保序去重）。

    未登记算子 loud fail（`source_for` 抛）——防新算子漏进策略表混过校验。
    """
    seen: set[str] = set()
    out: list[str] = []
    for op in op_names:
        if op in seen:
            continue
        seen.add(op)
        if is_stub_op(op):
            out.append(op)
    return out


# 桩实现所在模块：runner 据此给 filter_execution[].is_stub 赋值，golden 据此复核标记与实现来源一致
STUB_IMPL_MODULES = frozenset({"ops.spec_stub_ops"})
NATIVE_EXPR_IMPL = "daft_native_expression"
FILTER_EXEC_MODES = frozenset({"row", "use_process", "native_expr"})


def impl_is_stub(impl: str) -> bool:
    """实现全名（模块.限定名）是否来自桩模块。"""
    return any(impl == m or impl.startswith(m + ".") for m in STUB_IMPL_MODULES)


def find_runtime_stub_filters(filter_execution) -> list[str]:
    """运行结果里实际用了桩实现的 filter（保序去重）。

    find_stub_ops 只看策略表；环境变量（如 VOLC_REAL_TEXT_OPS=0）能在运行期把真实现换成桩，
    这里按 runner 记录复核：is_stub=True，或 impl 来自桩模块（标记缺失/被改时仍能识别）。
    记录是否完整由 check_filter_execution 另行校验。
    """
    out: list[str] = []
    for rec in filter_execution or ():
        if not isinstance(rec, dict):
            continue
        op = str(rec.get("dj_ops"))
        impl = rec.get("impl")
        stub = rec.get("is_stub") is True or (isinstance(impl, str) and impl_is_stub(impl))
        if stub and op not in out:
            out.append(op)
    return out


def classify_result_engine(entry) -> str:
    """golden 结果条目的来源：daft / dj / legacy（无 engine_id，旧 manifest 或手工拼的结果）。"""
    engine = str((entry or {}).get("engine_id") or "")
    if engine.startswith("datajuicer"):
        return "dj"
    if engine.startswith("daft"):
        return "daft"
    return "legacy"


def check_filter_execution(text_filter_ops, filter_execution) -> list[str]:
    """正式 Daft 文本结果的运行期 filter 记录校验，返回违规描述（空=通过）。

    - task 中每个文本 filter 都须有记录（同名 filter 出现几次就至少几条）；
    - 每条记录 impl 非空、is_stub 为布尔、mode 合法；
    - is_stub 与 impl 来源一致；mode=native_expr 当且仅当 impl 为原生表达式。
    """
    from collections import Counter

    want = Counter(str(op) for op in text_filter_ops)
    if not want:
        return []
    if not isinstance(filter_execution, list):
        return [f"缺 filter_execution（task 含文本 filter {sorted(want)}）"]
    errs: list[str] = []
    recs = [r for r in filter_execution if isinstance(r, dict)]
    if len(recs) != len(filter_execution):
        errs.append("filter_execution 含非对象记录")
    got = Counter(str(r.get("dj_ops")) for r in recs)
    for op, n in want.items():
        if got[op] < n:
            errs.append(f"{op} 记录 {got[op]} 条，task 中出现 {n} 次")
    for r in recs:
        op, impl, stub, mode = r.get("dj_ops"), r.get("impl"), r.get("is_stub"), r.get("mode")
        if not isinstance(impl, str) or not impl.strip():
            errs.append(f"{op}: 缺 impl")
            continue
        if not isinstance(stub, bool):
            errs.append(f"{op}: is_stub 缺失或非布尔（impl={impl}）")
        elif stub != impl_is_stub(impl):
            errs.append(f"{op}: is_stub={stub} 与 impl {impl} 不一致")
        if mode not in FILTER_EXEC_MODES:
            errs.append(f"{op}: mode={mode!r} 不在 {sorted(FILTER_EXEC_MODES)}")
        elif (mode == "native_expr") != (impl == NATIVE_EXPR_IMPL):
            errs.append(f"{op}: mode={mode} 与 impl {impl} 不一致")
    return errs
