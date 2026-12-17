"""video 两层表 —— **video_segments** 派生（业务仿真，非 metadata-only）。

    media_objects（video clip 对象）
      → object stage（转码/缩放/时长过滤——复用 video_scene_split_etl 对象层算子）
      → **segment fanout**：真物理切片（scene split → duration split，驱动 ops/video_ops.py
        既有 dj_video_split_by_scene / dj_video_split_by_duration，产真 .mp4 片）
      → video_segments Lance（parent_id/segment_index/start_ms/end_ms/duration_ms/
        spec_fingerprint/modality/source_file_path/segment_path/segment_bytes/segment_sha256）
      → derived stage（segment 级 aesthetics/caption/embedding，本轮空）

口径：scene split 的 **primary golden 产物是 video_segments（场景/时间片段），
不是 video_frames**。frames 只是后续采样，可选、不作 primary。区别于 two_layer_pipeline.py
（那是 video_frames keyframe 产物，供 video_clip_etl_canonical / video_vectorize_cpu）。

fanout **必须真调 ffmpeg 产 segment 文件 + 富元数据**；
metadata-only 仅 `dry_run` / 单测 parity gate。scene 检测**非 plannable**（解码器相关）→ 跨引擎/
跨架构按 count 容差比对并暴露 diff_samples，不强制 exact（对照 audio fixed_interval 的 exact）。

纯逻辑（partition / spec 指纹 / 行组装 / schema / 计数）不 import daft/ffmpeg，可本地单测；
物理切片 + daft/lance 物化是 IO 边界（注入 split/probe fn 便于本地单测）。
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from registry import step_dj_ops

# 对象/clip 层：整段处理/过滤，作用于 video path（非 segment 产生算子）。
VIDEO_SEG_OBJECT_OPS = frozenset({
    "video_ffmpeg_wrapped_mapper",
    "video_resize_resolution_mapper",
    "video_duration_filter",
    "video_resolution_filter",
    "video_motion_score_filter",
})

# segment fanout 层：产生**物理片段**的算子（object → video_segments 的 fan-out 边界）。
VIDEO_SEG_FANOUT_OPS = frozenset({
    "video_split_by_scene_mapper",
    "video_split_by_duration_mapper",
})

# 可选 representative-frame 层：extract_frames（本轮不作 primary，仅声明未跑）。
VIDEO_SEG_FRAME_OPS = frozenset({
    "video_extract_frames_mapper",
})

# video_segments 派生行富元数据字段——物理切片后写 video_segments Lance 表。
VIDEO_SEGMENT_FIELDS = (
    "segment_id",          # 确定性主键 = sha256(parent_id|segment_index|spec_fingerprint)（帧派生层 FK 锚）
    "parent_id",           # FK → media_objects.object_id/sample_id
    "segment_index",       # 对象内序号（0-based，按物理产出顺序）
    "start_ms",            # 沿父对象时间轴累计（片段时长顺序累加）
    "end_ms",
    "duration_ms",         # 该片实测时长（ffprobe）
    "spec_fingerprint",    # 产生此派生层的 segmentation spec 指纹（scene_threshold+segment_time）
    "modality",            # "video"
    "source_file_path",    # 父对象（对象层输出）路径
    "segment_path",        # 物理切片文件路径（真实产物）
    "segment_bytes",       # 切片文件字节数（>0 验证）
    "segment_sha256",      # 切片内容校验（记录，不作跨架构 byte-exact 锚）
)


# video_frames 派生行字段(segment → 代表帧,喂下游 aesthetics/VLM)。
VIDEO_FRAME_FIELDS = (
    "frame_id",             # 确定性主键 = sha256(segment_id|frame_index)
    "parent_id",            # FK → video_segments.segment_id(帧的父段)
    "root_object_id",       # 溯源到 media_objects(= segment.parent_id)
    "frame_index",          # 片段内采样序号(一段一帧 → 0)
    "target_time_ms",       # 采样目标:片段中点 = duration_ms/2
    "frame_time_ms",        # 实选帧的真实呈现时间(由 pts×time_base 得,非 fps×时间伪造)
    "source_pts",           # 实选帧在流 time_base 下的 pts(禁止用 fps 伪造绝对帧号)
    "width",                # 真实解码帧宽
    "height",               # 真实解码帧高
    "jpeg_bytes",           # 真实帧 RGB→JPEG 编码 bytes(固定参数,可复现)
    "sampling_strategy",    # 采样口径标识(如 midpoint_seek_nearest)
    "source_segment_path",  # 来源 segment 物理路径
    "spec_fingerprint",     # 继承 segmentation spec 指纹(跨机可比锚)
    "modality",             # "video"
)


# 采样规则口径(frame_id 须含采样指纹,换策略不复用旧主键)。
# 指纹至少覆盖:策略版本 + 等距取早规则 + RGB 格式 + JPEG 参数。改任一项 → 指纹变 → frame_id 变。
_SAMPLING_STRATEGY = "midpoint_seek_nearest"
# task 的 frame_sampling_method 接受这些值(都映射到中点 seek 实现);别的一律 loud-fail,
# 防 task 声明(如 all_keyframes)与真实产物(中点一帧)脱节。
_ACCEPTED_FRAME_SAMPLING = frozenset({"midpoint", "midpoint_seek_nearest"})
_SAMPLING_VERSION = "v1"
_TIE_RULE = "nearest_then_earlier_then_pts"   # 距离最近→较早→较小 pts(三级确定性)
_RGB_FORMAT = "rgb24"
_JPEG_QUALITY = 95                             # 固定,可复现(跨架构只验可解码/尺寸/非空,不比 byte)


def validate_frame_sampling_method(method: Any) -> None:
    """task 声明的 frame_sampling_method 必须与实现(中点 seek)一致,否则 loud-fail
    (防 task 语义与真实产物脱节)。"""
    if method not in _ACCEPTED_FRAME_SAMPLING:
        raise ValueError(
            f"video_extract_frames_mapper.frame_sampling_method={method!r} 与实现不符;"
            f"本实现只做中点 seek(接受 {sorted(_ACCEPTED_FRAME_SAMPLING)}→{_SAMPLING_STRATEGY})")


def sampling_fingerprint() -> str:
    """采样规则指纹:sha256(canonical(策略/版本/等距规则/RGB/JPEG 参数))。进 frame_id + 入湖。"""
    canon = json.dumps(
        {"strategy": _SAMPLING_STRATEGY, "version": _SAMPLING_VERSION, "tie_rule": _TIE_RULE,
         "rgb_format": _RGB_FORMAT, "jpeg_quality": _JPEG_QUALITY},
        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def frame_id_of(segment_id: str, frame_index: int, sampling_fp: str) -> str:
    """确定性 frame_id:sha256(segment_id|frame_index|sampling_fp)。含采样指纹 →
    换采样策略(指纹变)不会复用旧主键。"""
    return hashlib.sha256(f"{segment_id}|{int(frame_index)}|{sampling_fp}".encode("utf-8")).hexdigest()


def select_representative_frame(candidates: list[Mapping[str, Any]], target_ms: float) -> Mapping[str, Any]:
    """从候选帧里选**时间距中点最近**的一帧;并列时**较早**、再并列时**较小 pts**(三级确定性)。

    candidates 每个须含 frame_time_ms(float,由 (pts-start_time)×time_base 得)+ source_pts(int)。
    纯函数、确定性、与解码器无关(便于 read_video_frames 全解码做真值 oracle):
    - 单帧片段 → 返回该帧;中点恰落某帧 → 距离 0 命中;落两帧间 → 最近;
    - 等距 → frame_time_ms 较小(较早);时间也相等(重复时间戳)→ source_pts 较小 → 稳定。
    非有限 frame_time_ms(NaN/inf)loud-fail,不静默产不稳定结果。
    """
    if not candidates:
        raise ValueError("select_representative_frame: 无候选帧(段解码为空?)")
    for f in candidates:
        t = float(f["frame_time_ms"])
        if not math.isfinite(t):
            raise ValueError(f"select_representative_frame: 非有限 frame_time_ms={t}(pts/time_base 异常)")
    # 三级排序:距离升序 → frame_time_ms 升序(较早)→ source_pts 升序(重复时间戳去歧义)
    return min(candidates, key=lambda f: (abs(float(f["frame_time_ms"]) - float(target_ms)),
                                          float(f["frame_time_ms"]), int(f["source_pts"])))


@dataclass(frozen=True)
class VideoSegmentStages:
    object_steps: list[dict[str, Any]]
    fanout_steps: list[dict[str, Any]]
    frame_steps: list[dict[str, Any]]


def _seg_op_layer(dj_ops: str) -> str:
    """算子层：object | fanout | frame。未知算子 loud fail（防新算子漏归类）。"""
    if dj_ops in VIDEO_SEG_FANOUT_OPS:
        return "fanout"
    if dj_ops in VIDEO_SEG_OBJECT_OPS:
        return "object"
    if dj_ops in VIDEO_SEG_FRAME_OPS:
        return "frame"
    raise KeyError(
        f"video segment 算子 {dj_ops!r} 未归类到 object/fanout/frame"
        "（two_layer_video_segments 覆盖缺口）"
    )


def partition_video_segment_pipeline(pipeline: list[dict[str, Any]]) -> VideoSegmentStages:
    """按算子层把 scene-split pipeline 切成 object / fanout(segment) / frame 三段（纯，确定性）。

    - object/fanout/frame 各自保持原相对顺序。
    - 至少一个 fanout（scene/duration split）算子，否则不是 segment 产物 pipeline。
    - sink（write_lance）跳过：派生写回由 runner 显式负责。
    """
    object_steps: list[dict[str, Any]] = []
    fanout_steps: list[dict[str, Any]] = []
    frame_steps: list[dict[str, Any]] = []
    for step in pipeline:
        dj = step_dj_ops(step)
        if dj == "write_lance":
            continue
        layer = _seg_op_layer(dj)
        if layer == "fanout":
            fanout_steps.append(step)
        elif layer == "object":
            object_steps.append(step)
        else:
            frame_steps.append(step)
    if not fanout_steps:
        raise ValueError(
            "video_segments pipeline 必须含 scene/duration split（segment fan-out 边界）"
        )
    return VideoSegmentStages(
        object_steps=object_steps, fanout_steps=fanout_steps, frame_steps=frame_steps)


def _object_id(row: Mapping[str, Any]) -> str:
    oid = row.get("object_id") or row.get("sample_id")
    if oid is None:
        raise KeyError("object row 需要 object_id 或 sample_id 作为 parent_id")
    return str(oid)


def segment_spec_from_pipeline(fanout_steps: list[dict[str, Any]]) -> dict[str, Any]:
    """从 fanout 算子参数抽出 segmentation spec：scene_threshold + segment_time_s。

    scene 检测非 plannable（解码器相关）→ 本 spec 只作**指纹锚 + 复现参数**，不用于 plan 计数。
    """
    spec: dict[str, Any] = {"strategy": "scene_duration_split"}
    for step in fanout_steps:
        dj = step_dj_ops(step)
        params = step.get("params") or {}
        if dj == "video_split_by_scene_mapper":
            spec["scene_threshold"] = float(params.get("threshold", 0.3))
        elif dj == "video_split_by_duration_mapper":
            spec["segment_time_s"] = float(params.get("segment_time", 4.0))
    return spec


def seg_spec_fingerprint(seg_spec: Mapping[str, Any]) -> str:
    """segment spec 指纹：sha256(canonical json)。同 spec → 同指纹（跨机可比锚）。

    scene 检测不在 segmentation_contract 的 plannable strategy 内，故本模块自带局部指纹，
    不污染 segmentation_contract._KNOWN_STRATEGIES。
    """
    canon = json.dumps(dict(seg_spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def segment_id_of(parent_id: str, segment_index: int, spec_fingerprint: str) -> str:
    """确定性 segment_id：sha256(parent_id|segment_index|spec_fingerprint)。

    同一父对象 + 同序号 + 同 segmentation spec → 同 id（跨机/重跑稳定,作帧派生层的 parent FK 锚)。
    """
    key = f"{parent_id}|{int(segment_index)}|{spec_fingerprint}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _default_split_scene(src: str, threshold: float) -> str:
    from ops.video_ops import dj_video_split_by_scene
    return dj_video_split_by_scene(src, threshold=threshold)


def _default_split_duration(src: str, segment_time: float) -> str:
    from ops.video_ops import dj_video_split_by_duration
    return dj_video_split_by_duration(src, segment_time=segment_time)


def _default_list_media(dir_or_file: str) -> list[str]:
    from ops.video_ops import expand_media_dir
    return expand_media_dir(dir_or_file)


def _default_probe_ms(path: str) -> int:
    from ops.video_ops import _ffprobe_video
    dur, _w, _h = _ffprobe_video(path)
    return int(round(float(dur) * 1000))


def physical_segment_object(
    obj: Mapping[str, Any],
    seg_spec: Mapping[str, Any],
    *,
    split_scene_fn: Callable[[str, float], str] | None = None,
    split_duration_fn: Callable[[str, float], str] | None = None,
    list_media_fn: Callable[[str], list[str]] | None = None,
    probe_ms_fn: Callable[[str], int] | None = None,
) -> list[dict[str, Any]]:
    """对单个（对象层存活）video 对象**真物理切片**：scene split → 每 scene duration split →
    收集终段文件 → 逐段 ffprobe 取时长 → 组装 VIDEO_SEGMENT_FIELDS 行（start/end 沿父累计）。

    注入函数便于本地单测；默认在**调用时**解析真 ops（便于 monkeypatch）。切片失败 loud fail。
    """
    split_scene_fn = split_scene_fn or _default_split_scene
    split_duration_fn = split_duration_fn or _default_split_duration
    list_media_fn = list_media_fn or _default_list_media
    probe_ms_fn = probe_ms_fn or _default_probe_ms

    pid = _object_id(obj)
    src = obj.get("file_path")
    if not src:
        return []
    fp = seg_spec_fingerprint(seg_spec)

    # 1) scene split（若声明 threshold）→ scene 文件列表；否则整段作单一 scene。
    if seg_spec.get("scene_threshold") is not None:
        scenes = list_media_fn(split_scene_fn(str(src), float(seg_spec["scene_threshold"])))
    else:
        scenes = [str(src)]

    # 2) 每 scene 再按固定时长细切（若声明 segment_time_s）→ 终段文件；否则 scene 即终段。
    final_files: list[str] = []
    for scene in scenes:
        if seg_spec.get("segment_time_s") is not None:
            final_files.extend(list_media_fn(split_duration_fn(scene, float(seg_spec["segment_time_s"]))))
        else:
            final_files.append(scene)

    # 3) 逐段元数据 + 沿父对象时间轴累计 start/end（物理重切丢绝对时间戳，累加得单调合法区间）。
    rows: list[dict[str, Any]] = []
    cursor = 0
    for i, segf in enumerate(final_files):
        dur_ms = int(probe_ms_fn(segf))
        if not os.path.exists(segf) or os.path.getsize(segf) <= 0:
            raise RuntimeError(f"video segment 物理产物缺失/空: {segf}")
        rows.append({
            "segment_id": segment_id_of(str(pid), i, fp),
            "parent_id": pid,
            "segment_index": i,
            "start_ms": cursor,
            "end_ms": cursor + dur_ms,
            "duration_ms": dur_ms,
            "spec_fingerprint": fp,
            "modality": "video",
            "source_file_path": str(src),
            "segment_path": segf,
            "segment_bytes": int(os.path.getsize(segf)),
            "segment_sha256": _sha256_file(segf),
        })
        cursor += dur_ms
    return rows


def build_video_segment_rows(
    survivors: list[Mapping[str, Any]],
    seg_spec: Mapping[str, Any],
    **inject: Any,
) -> list[dict[str, Any]]:
    """对所有存活 video 对象物理切片 → 全量 video_segments 行。"""
    out: list[dict[str, Any]] = []
    for obj in survivors:
        out.extend(physical_segment_object(obj, seg_spec, **inject))
    return out


# ---------------------------------------------------------------------------
# Daft 并行 fan-out（对齐 two_layer_audio.daft_audio_fanout 的设计）
#
# video 与 audio 的关键差异：audio 的切分 plannable（先 plan 段、按**段**并行）；
# video 的 scene 边界依赖解码（不可预 plan），故按**对象**并行——每个存活对象一行，
# UDF 内执行 physical_segment_object（scene split → duration split → probe），
# 回吐该对象全部 segment 行的 json。Daft collect 保持行序 → 展平后与串行
# build_video_segment_rows **同序同集**（对象内 segment_index 本就在 UDF 内保序）。
# ---------------------------------------------------------------------------


def _video_fanout_payloads(survivors: list[Mapping[str, Any]]) -> list[str]:
    """把存活对象压成最小 json 负载（只留 physical_segment_object 用到的键）。

    survivors 来自 obj_df.to_pylist()，可能带 bytes 等不可 json 列——不能整行序列化。
    """
    out: list[str] = []
    for obj in survivors:
        out.append(json.dumps({
            "object_id": obj.get("object_id") or obj.get("sample_id"),
            "sample_id": obj.get("sample_id"),
            "file_path": obj.get("file_path"),
        }))
    return out


def _default_video_fanout_partitions(n_objects: int, cpu: int | None = None) -> int:
    """video fanout 默认分区 = min(对象数, CPU)。

    与 audio 的"每分区 ~24 段"胖分区不同：video 单对象是整段 ffmpeg scene split
    （秒级重活），任务开销 ≪ 工作量，1 对象/分区不吃 Ray 调度亏，切满即可。
    """
    cpu = cpu or os.cpu_count() or 8
    return max(1, min(n_objects, cpu)) if n_objects > 0 else 1


def daft_video_fanout(
    survivors: list[Mapping[str, Any]],
    seg_spec: Mapping[str, Any],
    segments_out: str,
    *,
    fanout_partitions: int | None = None,
    use_ray: bool = False,
    split_scene_fn: Callable[[str, float], str] | None = None,
    split_duration_fn: Callable[[str, float], str] | None = None,
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    """Daft 侧 video fan-out：按对象并行物理切片 → 写 video_segments Lance。

    split_*_fn 由 bind_video_pipeline 从注册表绑定（随 UDF 闭包按引用序列化）；不给时用默认实现。

    返回 (seg_rows, fanout_stage_s, parallel_info)。**并行只在 RayRunner 下生效**
    （into_partitions 在 NativeRunner 是 no-op），与 audio 同约定：use_ray 由调用方
    显式传入（其须先 set_runner_ray），不做脆弱的运行时后端探测。
    parallel_info 含请求与**实际**分区数（USL 的 N 用实际值）。
    """
    import daft
    from daft import DataType, col

    from runner.pipeline_builder import _num_partitions

    t0 = time.perf_counter()
    seg_rows: list[dict[str, Any]] = []
    nparts_req = 1
    nparts_actual: int | None = 1
    if survivors:
        payloads = _video_fanout_payloads(survivors)
        spec_json = json.dumps(dict(seg_spec))

        @daft.func(return_dtype=DataType.string())
        def _seg_udf(obj_json: str) -> str:
            rows = physical_segment_object(json.loads(obj_json), json.loads(spec_json),
                                           split_scene_fn=split_scene_fn, split_duration_fn=split_duration_fn)
            return json.dumps(rows)

        df = daft.from_pydict({"_obj": payloads})
        if use_ray:  # NativeRunner 上 into_partitions 是 no-op → 只在 Ray 下分区
            # scene/duration 物理切片=physical_segments → media_fanout_video_segments_v1(16 对象/分区)。
            # 不再命中 keyframe 规则。apply 开用策略常数,否则回落启发式;显式 fanout_partitions 恒优先。
            from runner.parallelism_apply import resolve_fanout_default
            from runner.ray_profile import profile_partitions
            nparts_req = (fanout_partitions
                          or profile_partitions(len(payloads))
                          or resolve_fanout_default("objects", len(payloads), workload_kind="physical_segments")
                          or _default_video_fanout_partitions(len(payloads)))
            df = df.into_partitions(nparts_req)
        df = df.with_column("_segs", _seg_udf(col("_obj")))
        nparts_actual = _num_partitions(df) or nparts_req
        for r in df.select("_segs").to_pylist():  # collect 保持行序 → 与串行同序
            seg_rows.extend(json.loads(r["_segs"]))
    write_video_segments_lance(seg_rows, segments_out)
    fanout_stage_s = time.perf_counter() - t0
    parallel_info = {
        "runner": "ray" if use_ray else "native",
        "fanout_partitions": nparts_req,
        "fanout_partitions_actual": nparts_actual,
        "parallel": use_ray and (nparts_actual or 1) > 1,
    }
    return seg_rows, fanout_stage_s, parallel_info


def video_segment_rows_by_parent(seg_rows) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in seg_rows:
        counts[str(r["parent_id"])] = counts.get(str(r["parent_id"]), 0) + 1
    return counts


def _video_segment_arrow_schema():
    import pyarrow as pa
    return pa.schema([
        ("segment_id", pa.large_string()),
        ("parent_id", pa.large_string()),
        ("segment_index", pa.int64()),
        ("start_ms", pa.int64()),
        ("end_ms", pa.int64()),
        ("duration_ms", pa.int64()),
        ("spec_fingerprint", pa.large_string()),
        ("modality", pa.large_string()),
        ("source_file_path", pa.large_string()),
        ("segment_path", pa.large_string()),
        ("segment_bytes", pa.int64()),
        ("segment_sha256", pa.large_string()),
    ])


def _clean_lance_for_overwrite(uri: str) -> None:
    import shutil
    from pathlib import Path
    if "://" in uri:
        return
    p = Path(uri)
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    elif p.exists():
        p.unlink()


def write_video_segments_lance(seg_rows: list[dict[str, Any]], segments_uri: str) -> None:
    """写 video_segments 派生 Lance（真替换 overwrite；空也写带 schema 空表）。"""
    import lance
    import pyarrow as pa

    _clean_lance_for_overwrite(segments_uri)
    rows = seg_rows or []
    lance.write_dataset(
        pa.Table.from_pylist(rows, schema=_video_segment_arrow_schema()),
        segments_uri, mode="overwrite")


def _video_frame_arrow_schema():
    import pyarrow as pa
    return pa.schema([
        ("frame_id", pa.large_string()),
        ("parent_id", pa.large_string()),        # = segment_id
        ("root_object_id", pa.large_string()),
        ("frame_index", pa.int64()),
        ("target_time_ms", pa.float64()),
        ("frame_time_ms", pa.float64()),
        ("source_pts", pa.int64()),
        ("width", pa.int64()),
        ("height", pa.int64()),
        ("jpeg_bytes", pa.large_binary()),        # 真实帧 payload
        ("sampling_strategy", pa.large_string()),
        ("source_segment_path", pa.large_string()),
        ("spec_fingerprint", pa.large_string()),
        ("sampling_fingerprint", pa.large_string()),
        ("modality", pa.large_string()),
    ])


def _video_frame_failure_arrow_schema():
    import pyarrow as pa
    return pa.schema([
        ("segment_id", pa.large_string()),
        ("parent_id", pa.large_string()),
        ("root_object_id", pa.large_string()),
        ("source_segment_path", pa.large_string()),
        ("failure_code", pa.large_string()),
        ("error_detail", pa.large_string()),
        ("target_time_ms", pa.float64()),
        ("spec_fingerprint", pa.large_string()),
        ("sampling_fingerprint", pa.large_string()),
    ])


def _project(rows: list[Mapping[str, Any]], schema) -> list[dict[str, Any]]:
    names = [f.name for f in schema]
    return [{n: r.get(n) for n in names} for r in rows]


def write_video_frames_lance(frame_rows: list[dict[str, Any]], frames_uri: str) -> None:
    """写 video_frames 派生 Lance(真替换;空也写带 schema 空表)。"""
    import lance
    import pyarrow as pa
    sch = _video_frame_arrow_schema()
    _clean_lance_for_overwrite(frames_uri)
    lance.write_dataset(pa.Table.from_pylist(_project(frame_rows or [], sch), schema=sch),
                        frames_uri, mode="overwrite")


def write_video_frame_failures_lance(failure_rows: list[dict[str, Any]], failures_uri: str) -> None:
    """写 video_frame_failures Lance(失败明确分流,一段一行;空也写空表)。"""
    import lance
    import pyarrow as pa
    sch = _video_frame_failure_arrow_schema()
    _clean_lance_for_overwrite(failures_uri)
    lance.write_dataset(pa.Table.from_pylist(_project(failure_rows or [], sch), schema=sch),
                        failures_uri, mode="overwrite")


def run_video_frame_stage(
    seg_rows: list[Mapping[str, Any]],
    frames_out: str,
    failures_out: str,
    *,
    use_ray: bool = False,
    frame_partitions: int | None = None,
    frame_fn: Callable[[str, float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """segment → 代表帧派生:对每段 seek 中点抽一帧 → video_frames Lance + video_frame_failures Lance。

    **成功帧数 + 失败数 == 输入段数**(守恒,破则 loud-fail)。
    use_ray：行式 `@daft.func` 按段分区并行(不新增已弃用 @daft.udf);否则串行 python 基线。
    """
    sampling_fp = sampling_fingerprint()
    keys = ("segment_id", "parent_id", "segment_path", "duration_ms", "spec_fingerprint")
    decode = frame_fn or decode_representative_frame

    if use_ray:
        import daft
        from daft import DataType

        payloads = [json.dumps({k: r[k] for k in keys}) for r in seg_rows]
        df = daft.from_pydict({"payload": payloads})
        if frame_partitions is None:  # 其他档位返回 None，保持不分区
            from runner.ray_profile import profile_partitions
            frame_partitions = profile_partitions(len(seg_rows))
        if frame_partitions and frame_partitions > 1:
            df = df.into_partitions(frame_partitions)

        @daft.func(return_dtype=DataType.string())
        def _frame_udf(pj: str) -> str:
            seg = json.loads(pj)
            res = decode(str(seg["segment_path"]), float(seg["duration_ms"]) / 2.0)
            return frame_row_to_transport(assemble_frame_or_failure(seg, res, sampling_fingerprint()))

        out = df.select(_frame_udf(df["payload"]).alias("r")).to_pydict()["r"]
        assembled: list[dict[str, Any]] = [frame_row_from_transport(s) for s in out]
    else:
        assembled = [assemble_frame_or_failure(
            r, decode(str(r["segment_path"]), float(r["duration_ms"]) / 2.0), sampling_fp)
            for r in seg_rows]

    frames = [r for r in assembled if r.get("ok")]
    failures = [r for r in assembled if not r.get("ok")]
    if len(frames) + len(failures) != len(seg_rows):
        raise RuntimeError(
            f"frame stage 守恒破坏:frames({len(frames)})+failures({len(failures)}) != segments({len(seg_rows)})")
    write_video_frames_lance(frames, frames_out)
    write_video_frame_failures_lance(failures, failures_out)
    return {
        "frames_uri": frames_out, "failures_uri": failures_out,
        "n_frames": len(frames), "n_failures": len(failures), "n_segments": len(seg_rows),
        "sampling_fingerprint": sampling_fp,
        "failure_breakdown": {c: sum(1 for f in failures if f.get("failure_code") == c)
                              for c in {f.get("failure_code") for f in failures}},
    }


# 对象层逐行失败码(方案A:失败明确分流,不炸批;成功+失败+过滤==输入)。
VIDEO_OBJ_FAIL_EMPTY = "empty_or_invalid_output"   # ffmpeg 退 0 但产物空/无效(转码/缩放产退化 mp4)
VIDEO_OBJ_FAIL_FFMPEG = "ffmpeg_failed"            # ffmpeg 非零退出
VIDEO_OBJ_FAIL_INPUT_MISSING = "input_missing"
VIDEO_OBJ_FAIL_OP_ERROR = "op_error"


def _classify_video_failure(msg: str) -> str:
    m = (msg or "").lower()
    if any(k in msg for k in ("产物缺失", "产物空", "产物无效", "产物时长为 0")) or "empty" in m \
            or "invalid data" in m or "does not contain" in m:
        return VIDEO_OBJ_FAIL_EMPTY
    if "ffmpeg failed" in m:
        return VIDEO_OBJ_FAIL_FFMPEG
    return VIDEO_OBJ_FAIL_OP_ERROR


def run_video_object_chain(src_path: Any, object_steps: list[dict[str, Any]], *,
                           official_media_ops: bool = False) -> dict[str, Any]:
    """**逐行**跑 video 对象层链(mapper→路径变换 / filter→bool),隔离单片失败:一片坏不炸整批。

    返回 {status: ok|failed|filtered, path, [failure_code/detail/at_step]}:
    - mapper 抛异常(含 ffmpeg 崩 / 产物空/无效)→ failed(失败分流);
    - filter 返回 False → filtered(合法过滤,非失败);
    - 全步通过 → ok(path=对象层输出转码 clip)。纯逐行,便于单测;真解码在 xarch 环境验证。
    """
    from registry import OPERATOR_CATALOG, resolve_filter_fn, resolve_mapper_fn, step_dj_ops
    if not src_path:
        return {"status": "failed", "path": src_path, "failure_code": VIDEO_OBJ_FAIL_INPUT_MISSING,
                "detail": "空源路径", "at_step": None}
    cur = src_path
    for step in object_steps:
        dj = step_dj_ops(step)
        params = step.get("params") or {}
        cat = OPERATOR_CATALOG[dj].category
        try:
            if cat == "filter":
                fn = resolve_filter_fn(dj, params, use_official_media_ops=official_media_ops)
                if not fn(cur):
                    return {"status": "filtered", "path": cur, "at_step": dj}
            else:
                fn = resolve_mapper_fn(dj, params, use_official_media_ops=official_media_ops)
                cur = fn(cur)
        except Exception as e:  # noqa: BLE001 — 逐行隔离,一片坏路由到失败表,不 abort 整批
            return {"status": "failed", "path": cur, "failure_code": _classify_video_failure(str(e)),
                    "detail": str(e)[:400], "at_step": dj}
    return {"status": "ok", "path": cur}


OBJECT_ORDERS = ("input", "largest_first")


def _video_decode_cost(path: str) -> float:
    """Scheduling estimate of re-encode work: frames x width x height from container metadata.

    Frames fall back to duration x average frame rate; unreadable inputs cost 0 (dispatched last,
    and the object chain still reports their failure as usual).
    """
    import subprocess
    from ops._ffmpeg_utils import find_ffprobe
    try:
        out = subprocess.run([find_ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height,nb_frames,avg_frame_rate:format=duration", "-of", "json", path],
                             capture_output=True, text=True, errors="replace", timeout=60)
        info = json.loads(out.stdout or "{}")
        st = (info.get("streams") or [{}])[0]
        w, h = int(st.get("width") or 0), int(st.get("height") or 0)
        frames = int(st.get("nb_frames") or 0)
        if frames <= 0:
            num, _, den = str(st.get("avg_frame_rate") or "0/1").partition("/")
            fps = float(num) / float(den or 1) if float(den or 1) else 0.0
            frames = int(float((info.get("format") or {}).get("duration") or 0) * fps)
        return float(frames * w * h)
    except Exception:  # noqa: BLE001 - an estimate only; never changes what is processed
        return 0.0


def _video_decode_costs(paths: list[str]) -> list[float]:
    workers = max(1, min(len(paths), len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_video_decode_cost, paths))


def run_video_object_stage(
    objects_uri: str,
    pipeline: list[dict[str, Any]],
    *,
    video_field: str = "file_path",
    object_partitions: int | None = None,
    object_order: str = "input",
) -> tuple[list[dict[str, Any]], float, int, VideoSegmentStages, dict[str, Any]]:
    """video 对象层执行：读 media_objects → 跑对象层归一/过滤（不含 split）→ 物化存活对象。

    survivors 的 file_path 改写为对象层输出路径（转码后 clip），供 fanout 物理切片直接取用。
    """
    import daft

    stages = partition_video_segment_pipeline(pipeline)
    import platform

    from runner.object_parallel import (apply_object_partitions, resolve_object_partitions,
                                        validate_object_partitions)

    validate_object_partitions(object_partitions)  # 负值 loud-fail,早于 read
    if object_order not in OBJECT_ORDERS:
        raise ValueError(f"object_order must be one of {OBJECT_ORDERS}, got {object_order!r}")
    obj_df = daft.read_lance(objects_uri)
    rows_in = obj_df.count_rows()
    if object_order == "largest_first":
        # Scheduling only: start the most expensive sources first so a long video does not become the
        # single-core tail; the original row order is restored after the object stage.
        obj_rows = obj_df.to_pylist()
        costs = _video_decode_costs([str(r.get(video_field) or "") for r in obj_rows])
        for i, r in enumerate(obj_rows):
            r["_input_order"] = i
        order = sorted(range(len(obj_rows)), key=lambda i: (-costs[i], i))
        obj_df = daft.from_pylist([obj_rows[i] for i in order])
    # 对象层分区并行:对象算子跨 Ray worker 并行,消 object_stage 串行地板。
    # 显式 object_partitions 恒优先;否则 apply 授权用标定 N=min(对象数,cpu),apply 关 → 串行基线。
    # Ray 下生效,native no-op;仅分区,不碰 ffprobe/ffmpeg spawn 与转码逻辑(后续单独步)。
    object_partitions = resolve_object_partitions(object_partitions, rows_in, arch=platform.machine())
    obj_df, obj_parallel = apply_object_partitions(obj_df, object_partitions)

    t0 = time.perf_counter()
    # 对象层链**始终逐行隔离**(方案A 2026-08-18,与音频一致):坏视频(转码/缩放产退化 mp4)只路由成
    # 失败、其余照跑,绝不炸批。旧列式(逐步列变换)让单片 raise 穿透 Daft UDF → RayTaskError
    # 整批 Aborted;媒体链 ffmpeg-spawn bound,逐行开销可忽略。
    if stages.object_steps:
        from daft import DataType, col

        _steps = stages.object_steps

        @daft.func(return_dtype=DataType.string())
        def _obj_chain_udf(src: str) -> str:
            return json.dumps(run_video_object_chain(src, _steps, official_media_ops=False))

        rows = obj_df.with_column("_vc", _obj_chain_udf(col(video_field))).to_pylist()
        if object_order == "largest_first":
            rows.sort(key=lambda r: r["_input_order"])
            for r in rows:
                r.pop("_input_order")
        survivors, failures, n_filtered = [], [], 0
        for r in rows:
            res = json.loads(r.pop("_vc"))
            st = res.get("status")
            if st == "ok":
                survivors.append({**r, "file_path": res["path"]})
            elif st == "failed":
                failures.append({"source_path": r.get(video_field), "failure_code": res.get("failure_code"),
                                 "at_step": res.get("at_step"), "detail": res.get("detail")})
            else:
                n_filtered += 1
        if len(survivors) + len(failures) + n_filtered != len(rows):   # 守恒
            raise RuntimeError(
                f"video object-stage 守恒破坏: ok{len(survivors)}+fail{len(failures)}+filter{n_filtered} != {len(rows)}")
        obj_parallel = {**obj_parallel, "object_stage_failures": {
            "n_ok": len(survivors), "n_failed": len(failures), "n_filtered": n_filtered, "n_input": len(rows),
            "conserved": True,
            "breakdown": {c: sum(1 for f in failures if f["failure_code"] == c)
                          for c in {f["failure_code"] for f in failures}},
            "samples": failures[:5]}}
        if failures:
            print(f"[video-object-stage] {len(failures)}/{len(rows)} 片失败已隔离(不炸批): "
                  f"{obj_parallel['object_stage_failures']['breakdown']}")
    else:
        plain = obj_df.to_pylist()
        if object_order == "largest_first":
            plain.sort(key=lambda r: r.pop("_input_order"))
        survivors = [{**r, "file_path": r.get(video_field)} for r in plain]
    obj_parallel = {**obj_parallel, "object_order": object_order}
    object_stage_s = time.perf_counter() - t0
    return survivors, object_stage_s, rows_in, stages, obj_parallel


# ─────────────────── segment → 代表帧(PyAV seek 中点)→ video_frames ───────────────────
# 失败码:成功帧数 + 失败数 == 输入段数(video_frame_failures 独立记)。
FRAME_FAIL_FILE_MISSING = "file_missing"
FRAME_FAIL_NO_VIDEO_STREAM = "no_video_stream"
FRAME_FAIL_MISSING_PTS = "missing_pts"
FRAME_FAIL_SEEK_FAILED = "seek_failed"
FRAME_FAIL_EMPTY_DECODE = "empty_decode"
FRAME_FAIL_JPEG_ENCODE = "jpeg_encode_failed"
FRAME_FAIL_DECODE_ERROR = "decode_error"

VIDEO_FRAME_FAILURE_FIELDS = (
    "segment_id", "parent_id", "root_object_id", "source_segment_path",
    "failure_code", "error_detail", "target_time_ms", "spec_fingerprint", "sampling_fingerprint",
)


def decode_representative_frame(segment_path: str, target_ms: float) -> dict[str, Any]:
    """PyAV seek 到中点前关键帧 → 前向解码 → 取中点前后候选 → select_representative_frame。

    返回 {"ok": True, frame_time_ms/source_pts/width/height/jpeg_bytes} 或
    {"ok": False, failure_code, error_detail}。真解码;失败明确分流不静默。
    - stream.start_time 归零基准:frame_time_ms=(pts-start_time)×time_base×1000;
    - 缺 pts 明确失败(禁 fps 推算);固定 rgb24→JPEG(quality 固定,可复现)。
    """
    import io
    if not os.path.exists(segment_path) or os.path.getsize(segment_path) <= 0:
        return {"ok": False, "failure_code": FRAME_FAIL_FILE_MISSING,
                "error_detail": f"missing/empty: {segment_path}"}
    try:
        import av
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "failure_code": FRAME_FAIL_DECODE_ERROR, "error_detail": f"av import: {e}"}
    try:
        with av.open(segment_path) as container:
            vstreams = [s for s in container.streams if s.type == "video"]
            if not vstreams:
                return {"ok": False, "failure_code": FRAME_FAIL_NO_VIDEO_STREAM, "error_detail": "no video stream"}
            stream = vstreams[0]
            tb = float(stream.time_base)
            start = int(stream.start_time or 0)
            target_s = float(target_ms) / 1000.0
            target_pts = start + (int(round(target_s / tb)) if tb > 0 else 0)
            try:
                container.seek(int(target_pts), stream=stream, backward=True, any_frame=False)
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "failure_code": FRAME_FAIL_SEEK_FAILED, "error_detail": f"seek: {e}"}
            before = after = None
            n = 0
            try:
                for frame in container.decode(stream):
                    if frame.pts is None:
                        return {"ok": False, "failure_code": FRAME_FAIL_MISSING_PTS,
                                "error_detail": "frame.pts is None"}
                    n += 1
                    t_ms = (int(frame.pts) - start) * tb * 1000.0
                    cand = {"frame_time_ms": t_ms, "source_pts": int(frame.pts), "_frame": frame}
                    if t_ms <= float(target_ms):
                        before = cand              # 持续更新:最后一个 <= 中点者
                    else:
                        after = cand               # 第一个 > 中点者 → 前后候选齐,停
                        break
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "failure_code": FRAME_FAIL_DECODE_ERROR, "error_detail": f"decode: {e}"}
            if n == 0:
                return {"ok": False, "failure_code": FRAME_FAIL_EMPTY_DECODE, "error_detail": "no frames decoded"}
            cands = [c for c in (before, after) if c is not None]
            chosen = select_representative_frame(
                [{"frame_time_ms": c["frame_time_ms"], "source_pts": c["source_pts"]} for c in cands],
                float(target_ms))
            frame = next(c["_frame"] for c in cands if c["source_pts"] == chosen["source_pts"])
            try:
                img = frame.to_image()  # 固定 rgb24 → PIL
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=_JPEG_QUALITY)
                jpeg = buf.getvalue()
                w, h = int(img.width), int(img.height)
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "failure_code": FRAME_FAIL_JPEG_ENCODE, "error_detail": f"jpeg: {e}"}
            if not jpeg:
                return {"ok": False, "failure_code": FRAME_FAIL_JPEG_ENCODE, "error_detail": "empty jpeg"}
            return {"ok": True, "frame_time_ms": float(chosen["frame_time_ms"]),
                    "source_pts": int(chosen["source_pts"]), "width": w, "height": h, "jpeg_bytes": jpeg}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "failure_code": FRAME_FAIL_DECODE_ERROR, "error_detail": f"{type(e).__name__}: {e}"}


def assemble_frame_or_failure(seg: Mapping[str, Any], res: Mapping[str, Any], sampling_fp: str) -> dict[str, Any]:
    """把 decode 结果 + segment 行装成 video_frame 行(ok)或 failure 行(纯,便于本机测)。
    frame.parent_id=segment_id、root_object_id=segment.parent_id;frame_index=0(一段一帧)。"""
    target_ms = float(seg["duration_ms"]) / 2.0
    base = {"segment_id": seg["segment_id"], "parent_id": seg["segment_id"],
            "root_object_id": seg["parent_id"], "source_segment_path": seg["segment_path"],
            "target_time_ms": target_ms, "spec_fingerprint": seg["spec_fingerprint"],
            "sampling_fingerprint": sampling_fp}
    if res.get("ok"):
        return {"ok": True, **base,
                "frame_id": frame_id_of(str(seg["segment_id"]), 0, sampling_fp), "frame_index": 0,
                "modality": "video", "sampling_strategy": _SAMPLING_STRATEGY,
                "frame_time_ms": float(res["frame_time_ms"]), "source_pts": int(res["source_pts"]),
                "width": int(res["width"]), "height": int(res["height"]), "jpeg_bytes": res["jpeg_bytes"]}
    return {"ok": False, **base, "failure_code": res["failure_code"], "error_detail": res.get("error_detail", "")}


def frame_row_to_transport(row: Mapping[str, Any]) -> str:
    """装配行 → daft.func 可回吐的 json 字符串:ok 行的裸 jpeg_bytes 换 base64(json 不吃 bytes)。
    必须**先 pop 再 dict**,否则 {**row} 已把 bytes 拷进去 → json.dumps 崩。"""
    if row.get("ok"):
        r = {k: v for k, v in row.items() if k != "jpeg_bytes"}
        r["jpeg_b64"] = base64.b64encode(row["jpeg_bytes"]).decode("ascii")
        return json.dumps(r)
    return json.dumps(dict(row))


def frame_row_from_transport(s: str) -> dict[str, Any]:
    """反向:json 字符串 → 行;ok 行的 jpeg_b64 还原为 jpeg_bytes(供写 Lance large_binary)。"""
    row = json.loads(s)
    if row.get("ok") and "jpeg_b64" in row:
        row["jpeg_bytes"] = base64.b64decode(row.pop("jpeg_b64"))
    return row


@dataclass(frozen=True)
class _KeywordCall:
    """注册表里的切分算子参数是关键字（threshold= / segment_time=），切分层按位置调用；可序列化。"""

    fn: Callable[..., str]
    keyword: str

    def __call__(self, src: str, value: float) -> str:
        return self.fn(src, **{self.keyword: value})


_FANOUT_KEYWORD = {"video_split_by_scene_mapper": "threshold", "video_split_by_duration_mapper": "segment_time"}


def bind_video_pipeline(pipeline: list[dict[str, Any]], stages: VideoSegmentStages, *,
                        task_id: str | None = None, seg_spec_override: Mapping[str, Any] | None = None):
    """声明 → 注册表实现。返回 (ledger, split_scene_fn, split_duration_fn, frame_fn)。

    绑定顺序 = 执行顺序：对象层（逐行，与 worker 同参数解析）→ 切分层 → 代表帧层。对象层算子声明在切分之后
    （例如时长过滤写在场景切分后面）会记为顺序不一致：执行器实际在切分前、对象层里跑它。
    显式 --seg-spec 与声明参数不同时，切分步骤记为被覆盖，记录不一致。
    """
    from registry import OPERATOR_CATALOG, resolve_filter_fn, resolve_mapper_fn
    from runner.op_ledger import OperatorLedger

    declared = [dict(s) for s in pipeline]
    if seg_spec_override is not None and dict(seg_spec_override) != segment_spec_from_pipeline(stages.fanout_steps):
        for step in declared:
            if step_dj_ops(step) in VIDEO_SEG_FANOUT_OPS:
                step["implicit"] = True  # 命令行覆盖了声明的切分参数
    ledger = OperatorLedger(declared, runner="two_layer_video_segments", task_id=task_id)
    for i, step in enumerate(declared):
        dj = step_dj_ops(step)
        if dj == "write_lance" or _seg_op_layer(dj) != "object":
            continue
        params = step.get("params") or {}
        resolver = resolve_filter_fn if OPERATOR_CATALOG[dj].category == "filter" else resolve_mapper_fn
        ledger.bind_row(i, dj, resolver(dj, params, use_official_media_ops=False))
    fns: dict[str, Callable[[str, float], str]] = {}
    for step in stages.fanout_steps:
        dj = step_dj_ops(step)
        fns[dj] = _KeywordCall(ledger.resolve(dj, "video_fanout"), _FANOUT_KEYWORD[dj])
    frame_fn = None
    if any(step_dj_ops(s) == "video_extract_frames_mapper" for s in stages.frame_steps):
        frame_fn = ledger.resolve("video_extract_frames_mapper", "video_frame")
    return (ledger, fns.get("video_split_by_scene_mapper"), fns.get("video_split_by_duration_mapper"), frame_fn)


def run_two_layer_video_segments(
    objects_uri: str,
    pipeline: list[dict[str, Any]],
    segments_out: str,
    *,
    video_field: str = "file_path",
    seg_spec: Mapping[str, Any] | None = None,
    fanout_partitions: int | None = None,
    use_ray: bool = False,
    object_partitions: int | None = None,
    frames_out: str | None = None,
    failures_out: str | None = None,
    frame_partitions: int | None = None,
    object_order: str = "input",
    task_id: str | None = None,
) -> dict[str, Any]:
    """video_segments 两层 staged 执行：object → segment fanout（物理切片）→ frame（代表帧派生）。

    seg_spec 未给时从 pipeline 的 split 算子参数推断（scene_threshold + segment_time_s）。
    fanout：`use_ray=True` 走 daft_video_fanout（按对象并行，调用方须已 set_runner_ray；
    fanout_partitions 是并行旋钮，默认 min(对象数,CPU)）；默认串行 python（既有基线行为）。
    返回 metrics：三段计时 / object_rows_in / object_rows_surviving / derived_rows /
    per_parent_counts / segments_uri / seg_spec / frame_ops_deferred / daft_parallel。
    """
    survivors, object_stage_s, rows_in, stages, obj_parallel = run_video_object_stage(
        objects_uri, pipeline, video_field=video_field, object_partitions=object_partitions,
        object_order=object_order)

    ledger, split_scene_fn, split_duration_fn, frame_fn = bind_video_pipeline(
        pipeline, stages, task_id=task_id, seg_spec_override=seg_spec)
    if seg_spec is None:
        seg_spec = segment_spec_from_pipeline(stages.fanout_steps)
    inject = {k: v for k, v in (("split_scene_fn", split_scene_fn), ("split_duration_fn", split_duration_fn))
              if v is not None}

    if use_ray:
        seg_rows, fanout_stage_s, parallel_info = daft_video_fanout(
            survivors, seg_spec, segments_out,
            fanout_partitions=fanout_partitions, use_ray=True, **inject)
    else:
        t1 = time.perf_counter()
        seg_rows = build_video_segment_rows(survivors, seg_spec, **inject)
        write_video_segments_lance(seg_rows, segments_out)
        fanout_stage_s = time.perf_counter() - t1
        parallel_info = {"runner": "python_serial", "fanout_partitions": 1,
                         "fanout_partitions_actual": 1, "parallel": False}

    # frame stage：含 video_extract_frames_mapper 则执行——每段 seek 中点抽代表帧 →
    # 独立 video_frames Lance + video_frame_failures(成功+失败==段数)；否则仅声明未跑。
    frame_op_names = [step_dj_ops(s) for s in stages.frame_steps]
    frame_metrics: dict[str, Any] | None = None
    if any(n == "video_extract_frames_mapper" for n in frame_op_names):
        # task 声明的采样口径必须与实现一致:本实现只做中点 seek;
        # task 若声明别的(如 all_keyframes)→ loud-fail,不让 task 语义与真实产物脱节。
        _decl = next((s.get("params", {}).get("frame_sampling_method")
                      for s in stages.frame_steps
                      if step_dj_ops(s) == "video_extract_frames_mapper"), None)
        validate_frame_sampling_method(_decl)
        f_out = frames_out or (segments_out.rstrip("/") + "__frames.lance")
        fail_out = failures_out or (segments_out.rstrip("/") + "__frame_failures.lance")
        t2 = time.perf_counter()
        frame_metrics = run_video_frame_stage(
            seg_rows, f_out, fail_out, use_ray=use_ray, frame_partitions=frame_partitions, frame_fn=frame_fn)
        frame_metrics["frame_stage_s"] = round(time.perf_counter() - t2, 6)

    counts = video_segment_rows_by_parent(seg_rows)
    return {
        "object_stage_s": round(object_stage_s, 6),
        "fanout_stage_s": round(fanout_stage_s, 6),
        "derived_stage_s": round(frame_metrics["frame_stage_s"], 6) if frame_metrics else 0.0,
        "total_e2e_s": round(object_stage_s + fanout_stage_s
                             + (frame_metrics["frame_stage_s"] if frame_metrics else 0.0), 6),
        "object_rows_in": rows_in,
        "object_rows_surviving": len(survivors),
        "derived_rows": len(seg_rows),
        "per_parent_counts": counts,
        "segments_uri": segments_out,
        "seg_spec": dict(seg_spec),
        "spec_fingerprint": seg_spec_fingerprint(seg_spec),
        "frame_ops_deferred": frame_op_names if frame_metrics is None else [],
        "frame_stage": frame_metrics,   # None=未跑;否则含 frames_uri/failures_uri/n_frames/n_failures/守恒
        "daft_parallel": parallel_info,
        "object_parallel": obj_parallel,   # 对象层 requested/actual 分区数（B3 object_stage 优化）
        "operator_execution": ledger.report(),
    }
