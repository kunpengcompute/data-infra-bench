"""视频两层 pipeline 切分：把一条 video pipeline 按算子层拆成
object stage → fan-out(extract_frames) → derived stage（设计 0703 口径 ④）。

要点：
- `video_extract_frames_mapper` 是 objects → video_frames 的 fan-out 边界。
- **按算子层归类切分，不按文本位置**：`video_motion_score_filter` 吃 video path、用 ffmpeg
  跑整段视频，是**对象层**算子 → 即便 JSON 里写在 extract 之后，也归到 object stage
  在 extract 之前执行（不放到 frame 层）。真正的帧级 motion 需另立算子（frame_motion_score_filter）。
- derived stage 只放真正消费 frame/segment 的算子（aesthetics/caption/embedding/frame 质量）；
  现无真实 frame 级 CPU 算子 → 两条目标链 derived stage 为空，只产出 video_frames Lance。

本模块 `partition_video_pipeline` 是**纯函数**（不 import daft），可本地单测；
staged 执行 + 计时 + 写派生 Lance 在 run_two_layer_video（IO 边界）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from registry import step_dj_ops

FANOUT_OP = "video_extract_frames_mapper"

# 对象/clip 层：吃 video path、整段处理或生成新 clip（转码/缩放/时长/分辨率/整段 motion/切分）。
VIDEO_OBJECT_LAYER_OPS = frozenset({
    "video_ffmpeg_wrapped_mapper",
    "video_resize_resolution_mapper",
    "video_duration_filter",
    "video_resolution_filter",
    "video_motion_score_filter",       # 整段 ffmpeg → 对象层（设计 ④.3）
    "video_split_by_scene_mapper",     # 生成新 clip → 对象/clip 层
    "video_split_by_duration_mapper",
})

# 派生（frame/segment）层：真正消费帧/片段的算子（含 GPU，暂不在本轮跑）。
VIDEO_DERIVED_LAYER_OPS = frozenset({
    "video_aesthetics_filter",
    "video_captioning_from_vlm_mapper",
    # frame_motion_score_filter 等未来帧级算子在此扩展
})


@dataclass(frozen=True)
class VideoStages:
    object_steps: list[dict[str, Any]]
    fanout_step: dict[str, Any]
    derived_steps: list[dict[str, Any]]


def op_layer(dj_ops: str) -> str:
    """算子层：object | fanout | derived。未知算子 loud fail（防新算子漏归类）。"""
    if dj_ops == FANOUT_OP:
        return "fanout"
    if dj_ops in VIDEO_OBJECT_LAYER_OPS:
        return "object"
    if dj_ops in VIDEO_DERIVED_LAYER_OPS:
        return "derived"
    raise KeyError(f"video 算子 {dj_ops!r} 未归类到 object/fanout/derived（two_layer_pipeline 覆盖缺口）")


def partition_video_pipeline(pipeline: list[dict[str, Any]]) -> VideoStages:
    """按算子层把 video pipeline 切成 object / fanout / derived 三段（纯，确定性）。

    - 必须恰有一个 fan-out（extract_frames）算子。
    - object/derived 段各自**保持原相对顺序**；motion 等对象层算子即使原本在 extract 之后，
      也被归到 object 段（在 fan-out 之前执行）。
    - sink（write_lance）不在此处理：两层 pipeline 的派生写回由 runner 显式负责。
    """
    object_steps: list[dict[str, Any]] = []
    derived_steps: list[dict[str, Any]] = []
    fanout: dict[str, Any] | None = None
    for step in pipeline:
        dj = step_dj_ops(step)
        if dj == "write_lance":
            continue  # 派生写回由 runner 接管，不当普通算子
        layer = op_layer(dj)
        if layer == "fanout":
            if fanout is not None:
                raise ValueError("一条 video pipeline 只能有一个 extract_frames fan-out 边界")
            fanout = step
        elif layer == "object":
            object_steps.append(step)
        else:
            derived_steps.append(step)
    if fanout is None:
        raise ValueError("two 层 video pipeline 必须包含 video_extract_frames_mapper（fan-out 边界）")
    return VideoStages(object_steps=object_steps, fanout_step=fanout, derived_steps=derived_steps)


def run_object_stage(
    objects_uri: str,
    pipeline: list[dict[str, Any]],
    *,
    video_field: str = "file_path",
    object_partitions: int | None = None,
) -> tuple[list[dict[str, Any]], float, int, "VideoStages", dict[str, Any]]:
    """对象层执行：读 media_objects → 跑对象/clip 层算子（过滤淘汰对象）→ 物化存活对象。

    返回 (obj_for_link, object_stage_s, rows_in, stages)，其中 obj_for_link 的 `file_path`
    已改写为对象层输出路径（可能是转码后的 clip），供 fan-out 抽帧直接取用。
    抽出为独立函数，便于 ⑤ 让**同一份存活对象**分别过 Daft / DJ 两侧 fanout（同源 fanout 输入）。
    """
    import time

    import daft

    from runner.pipeline_builder import _apply_single_step

    import platform

    from runner.object_parallel import (apply_object_partitions, resolve_object_partitions,
                                        validate_object_partitions)

    stages = partition_video_pipeline(pipeline)
    validate_object_partitions(object_partitions)  # 负值 loud-fail,早于 read
    obj_df = daft.read_lance(objects_uri)
    rows_in = obj_df.count_rows()
    # 对象层分区并行(设计裁定 2026-07-25 立项):让转码/缩放/探测等对象算子跨 Ray worker 并行,
    # 消 object_stage 串行地板(perf 显示 worker 空转)。Ray 下生效,NativeRunner no-op。
    # 显式 object_partitions 恒优先;否则 apply 授权时用标定 N=min(对象数,cpu)(object_partitions_media_v1),
    # apply 关 → None 保持串行基线。N=1/None → 不分区;仅分区,不改算子/转码逻辑。
    object_partitions = resolve_object_partitions(object_partitions, rows_in, arch=platform.machine())
    obj_df, obj_parallel = apply_object_partitions(obj_df, object_partitions)

    t0 = time.perf_counter()
    cur = video_field
    for i, step in enumerate(stages.object_steps):
        obj_df, cur = _apply_single_step(obj_df, cur, step, seq=i)
    surviving = obj_df.to_pylist()  # 物化对象层，得到存活对象
    object_stage_s = time.perf_counter() - t0

    # 存活对象：parent_id=object_id/sample_id；抽帧用**对象层输出路径** cur（可能是转码后 clip）
    obj_for_link = [{**r, "file_path": r.get(cur, r.get(video_field))} for r in surviving]
    return obj_for_link, object_stage_s, rows_in, stages, obj_parallel


def daft_fanout(
    obj_for_link: list[dict[str, Any]],
    spec: dict[str, Any],
    segments_out: str,
    *,
    frame_height: int = 224,
    frame_width: int = 224,
    fanout_partitions: int | None = None,
    use_ray: bool = False,
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    """Daft 侧 fan-out：keyframe=read_video_frames(PyAV) / plannable=plan → 派生帧行，
    回连 parent_id，写一张 video_frames Lance 派生表。
    返回 (seg_rows, fanout_stage_s, parallel_info)。

    **真并行旋钮**（P-4：video_clip/video_vectorize 修假扫描，2026-07-22）：keyframe 抽帧是
    PyAV 解码密集负载——**读帧前**对视频对象 df `into_partitions`，让解码 UDF 跨分区/worker 并行。
    与 audio 同口径：`into_partitions` 只在 **RayRunner** 下真分区（NativeRunner 是 no-op，不发无效
    警告，串行诚实）；故仅 use_ray=True 才分区。parallel_info 记 requested/actual 分区数供每点校验。"""
    import time

    import daft

    from runner import segmentation_contract as sc
    from runner import two_layer as tl
    from runner.pipeline_builder import _apply_native_video_extract_frames

    t1 = time.perf_counter()
    nparts = 1
    requested = 1  # plannable/native 不分区 → 1；仅 keyframe+use_ray 才真请求分区
    _uncalibrated = False  # use_ray 但未显式给 fanout_partitions(video 无对象/区标定)→ 默认不分区
    if sc.is_plannable(spec):
        seg_rows = tl.build_segment_rows(obj_for_link, spec)
    else:  # keyframe：真实抽帧（PyAV 解码）——并行轴在此
        paths = [r["file_path"] for r in obj_for_link if r.get("file_path")]
        if paths:
            pdf = daft.from_pydict({"path": paths})
            if use_ray:  # 读帧前真分区（Ray 下生效；NativeRunner no-op）
                if fanout_partitions:  # 显式 fanout_partitions 恒优先
                    requested = fanout_partitions
                else:
                    # keyframe 抽帧=keyframe_frames 结构。apply 开且有 active keyframe 标定规则 → 用策略常数;
                    # 当前 media_fanout_video_v1 为 draft(无 keyframe scale 实测)→ resolve_fanout_default 返回 None
                    # → 默认不额外分区(1),不臆造常数(设计裁定 2026-07-25:证据不足不伪装 derived)。
                    from runner.parallelism_apply import resolve_fanout_default
                    from runner.ray_profile import profile_partitions
                    _rec = (profile_partitions(len(paths))
                            or resolve_fanout_default("objects", len(paths), workload_kind="keyframe_frames"))
                    if _rec:
                        requested = _rec
                    else:
                        requested = 1
                        _uncalibrated = True
                pdf = pdf.into_partitions(requested)
                nparts = requested
                try:
                    nparts = pdf.num_partitions()  # actual（读不到则退回 requested）
                except Exception:
                    pass
            frames_df, _ = _apply_native_video_extract_frames(
                pdf, "path",
                {"frame_sampling_method": "all_keyframes",
                 "image_height": frame_height, "image_width": frame_width})
            seg_rows = tl.link_frames_to_objects(frames_df.to_pylist(), obj_for_link)
        else:
            seg_rows = []
    tl._clean_lance_for_overwrite(segments_out)
    if seg_rows:
        daft.from_pylist(seg_rows).write_lance(segments_out, mode="overwrite")
    else:
        tl._write_empty_segments_lance(segments_out)
    fanout_stage_s = time.perf_counter() - t1
    parallel_info = {
        "runner": "ray" if use_ray else "native",
        "fanout_partitions_requested": requested,
        "fanout_partitions_actual": nparts,
        "parallel": bool(use_ray and nparts > 1),
        "n_objects": len(obj_for_link),
        "uncalibrated_default": _uncalibrated,  # True=use_ray 但未显式给 F,默认不分区(video 未标定)
    }
    return seg_rows, fanout_stage_s, parallel_info


def run_two_layer_video(
    objects_uri: str,
    pipeline: list[dict[str, Any]],
    spec: dict[str, Any],
    segments_out: str,
    *,
    video_field: str = "file_path",
    frame_height: int = 224,
    frame_width: int = 224,
    fanout_partitions: int | None = None,
    use_ray: bool = False,
    object_partitions: int | None = None,
) -> dict[str, Any]:
    """两层 video pipeline staged 执行（设计 ④）：object → fan-out → derived，三段分别计时。

    - object stage：对象/clip 层算子（转码/缩放/时长/分辨率/整段 motion）作用于 video 对象；
      过滤会淘汰对象，只有存活对象进入 fan-out。
    - fan-out stage：extract_frames（keyframe=read_video_frames / plannable=plan）→ 派生帧行，
      按 parent_id 回连对象，**写一张 video_frames Lance 派生表**（不重写 media_objects）。
    - derived stage：真正的 frame/segment 级算子（本轮两条 CPU 链为空；GPU 不在本轮）。
    返回 metrics：object_stage_s / fanout_stage_s / derived_stage_s / total_e2e_s /
    object_rows_in / object_rows_surviving / derived_rows / per_parent_counts。
    """
    import time

    from runner import two_layer as tl

    obj_for_link, object_stage_s, rows_in, stages, obj_parallel = run_object_stage(
        objects_uri, pipeline, video_field=video_field, object_partitions=object_partitions)

    # ---- fan-out stage ----（真并行旋钮：Ray 下 into_partitions；native 串行）
    seg_rows, fanout_stage_s, parallel_info = daft_fanout(
        obj_for_link, spec, segments_out, frame_height=frame_height, frame_width=frame_width,
        fanout_partitions=fanout_partitions, use_ray=use_ray)

    # ---- derived stage ----（本轮两条 CPU 链为空；GPU aesthetics/caption 不跑）
    t2 = time.perf_counter()
    derived_ran = [step_dj_ops(s) for s in stages.derived_steps]
    derived_stage_s = time.perf_counter() - t2

    surviving = obj_for_link
    counts = tl.segment_rows_by_parent(seg_rows)
    return {
        "object_stage_s": round(object_stage_s, 6),
        "fanout_stage_s": round(fanout_stage_s, 6),
        "derived_stage_s": round(derived_stage_s, 6),
        "total_e2e_s": round(object_stage_s + fanout_stage_s + derived_stage_s, 6),
        "object_rows_in": rows_in,
        "object_rows_surviving": len(surviving),
        "derived_rows": len(seg_rows),
        "per_parent_counts": counts,
        "segments_uri": segments_out,
        "derived_ops_deferred": derived_ran,  # 声明本轮未跑的派生层算子（如 GPU）
        "parallel_info": parallel_info,        # fanout runner/requested/actual 分区数（P-4 修假扫描）
        "object_parallel": obj_parallel,       # 对象层 requested/actual 分区数（B3 object_stage 优化）
    }
