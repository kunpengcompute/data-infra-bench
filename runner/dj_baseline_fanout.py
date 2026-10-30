"""DJ baseline 侧 fan-out：同一份 media_objects + 同一 spec，用 DJ/stand-in（ffmpeg）抽帧，
按 parent_id 产派生计数——供 ⑤ 跨引擎 derived-count compare 的对照侧。

- **keyframe**：ffmpeg `select=eq(pict_type,I)`（ops.video_ops.dj_video_extract_frames）→ 数关键帧 jpg。
  这正是 Daft 原生 `read_video_frames`(PyAV) vs DJ(ffmpeg) 的**真实解码差异面**（GOP 边界可能 ±1）。
- **plannable**：plan_segments(duration, spec)——与 Daft 侧同一确定性计划，逐 parent 应精确相等，
  用来证明 spec/parent_id 链路本身没错（不依赖 decoder）。

**不重新扫目录**（rule 4 同源）：object_rows 由调用方从同一份 objects Lance 载入并传入，
本模块只对这批对象做 fan-out；source_object_fingerprint 由调用方计算并写入结果侧。
"""
from __future__ import annotations

import os
import time
from typing import Any, Mapping

from runner.segmentation_contract import is_plannable, spec_fingerprint
from runner.two_layer import build_segment_rows, segment_rows_by_parent

_FRAME_EXTS = (".jpg", ".jpeg", ".png")


def _object_id(row: Mapping[str, Any]) -> str:
    oid = row.get("object_id") or row.get("sample_id")
    if oid is None:
        raise KeyError("object row 需要 object_id 或 sample_id 作为 parent_id")
    return str(oid)


def _count_frames_dir(out_dir: str) -> int:
    """数 DJ 抽帧目录里的帧图片数（keyframe_*.jpg / frame_*.jpg）。"""
    if not out_dir or not os.path.isdir(out_dir):
        return 0
    n = 0
    for _root, _dirs, files in os.walk(out_dir):
        n += sum(1 for f in files if f.lower().endswith(_FRAME_EXTS))
    return n


def dj_fanout_counts(
    object_rows: list[Mapping[str, Any]],
    spec: Mapping[str, Any],
    *,
    video_field: str = "file_path",
    duration_key: str | None = None,
) -> tuple[dict[str, int], float, list[dict[str, Any]]]:
    """DJ 侧 fan-out，返回 (counts_by_parent, dj_fanout_stage_s, per_parent_records)。

    per_parent_records 字段与 Daft 侧对齐（rule 5）：
      parent_id / derived_count / spec_fingerprint / engine="dj"
    （source_object_fingerprint 由调用方补，因为它是表级同源锚）。
    计时只覆盖 fan-out 本身（rule 6：不混进 object_stage）。
    """
    fp = spec_fingerprint(spec)
    t0 = time.perf_counter()
    if is_plannable(spec):
        # plannable：与 Daft 同一确定性计划（DJ 侧不必真跑 ffmpeg 抽帧，计划即计数）。
        seg_rows = build_segment_rows(object_rows, spec, duration_key=duration_key)
        counts = segment_rows_by_parent(seg_rows)
    else:
        # keyframe：真正用 ffmpeg 抽关键帧（解码差异面），数目录里的帧文件。
        from ops.video_ops import dj_video_extract_frames

        counts = {}
        for r in object_rows:
            pid = _object_id(r)
            path = r.get(video_field) or r.get("file_path")
            if not path:
                counts[pid] = 0
                continue
            out_dir = dj_video_extract_frames(str(path), frame_sampling_method="all_keyframes")
            counts[pid] = _count_frames_dir(out_dir)
    dj_fanout_stage_s = time.perf_counter() - t0

    records = [
        {"parent_id": pid, "derived_count": cnt, "spec_fingerprint": fp, "engine": "dj"}
        for pid, cnt in sorted(counts.items())
    ]
    return counts, dj_fanout_stage_s, records


def dj_audio_fanout_physical(
    survivors: list[Mapping[str, Any]],
    spec: Mapping[str, Any],
    seg_dir: str,
    *,
    dry_run_plan: bool = False,
) -> tuple[dict[str, int], float, list[dict[str, Any]]]:
    """DJ baseline 侧 audio fan-out：同一份存活对象 + 同一 spec，**真实** ffmpeg 物理切片
    （DJ stand-in = 顺序循环，对照 Daft 并行）。计数基准来自同一 plan（plannable → 与 Daft exact）。

    返回 (counts_by_parent, dj_fanout_stage_s, seg_rows)。seg_rows 含富元数据，供落 JSONL + duration 校验。
    切片边界由 plan 定（不用 segment muxer 自由分片）；两侧真跑保证 fanout 是真实负载（非 metadata-only）。
    """
    from runner import two_layer_audio as tla

    t0 = time.perf_counter()
    plan = tla.build_audio_plan(list(survivors), spec)
    seg_rows = tla.materialize_plan_physical(plan, seg_dir, dry_run_plan=dry_run_plan)
    dj_fanout_stage_s = time.perf_counter() - t0
    counts = tla.audio_segment_rows_by_parent(seg_rows)
    return counts, dj_fanout_stage_s, seg_rows
