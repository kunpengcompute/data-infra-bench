"""两层表物化：media_objects（一行一原始对象）→ media_segments / video_frames
（一行一 segment/frame/keyframe，带 parent_id 回连）。

设计契约见 runner/segmentation_contract.py 的三项约束：
- 对象层是 load/index；对象层 → 派生层是核心 compute 负载，不是简单 ingest。
- **plannable spec**（uniform_fps / fixed_count / fixed_interval_ms / whole）：派生行由
  `plan_segments(duration, spec)` **确定性**生成，与解码器/引擎/架构无关 → 跨引擎/跨机
  只要对象集合同源 + 同 spec，派生层 `segment_plan_fingerprint` 必然相等（硬锁 2）。
- **keyframe spec**：依赖解码后 GOP，无法预先 plan，走 Daft 原生 `read_video_frames`
  （pipeline_builder._apply_native_video_extract_frames，B4），只能按帧计数语义比对（硬锁 3）。

本模块的 `build_segment_rows` 是**纯函数**（不 import daft/lance），承载 plannable 展开，
可本地单测；daft/lance 物化双写在 `materialize_two_layer`（IO 边界）。
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from runner.segmentation_contract import (
    is_plannable,
    normalize_spec,
    plan_segments,
    resolve_duration_ms,
    spec_fingerprint,
)

# 派生层（segment/frame）行的固定字段——写 media_segments / video_frames Lance 表用。
SEGMENT_FIELDS = (
    "parent_id",        # FK → media_objects.object_id/sample_id
    "segment_index",    # 对象内序号（0-based）
    "start_ms",
    "end_ms",
    "spec_fingerprint",  # 产生此派生层的 segmentation spec 指纹（可比性锚）
    "modality",
    "file_path",         # 反规范化：父对象路径，供派生层 compute 直接取原始对象
)


def _object_id(row: Mapping[str, Any]) -> str:
    oid = row.get("object_id") or row.get("sample_id")
    if oid is None:
        raise KeyError("object row 需要 object_id 或 sample_id 作为 parent_id")
    return str(oid)


# 时长口径统一走 segmentation_contract.resolve_duration_ms（单位由 key 名推断，内部 ms）。


def build_segment_rows(
    object_rows: Iterable[Mapping[str, Any]],
    spec: Mapping[str, Any],
    *,
    duration_key: str | None = None,
) -> list[dict[str, Any]]:
    """plannable spec：把 media_objects 确定性展开成派生层 segment/frame 行（带 parent_id）。

    纯函数、确定性、与解码器无关；keyframe spec 请走 read_video_frames（本函数拒绝）。
    行数 = Σ 每对象的 plan_segments 段数（uniform_fps/fixed_count/fixed_interval_ms/whole）。
    """
    ns = normalize_spec(spec)
    if not is_plannable(ns):
        raise ValueError(
            f"strategy {ns['strategy']!r} 非 plannable（解码器相关），"
            "keyframe 走 read_video_frames + 帧计数语义比对，不用本函数"
        )
    fp = spec_fingerprint(ns)
    out: list[dict[str, Any]] = []
    for obj in object_rows:
        pid = _object_id(obj)
        dur = resolve_duration_ms(obj, duration_key=duration_key)
        modality = obj.get("modality")
        file_path = obj.get("file_path")
        for seg in plan_segments(dur, ns):
            out.append({
                "parent_id": pid,
                "segment_index": seg["segment_index"],
                "start_ms": seg["start_ms"],
                "end_ms": seg["end_ms"],
                "spec_fingerprint": fp,
                "modality": modality,
                "file_path": file_path,
            })
    return out


def segment_rows_by_parent(segment_rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """按 parent_id 汇总每对象派生段数——派生层「计数」语义比对（compare_derived_semantic）的输入。"""
    counts: dict[str, int] = {}
    for r in segment_rows:
        counts[str(r["parent_id"])] = counts.get(str(r["parent_id"]), 0) + 1
    return counts


def _normalize_path(p: Any) -> str:
    """回连键归一：去掉 file:// scheme（read_video_frames 的 path 带 scheme，对象 file_path 不带）。"""
    s = str(p)
    if s.startswith("file://"):
        s = s[len("file://"):]
    return s


def link_frames_to_objects(
    frame_rows: Iterable[Mapping[str, Any]],
    object_rows: Iterable[Mapping[str, Any]],
    *,
    frame_path_key: str = "path",
    frame_index_key: str = "frame_index",
    frame_time_key: str = "frame_time",
) -> list[dict[str, Any]]:
    """keyframe 路径：把 Daft `read_video_frames` 产出的帧行按 path 回连 media_objects，
    补上 parent_id，产出与 plannable 同形（SEGMENT_FIELDS）的派生层行。

    keyframe 依赖解码后 GOP、无法预先 plan（硬锁 2）→ 派生行由真实抽帧结果生成，spec_fingerprint
    记 keyframe spec；跨引擎/跨架构只按**帧计数**语义比对（compare_derived_semantic），不比帧字节。
    帧的 file_path == 对象 file_path 是回连键（read_video_frames 的 path 列即原视频路径）。
    """
    fp = spec_fingerprint({"strategy": "keyframe"})
    by_path: dict[str, Mapping[str, Any]] = {}
    for obj in object_rows:
        if obj.get("file_path") is not None:
            by_path[_normalize_path(obj["file_path"])] = obj
    out: list[dict[str, Any]] = []
    for fr in frame_rows:
        raw_path = str(fr.get(frame_path_key))
        # read_video_frames 的 path 列带 file:// scheme（如 file:///tmp/v0.mp4），
        # 对象 file_path 是裸路径 → 归一后回连，避免 scheme 差异导致假不匹配。
        obj = by_path.get(_normalize_path(raw_path))
        if obj is None:
            raise KeyError(f"帧 path {raw_path!r} 未匹配到 media_objects（回连失败，检查同源）")
        t_ms = int(round(float(fr.get(frame_time_key, 0.0)) * 1000))
        out.append({
            "parent_id": _object_id(obj),
            "segment_index": int(fr.get(frame_index_key, 0)),
            "start_ms": t_ms,
            "end_ms": t_ms,           # 帧是瞬时（start==end）
            "spec_fingerprint": fp,
            "modality": obj.get("modality"),
            "file_path": _normalize_path(raw_path),  # 存裸路径，供派生层 compute 取原始对象
        })
    return out


def _clean_lance_for_overwrite(uri: str) -> None:
    """真·overwrite：删旧本地 Lance 数据集，避免 daft sink 把新表 cast 到旧 schema。"""
    import shutil
    from pathlib import Path

    if "://" in uri:
        return
    p = Path(uri)
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    elif p.exists():
        p.unlink()


def materialize_segments_lance(
    object_rows: Iterable[Mapping[str, Any]],
    spec: Mapping[str, Any],
    segments_uri: str,
    *,
    duration_key: str | None = None,
) -> list[dict[str, Any]]:
    """plannable：media_objects → media_segments/video_frames 派生 Lance 表（真替换 overwrite）。

    IO 边界（需 daft），故 daft 在函数内 import；纯展开逻辑在 build_segment_rows（已单测）。
    返回写入的派生行，供调用方核对计数 / segment_plan_fingerprint。
    """
    import daft

    seg_rows = build_segment_rows(object_rows, spec, duration_key=duration_key)
    _clean_lance_for_overwrite(segments_uri)
    if seg_rows:
        daft.from_pylist(seg_rows).write_lance(segments_uri, mode="overwrite")
    else:
        # 派生为空也要写**带 schema 的空表**：下游读到 0 行，而非「表不存在」读失败。
        _write_empty_segments_lance(segments_uri)
    return seg_rows


def _segment_arrow_schema():
    """media_segments/video_frames 派生表的固定 Arrow schema（供空表写入用）。"""
    import pyarrow as pa

    return pa.schema([
        ("parent_id", pa.large_string()),
        ("segment_index", pa.int64()),
        ("start_ms", pa.int64()),
        ("end_ms", pa.int64()),
        ("spec_fingerprint", pa.large_string()),
        ("modality", pa.large_string()),
        ("file_path", pa.large_string()),
    ])


def _write_empty_segments_lance(segments_uri: str) -> None:
    import lance
    import pyarrow as pa

    lance.write_dataset(pa.Table.from_pylist([], schema=_segment_arrow_schema()),
                        segments_uri, mode="overwrite")
