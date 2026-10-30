#!/usr/bin/env python3
"""端到端两层表：canonical media_objects Lance → media_segments / video_frames 派生 Lance。

对象层是 load/index；对象层 → 派生层是核心 compute 负载（runner/segmentation_contract.py
的约束）。两类 spec：
  - **plannable**（uniform_fps / fixed_count / fixed_interval_ms / whole）：由 duration + spec
    确定性展开（two_layer.build_segment_rows），与解码器无关，跨架构 plan 指纹稳定。
  - **keyframe**：Daft 原生 `read_video_frames` 抽帧后按 file_path 回连对象补 parent_id
    （two_layer.link_frames_to_objects），只做帧计数语义比对，不锚帧字节。

时长口径：优先对象自带 duration_ms/duration_s（canonical metadata）；缺则 ffprobe 补
（plannable 必须有时长，**缺且 ffprobe 失败则 loud fail**，不静默跳过）。

分层：纯展开/回连逻辑在 runner/two_layer.py（已单测）；本脚本是 IO 编排（读/写 Lance、ffprobe），
lance/daft 延迟 import，属 I/O 边界。

用法::

    python scripts/data/build_two_layer.py \\
        --objects-lance $DE/fixtures/canonical/msrvtt_video.lance \\
        --segments-out  $DE/fixtures/canonical/msrvtt_video_frames.lance \\
        --spec '{"strategy":"fixed_count","count":8}' --verify

    # keyframe（真实抽帧，需 PyAV）
    python scripts/data/build_two_layer.py \\
        --objects-lance $DE/fixtures/canonical/msrvtt_video.lance \\
        --segments-out  $DE/fixtures/canonical/msrvtt_keyframes.lance \\
        --spec '{"strategy":"keyframe"}' --frame-height 224 --frame-width 224 --verify
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]  # runner/ 与 scripts/ 挂根下（同 build_media_lance）
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from runner import segmentation_contract as sc  # noqa: E402
from runner import two_layer as tl  # noqa: E402


def ensure_durations(object_rows: list[dict], *, use_ffprobe: bool = True) -> None:
    """plannable 前置：保证每个对象有可解析时长。缺则 ffprobe(file_path) 补 duration_s。

    **loud fail**：缺时长且 ffprobe 不可用/失败 → 抛错（不静默跳过，保基准诚实）。
    keyframe spec 不需要时长，调用方不必调本函数。
    """
    from ops.audio_ops import _ffprobe_duration  # ffprobe format=duration，音视频通用

    for r in object_rows:
        try:
            sc.resolve_duration_ms(r)  # 有则通过
            continue
        except KeyError:
            pass
        if not use_ffprobe:
            raise KeyError(f"对象 {r.get('object_id') or r.get('sample_id')} 缺时长且 --no-ffprobe")
        fp = r.get("file_path")
        if not fp:
            raise KeyError(f"对象缺 file_path，无法 ffprobe 补时长：{r}")
        r["duration_s"] = float(_ffprobe_duration(str(fp)))  # ffprobe 失败会抛，即 loud fail


def build_plannable(object_rows: list[dict], spec: dict, segments_uri: str) -> list[dict]:
    ensure_durations(object_rows)
    return tl.materialize_segments_lance(object_rows, spec, segments_uri)


def build_keyframe(object_rows: list[dict], segments_uri: str, *, height: int, width: int) -> list[dict]:
    """keyframe：Daft read_video_frames 抽帧 → 回连对象 → 写派生 Lance。"""
    import daft
    from runner.pipeline_builder import _apply_native_video_extract_frames

    paths = [r["file_path"] for r in object_rows if r.get("file_path")]
    if not paths:
        raise ValueError("无 file_path 可抽帧")
    frames_df, _ = _apply_native_video_extract_frames(
        daft.from_pydict({"path": paths}), "path",
        {"frame_sampling_method": "all_keyframes", "image_height": height, "image_width": width},
    )
    seg_rows = tl.link_frames_to_objects(frames_df.to_pylist(), object_rows)
    tl._clean_lance_for_overwrite(segments_uri)
    if seg_rows:
        daft.from_pylist(seg_rows).write_lance(segments_uri, mode="overwrite")
    else:
        tl._write_empty_segments_lance(segments_uri)
    return seg_rows


def verify_segments(segments_uri: str, seg_rows: list[dict], spec: dict, object_rows: list[dict]) -> None:
    import lance

    t = lance.dataset(segments_uri).to_table()
    counts = tl.segment_rows_by_parent(seg_rows)
    print(f"[two-layer] segments_uri={segments_uri}")
    print(f"[two-layer] derived_rows={t.num_rows} objects={len(object_rows)} "
          f"spec={sc.normalize_spec(spec)['strategy']}")
    print(f"[two-layer] per-parent counts={counts}")
    for f in ("parent_id", "segment_index", "start_ms", "end_ms", "spec_fingerprint"):
        assert f in t.schema.names, f"派生表缺字段 {f}"
    if sc.is_plannable(spec):
        # plannable：派生层同源锚（硬锁 2）——对象同源 + 同 spec → plan 指纹稳定
        fp = sc.segment_plan_fingerprint(object_rows, spec)
        print(f"[two-layer] segment_plan_fingerprint={fp}")
    print("[two-layer][PASS] derived layer written and parent-linked")


def main() -> int:
    ap = argparse.ArgumentParser(description="build two-layer media_objects -> segments/frames Lance")
    ap.add_argument("--objects-lance", required=True, help="canonical media_objects Lance 路径")
    ap.add_argument("--segments-out", required=True, help="派生 media_segments/video_frames Lance 输出路径")
    ap.add_argument("--spec", required=True, help='segmentation spec JSON，如 {"strategy":"fixed_count","count":8}')
    ap.add_argument("--frame-height", type=int, default=224, help="keyframe 抽帧 resize 高")
    ap.add_argument("--frame-width", type=int, default=224, help="keyframe 抽帧 resize 宽")
    ap.add_argument("--no-ffprobe", action="store_true", help="缺时长不 ffprobe 补（缺则直接 loud fail）")
    ap.add_argument("--verify", action="store_true", help="写后回读校验并打印计数/plan 指纹")
    args = ap.parse_args()

    spec = json.loads(args.spec)

    import daft

    object_rows = daft.read_lance(args.objects_lance).to_pylist()
    if not object_rows:
        raise SystemExit(f"[two-layer][ERR] 对象层为空：{args.objects_lance}")

    if sc.is_plannable(spec):
        if args.no_ffprobe:
            ensure_durations(object_rows, use_ffprobe=False)
        seg_rows = build_plannable(object_rows, spec, args.segments_out)
    else:  # keyframe
        seg_rows = build_keyframe(object_rows, args.segments_out,
                                  height=args.frame_height, width=args.frame_width)

    print(f"[two-layer] wrote {len(seg_rows)} derived rows from {len(object_rows)} objects "
          f"-> {args.segments_out}")
    if args.verify:
        verify_segments(args.segments_out, seg_rows, spec, object_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
