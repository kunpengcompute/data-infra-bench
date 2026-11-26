"""Explicit source-timeline segment candidate; legacy layer partitioning is unchanged."""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path


def plan_source_segments(duration_s, scene_times, *, segment_time_s=4.0,
                         duration_filter_scope="segment", max_duration_s=600.0, min_duration_s=0.0,
                         original_source_duration_prevalidated=False):
    if duration_filter_scope not in {"source", "segment"}:
        raise ValueError("duration_filter_scope must be source or segment")
    if type(original_source_duration_prevalidated) is not bool or (
            original_source_duration_prevalidated and duration_filter_scope != "source"):
        raise ValueError("original source prevalidation is only valid for source scope")
    if not all(math.isfinite(x) and x > 0 for x in (duration_s, segment_time_s, max_duration_s)):
        raise ValueError("finite positive durations required")
    if not math.isfinite(min_duration_s) or not 0 <= min_duration_s <= max_duration_s:
        raise ValueError("invalid minimum duration")
    if (duration_filter_scope == "source" and not original_source_duration_prevalidated
            and not min_duration_s <= duration_s <= max_duration_s):
        return []
    if any(not math.isfinite(t) or t < 0 or t > duration_s for t in scene_times):
        raise ValueError("invalid source scene time")
    boundaries = sorted({0.0, duration_s, *scene_times})
    rows = []
    for scene_index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        # Segment-scope filtering acts on scenes, before the subsequent fixed-duration split.
        if duration_filter_scope == "segment" and not min_duration_s <= end - start <= max_duration_s:
            continue
        cursor = start
        while cursor < end - 1e-9:
            stop = min(end, cursor + segment_time_s)
            rows.append({"segment_index": len(rows), "scene_index": scene_index,
                         "source_start_ms": cursor * 1000, "source_end_ms": stop * 1000})
            cursor = stop
    return rows


def probe_source_video(source: str) -> dict:
    from ops.video_ops import _find_ffprobe

    # Keep the source frame timeline; encoded output durations are never accumulated as source timestamps.
    probe = subprocess.run([_find_ffprobe(), "-v", "error", "-select_streams", "v:0",
                            "-show_frames", "-show_streams", "-of", "json", source],
                           check=True, capture_output=True, text=True)
    metadata = json.loads(probe.stdout)
    stream = metadata["streams"][0]
    start_time = float(stream.get("start_time", 0))
    if not math.isfinite(start_time) or abs(start_time) > 1e-6:
        raise ValueError("nonzero source start_time is not supported by this candidate; no synthetic rebasing")
    pts = [float(frame["best_effort_timestamp_time"]) for frame in metadata["frames"]]
    if not pts or any(not math.isfinite(p) for p in pts) or pts != sorted(set(pts)):
        raise ValueError("source frame timestamps missing, duplicated or not monotonic")
    duration = float(stream["duration"])
    if not math.isfinite(duration) or duration <= 0 or pts[0] < -1e-9 or pts[-1] >= duration + 1e-9:
        raise ValueError("source duration/frame extent is invalid; no fabricated timeline")
    digest = hashlib.sha256(json.dumps({"duration": duration, "pts": pts}, sort_keys=True).encode()).hexdigest()
    return {"duration_s": duration, "frame_times_s": pts, "clock_sha256": digest}


def split_source_video(source: str, out: Path, *, threshold=0.3, segment_time_s=4.0,
                       duration_filter_scope="segment", max_duration_s=600.0, min_duration_s=0.0,
                       physical_scene_stage=False, original_source_duration_prevalidated=False):
    from ops.video_ops import _detect_scene_times, _find_ffmpeg
    from ops._ffmpeg_utils import limit_threads

    start_probe = time.perf_counter()
    clock = probe_source_video(source)
    probe_s = time.perf_counter() - start_probe
    pts, duration = clock["frame_times_s"], clock["duration_s"]
    start_scan = time.perf_counter()
    scenes = _detect_scene_times(source, threshold, strict=True)
    scan_s = time.perf_counter() - start_scan
    plan = plan_source_segments(duration, scenes, segment_time_s=segment_time_s,
                                duration_filter_scope=duration_filter_scope, max_duration_s=max_duration_s,
                                min_duration_s=min_duration_s,
                                original_source_duration_prevalidated=original_source_duration_prevalidated)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    scene_files = {}
    scene_s = 0.0

    def encode_window(input_path, start, end, target):
        subprocess.run(limit_threads([_find_ffmpeg(), "-nostdin", "-v", "error", "-i", input_path,
                        "-ss", str(start), "-t", str(end - start), "-map", "0:v:0", "-map", "0:a?",
                        "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-c:a", "aac", str(target)]),
                       check=True, capture_output=True)

    if physical_scene_stage:
        (out / "scenes").mkdir()
        boundaries = sorted({0.0, duration, *scenes})
        for scene_index in sorted({row["scene_index"] for row in plan}):
            start_index = bisect.bisect_left(pts, boundaries[scene_index] - 1e-9)
            end_index = bisect.bisect_left(pts, boundaries[scene_index + 1] - 1e-9)
            start = pts[start_index]
            end = pts[end_index] if end_index < len(pts) else duration
            target = out / "scenes" / f"scene_{scene_index:06d}.mp4"
            stage_start = time.perf_counter()
            if scenes:
                encode_window(source, start, end, target)
            else:
                subprocess.run(limit_threads([_find_ffmpeg(), "-nostdin", "-v", "error", "-i", source,
                                "-map", "0:v:0", "-map", "0:a?", "-c", "copy", str(target)]),
                               check=True, capture_output=True)
            scene_s += time.perf_counter() - stage_start
            probe_start = time.perf_counter()
            scene_clock = probe_source_video(str(target))
            probe_s += time.perf_counter() - probe_start
            expected = [p - start for p in pts[start_index:end_index]]
            actual = scene_clock["frame_times_s"]
            if len(expected) != len(actual) or any(abs(a - b) > 1e-5 for a, b in zip(expected, actual)):
                raise ValueError("physical scene re-encoding changed the source frame clock; no fabricated mapping")
            scene_files[scene_index] = {"path": str(target), "source_start_s": start}
    split_start = time.perf_counter()
    for row in plan:
        start_index = bisect.bisect_left(pts, row["source_start_ms"] / 1000 - 1e-9)
        end_index = bisect.bisect_left(pts, row["source_end_ms"] / 1000 - 1e-9)
        if start_index >= end_index:
            continue
        start, end = pts[start_index], pts[end_index] if end_index < len(pts) else duration
        target = out / f"segment_{row['segment_index']:06d}.mp4"
        scene = scene_files.get(row["scene_index"])
        offset = scene["source_start_s"] if scene else 0.0
        encode_window(scene["path"] if scene else source, start - offset, end - offset, target)
        if target.stat().st_size == 0:
            raise RuntimeError(f"empty segment: {target}")
        rows.append({**row, "requested_start_ms": row["source_start_ms"], "requested_end_ms": row["source_end_ms"],
                     "source_start_ms": start * 1000, "source_end_ms": end * 1000,
                     "source_first_frame": start_index, "source_end_frame_exclusive": end_index,
                     "source_path": source, "segment_path": str(target),
                     "timestamp_basis": "source_best_effort_timestamp_time_not_output_duration"})
    result = {"candidate": True, "formal": False, "duration_filter_scope": duration_filter_scope,
              "original_source_duration_prevalidated": original_source_duration_prevalidated,
              "duration_filter_applied_in_split": not original_source_duration_prevalidated,
              "source_duration_s": duration, "scene_times_s": scenes, "segments": rows,
              "physical_scene_stage": physical_scene_stage,
              "physical_scene_files": [r["path"] for r in scene_files.values()],
              "clock_sha256": clock["clock_sha256"],
              "timing_s": {"source_frame_probe": probe_s, "scene_scan": scan_s,
                           "scene_materialization": scene_s,
                           "physical_split": time.perf_counter() - split_start},
              "scope": "source timeline scene/duration split only; not the full preprocessing/representative-frame pipeline"}
    (out / "source_segments.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--duration-filter-scope", required=True, choices=("source", "segment"))
    parser.add_argument("--max-duration-s", type=float, default=600.0)
    parser.add_argument("--segment-time-s", type=float, default=4.0)
    args = parser.parse_args()
    result = split_source_video(args.source, args.out, duration_filter_scope=args.duration_filter_scope,
                                max_duration_s=args.max_duration_s, segment_time_s=args.segment_time_s)
    print(json.dumps({"segments": len(result["segments"]), "candidate": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
