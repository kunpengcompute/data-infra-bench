"""Opt-in complete audio/video candidate wiring; no legacy default is replaced."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_DERIVED_LOCK = threading.RLock()


class _Filtered(Exception):
    pass


@contextmanager
def _stage(result, name):
    start = time.perf_counter()
    try:
        yield
    finally:
        result["timing_s"][name] = result["timing_s"].get(name, 0.0) + time.perf_counter() - start


@contextmanager
def _derived_scope(root):
    # Existing mappers use this process environment; serialize scoped mutation within each worker.
    with _DERIVED_LOCK:
        previous = os.environ.get("VOLC_MEDIA_DERIVED_DIR")
        os.environ["VOLC_MEDIA_DERIVED_DIR"] = str(root)
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("VOLC_MEDIA_DERIVED_DIR", None)
            else:
                os.environ["VOLC_MEDIA_DERIVED_DIR"] = previous


# 候选按算子名取步骤；两种声明顺序都接受（v1 把时长过滤声明在对象层、场景切分之前，与默认执行器一致），
# 过滤作用在原片还是场景片段仍由显式 duration_filter_scope 决定。
_VIDEO_PREP = ["video_ffmpeg_wrapped_mapper", "video_resize_resolution_mapper"]
VIDEO_CANDIDATE_ORDERS = (
    _VIDEO_PREP + ["video_split_by_scene_mapper", "video_duration_filter", "video_split_by_duration_mapper",
                   "video_extract_frames_mapper"],
    _VIDEO_PREP + ["video_duration_filter", "video_split_by_scene_mapper", "video_split_by_duration_mapper",
                   "video_extract_frames_mapper"],
)


def _video_steps(pipeline):
    from registry import step_dj_ops
    return {step_dj_ops(step): step for step in pipeline}


def validate_candidate_pipeline(modality, pipeline, *, duration_filter_scope=None):
    from registry import step_dj_ops

    names = [step_dj_ops(step) for step in pipeline]
    if modality == "audio":
        from runner.two_layer_audio import partition_audio_pipeline
        partition_audio_pipeline(pipeline)
        if not names:
            raise ValueError("audio candidate needs an object preparation pipeline")
    elif modality == "video":
        if names not in VIDEO_CANDIDATE_ORDERS:
            raise ValueError("video candidate requires the declared preprocessing/scene/filter/duration/frame chain")
        if duration_filter_scope not in {"source", "segment"}:
            raise ValueError("candidate duration filter scope must explicitly be source or segment")
        steps = _video_steps(pipeline)
        if steps["video_extract_frames_mapper"].get("params", {}).get("frame_sampling_method") != "midpoint":
            raise ValueError("video candidate supports the existing midpoint representative frame only")
        threshold = float(steps["video_split_by_scene_mapper"].get("params", {}).get("threshold", 0.3))
        seconds = float(steps["video_split_by_duration_mapper"].get("params", {}).get("segment_time", 4.0))
        if not math.isfinite(threshold) or not 0 <= threshold <= 1 or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid scene threshold or segment duration")
        limits = steps["video_duration_filter"].get("params", {})
        low, high = float(limits.get("min_duration", 0)), float(limits.get("max_duration", 600))
        if not all(math.isfinite(x) for x in (low, high)) or not 0 <= low <= high or high <= 0:
            raise ValueError("invalid candidate duration bounds")
    else:
        raise ValueError("candidate modality must be audio or video")


def _audio_one(result, pipeline, root, spec):
    from registry import resolve_mapper_fn, step_dj_ops
    from ops.audio_ops import _ffprobe_duration
    from runner.media_quality_candidate import observe_audio
    from runner.two_layer_audio import plan_object_segments, ffmpeg_slice_segment

    source = result["original_source_path"]
    with _stage(result, "extra_probe"):
        result["original_duration_ms"] = _ffprobe_duration(source) * 1000
    current, mapping_known, offset_ms = source, True, 0.0
    for step in pipeline:
        name, params = step_dj_ops(step), step.get("params", {})
        result["at_step"] = name
        event = {"op": name, "input_path": current, "params": params}
        result["trace"].append(event)
        with _stage(result, "object_preparation"):
            if name == "audio_duration_filter":
                duration = _ffprobe_duration(current)
                if not float(params.get("min_duration", 0)) <= duration <= float(params.get("max_duration", 3600)):
                    event["status"] = "filtered"
                    raise _Filtered(name)
            elif name == "audio_nmf_snr_filter":
                observation = observe_audio(current, **params)
                event["observation"] = observation
                if not observation["proxy_pass"]:
                    event["status"] = "filtered"
                    raise _Filtered(name)
            else:
                current = resolve_mapper_fn(name, params)(current)
                kind, options = params.get("filter_name"), params.get("filter_kwargs") or {}
                if kind == "atrim" and set(options) <= {"start", "end", "duration"}:
                    offset_ms += float(options.get("start", 0)) * 1000
                elif kind not in (None, "aformat", "anull"):
                    mapping_known = False
        event.update(status="ok", output_path=current)
    result["processed_source_path"] = current
    with _stage(result, "extra_probe"):
        duration = int(round(_ffprobe_duration(current) * 1000))
    result["processed_duration_ms"] = duration
    result["source_mapping"] = ("preserved_or_explicit_trim_offset" if mapping_known
                                else "unknown_after_time_changing_filter; no fabricated original timestamps")
    result["at_step"] = "physical_audio_fanout"
    with _stage(result, "physical_split"):
        plan = plan_object_segments({"object_id": result["source_id"], "file_path": current}, spec,
                                    duration_ms=duration)
        for segment in plan:
            target = root / f"segment_{segment['segment_index']:06d}{Path(current).suffix or '.wav'}"
            try:
                meta = ffmpeg_slice_segment(current, segment["start_ms"], segment["end_ms"], str(target))
                result["segments"].append({**segment, **meta,
                    "original_source_id": result["source_id"], "original_source_path": source,
                    "processed_start_ms": segment["start_ms"], "processed_end_ms": segment["end_ms"],
                    "original_start_ms": segment["start_ms"] + offset_ms if mapping_known else None,
                    "original_end_ms": segment["end_ms"] + offset_ms if mapping_known else None,
                    "timeline_basis": "processed_audio"})
            except Exception as exc:
                result["errors"].append(_error(exc, "physical_audio_fanout", segment["segment_index"]))


def _video_one(result, pipeline, root, scope):
    from runner.two_layer_video_segments import (run_video_object_chain, segment_id_of,
        seg_spec_fingerprint, _default_probe_ms, _sha256_file, decode_representative_frame,
        assemble_frame_or_failure, sampling_fingerprint)
    from runner.video_source_candidate import probe_source_video, split_source_video

    source = result["original_source_path"]
    result["at_step"] = "original_source_clock"
    with _stage(result, "extra_probe"):
        original = probe_source_video(source)
    result["original_duration_ms"] = original["duration_s"] * 1000
    steps = _video_steps(pipeline)
    limits = steps["video_duration_filter"].get("params", {})
    low, high = float(limits.get("min_duration", 0)), float(limits.get("max_duration", 600))
    if scope == "source":
        passed = low <= original["duration_s"] <= high
        result["trace"].append({"op": "video_duration_filter", "scope": scope,
                                "coordinate_basis": "original_source", "duration_s": original["duration_s"],
                                "min_duration": low, "max_duration": high,
                                "status": "ok" if passed else "filtered"})
        if not passed:
            raise _Filtered("source_duration")
    current = source
    for step in (steps[name] for name in _VIDEO_PREP):
        result["at_step"] = step["dj_ops"]
        with _stage(result, "object_preparation"):
            observation = run_video_object_chain(current, [step])
        result["trace"].append({"op": step["dj_ops"], "input_path": current, **observation})
        if observation["status"] != "ok":
            raise RuntimeError(f"{step['dj_ops']}: {observation}")
        current = observation["path"]
    result["processed_source_path"] = current
    result["at_step"] = "source_scene_and_duration_split"
    split = split_source_video(current, root / "clips", threshold=float(steps["video_split_by_scene_mapper"]["params"]["threshold"]),
                               segment_time_s=float(steps["video_split_by_duration_mapper"]["params"]["segment_time"]),
                               duration_filter_scope=scope, min_duration_s=low, max_duration_s=high,
                               physical_scene_stage=True,
                               original_source_duration_prevalidated=scope == "source")
    for name, elapsed in split["timing_s"].items():
        key = "extra_probe" if name == "source_frame_probe" else name
        result["timing_s"][key] = result["timing_s"].get(key, 0) + elapsed
    equal_clock = original["clock_sha256"] == split["clock_sha256"]
    result["source_mapping"] = "original_and_processed_frame_clocks_equal" if equal_clock else "unknown_preprocessing_clock_change"
    result["processed_duration_ms"] = split["source_duration_s"] * 1000
    result["trace"].append({"op": "video_split_by_scene_mapper", "scene_times_s": split["scene_times_s"],
                             "physical_scene_files": split["physical_scene_files"]})
    if scope == "segment":
        result["trace"].append({"op": "video_duration_filter", "scope": scope,
                                "coordinate_basis": "processed_scene", "min_duration": low, "max_duration": high})
    result["trace"].append({"op": "video_split_by_duration_mapper",
                            "segment_time": steps["video_split_by_duration_mapper"]["params"]["segment_time"]})
    if not split["segments"]:
        raise _Filtered("scene_duration")
    spec = {"scene_threshold": steps["video_split_by_scene_mapper"]["params"]["threshold"],
            "segment_time_s": steps["video_split_by_duration_mapper"]["params"]["segment_time"],
            "candidate": "source-v1", "duration_filter_scope": scope, "duration_bounds": [low, high]}
    fp, sampling_fp = seg_spec_fingerprint(spec), sampling_fingerprint()
    for segment in split["segments"]:
        index = segment["segment_index"]
        with _stage(result, "extra_probe"):
            duration_ms = _default_probe_ms(segment["segment_path"])
        row = {**segment, "segment_id": segment_id_of(result["source_id"], index, fp), "parent_id": result["source_id"],
               "start_ms": round(segment["source_start_ms"]), "end_ms": round(segment["source_end_ms"]),
               "duration_ms": duration_ms, "modality": "video", "source_file_path": current,
               "segment_bytes": Path(segment["segment_path"]).stat().st_size,
               "segment_sha256": _sha256_file(segment["segment_path"]), "spec_fingerprint": fp,
               "original_source_path": source, "original_source_id": result["source_id"],
               "original_start_ms": segment["source_start_ms"] if equal_clock else None,
               "original_end_ms": segment["source_end_ms"] if equal_clock else None}
        result["segments"].append(row)
        result["at_step"] = "video_extract_frames_mapper"
        with _stage(result, "representative_frame"):
            decoded = decode_representative_frame(row["segment_path"], duration_ms / 2)
        frame = assemble_frame_or_failure(row, decoded, sampling_fp)
        frame.update(original_source_id=result["source_id"], original_source_path=source,
                     original_segment_start_ms=row["original_start_ms"],
                     original_segment_end_ms=row["original_end_ms"])
        if frame["ok"]:
            frame["jpeg_base64"] = base64.b64encode(frame.pop("jpeg_bytes")).decode("ascii")
            result["frames"].append(frame)
        else:
            result["frame_failures"].append(frame)
            result["errors"].append({"stage": "representative_frame", "segment_index": index,
                                      "error_type": frame["failure_code"], "detail": frame.get("error_detail", "")})
    result["trace"].append({"op": "video_extract_frames_mapper", "method": "midpoint",
                            "success": len(result["frames"]), "failed": len(result["frame_failures"])})


def _error(exc, stage, index=None):
    return {"stage": stage, "segment_index": index, "error_type": type(exc).__name__,
            "detail": str(exc)[:1000], "stderr": str(getattr(exc, "stderr", "") or "")[-1000:]}


def _work(item, modality, pipeline, output, spec, scope):
    result = {**item, "status": "ok", "timing_s": {}, "trace": [], "segments": [],
              "frames": [], "frame_failures": [], "errors": [], "at_step": "input"}
    root = Path(output) / hashlib.sha256(item["source_id"].encode()).hexdigest()[:24]
    root.mkdir(parents=True, exist_ok=False)
    try:
        if not isinstance(item.get("original_source_path"), str) or not item["original_source_path"]:
            raise ValueError("missing source media path")
        with _derived_scope(root / "prepared"):
            if modality == "audio":
                _audio_one(result, pipeline, root, spec)
            else:
                _video_one(result, pipeline, root, scope)
    except _Filtered as exc:
        result.update(status="filtered", filtered_reason=str(exc))
    except Exception as exc:
        result["errors"].append(_error(exc, result["at_step"]))
    if result["errors"]:
        result["status"] = "failed"
    return result


def _source_id(row):
    for key in ("object_id", "sample_id", "source_id"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def run_candidate(modality, objects_uri, pipeline, segments_out, *, artifact_dir=None,
                  spec=None, duration_filter_scope=None, use_ray=False, media_field="file_path",
                  task_id=None, frames_out=None, failures_out=None, object_partitions=None, baseline_task_id=None):
    import lance
    import pyarrow as pa

    validate_candidate_pipeline(modality, pipeline, duration_filter_scope=duration_filter_scope)
    if object_partitions is not None and (type(object_partitions) is not int or object_partitions < 1):
        raise ValueError("object_partitions must be a positive integer")
    if modality == "audio":
        from runner.segmentation_contract import normalize_spec
        spec = normalize_spec(spec or {"strategy": "fixed_interval_ms", "interval_ms": 1000})
        if spec["strategy"] not in {"fixed_interval_ms", "whole"}:
            raise ValueError("physical audio candidate requires interval or whole segments, not point samples")
    out = Path(artifact_dir) if artifact_dir else Path(str(segments_out) + ".candidate")
    if Path(segments_out).exists() or out.exists():
        raise FileExistsError("candidate outputs must be new; no baseline overwrite")
    frame_uri = str(frames_out or out / "video_frames.lance")
    frame_failure_uri = str(failures_out or out / "video_frame_failures.lance")
    if modality == "video":
        targets = [Path(p).resolve() for p in (segments_out, frame_uri, frame_failure_uri)]
        if len(set(targets)) != 3 or any(p.exists() for p in targets):
            raise FileExistsError("candidate frame/segment outputs must be distinct and new")
    started = time.perf_counter()
    rows = lance.dataset(objects_uri).to_table().to_pylist()
    items = [{"source_id": _source_id(r),
              "original_source_path": r.get(media_field)} for r in rows]
    if not items or any(not r["source_id"] for r in items):
        raise ValueError("candidate requires nonempty input with stable IDs")
    if len({r["source_id"] for r in items}) != len(items):
        raise ValueError("candidate source IDs must be unique")
    out.mkdir(parents=True, exist_ok=False)
    input_read_s = time.perf_counter() - started
    if use_ray:
        import daft
        from daft import DataType, col
        if daft.get_or_create_runner().name != "ray":
            raise RuntimeError("candidate use_ray requires an already configured Ray runner")

        @daft.func(return_dtype=DataType.string())
        def worker(value: str) -> str:
            return json.dumps(_work(json.loads(value), modality, pipeline, str(out), spec, duration_filter_scope))

        df = daft.from_pydict({"input": [json.dumps(item) for item in items]})
        if object_partitions and object_partitions > 1:
            df = df.into_partitions(min(len(items), object_partitions))
        results = [json.loads(r["result"]) for r in df.with_column("result", worker(col("input"))).select("result").to_pylist()]
    else:
        results = [_work(item, modality, pipeline, str(out), spec, duration_filter_scope) for item in items]
    segments = [row for result in results for row in result["segments"]]
    write_start = time.perf_counter()
    if modality == "audio":
        from runner.two_layer_audio import _audio_segment_arrow_schema
        schema = _audio_segment_arrow_schema()
    else:
        from runner.two_layer_video_segments import (_video_segment_arrow_schema, _video_frame_arrow_schema,
                                                     _video_frame_failure_arrow_schema)
        schema = _video_segment_arrow_schema()
        frames = [{**frame, "jpeg_bytes": base64.b64decode(frame["jpeg_base64"])}
                  for result in results for frame in result["frames"]]
        frame_provenance = [pa.field("original_source_id", pa.large_string()),
                            pa.field("original_source_path", pa.large_string()),
                            pa.field("original_segment_start_ms", pa.float64()),
                            pa.field("original_segment_end_ms", pa.float64())]
        frame_schema = pa.schema(list(_video_frame_arrow_schema()) + frame_provenance)
        failure_schema = pa.schema(list(_video_frame_failure_arrow_schema()) + frame_provenance)
        Path(frame_uri).parent.mkdir(parents=True, exist_ok=True)
        Path(frame_failure_uri).parent.mkdir(parents=True, exist_ok=True)
        lance.write_dataset(pa.Table.from_pylist(frames, schema=frame_schema), frame_uri, mode="create")
        lance.write_dataset(pa.Table.from_pylist([f for r in results for f in r["frame_failures"]], schema=failure_schema),
                            frame_failure_uri, mode="create")
    schema = pa.schema(list(schema) + [pa.field("original_source_id", pa.large_string()),
                                      pa.field("original_source_path", pa.large_string()),
                                      pa.field("original_start_ms", pa.float64()),
                                      pa.field("original_end_ms", pa.float64())])
    Path(segments_out).parent.mkdir(parents=True, exist_ok=True)
    lance.write_dataset(pa.Table.from_pylist(segments, schema=schema), str(segments_out), mode="create")
    write_s = time.perf_counter() - write_start
    for result in results:
        for frame in result["frames"]:
            frame.pop("jpeg_base64", None)
    counts = {status: sum(r["status"] == status for r in results) for status in ("ok", "filtered", "failed")}
    timings = {key: sum(r["timing_s"].get(key, 0) for r in results)
               for key in {k for r in results for k in r["timing_s"]}}
    record = {"schema_version": 1, "task_id": task_id, "baseline_task_id": baseline_task_id,
              "candidate_mode": "observed-v1" if modality == "audio" else "source-v1",
              "modality": modality, "status": "failed" if counts["failed"] else "ok", "formal": False,
              "executor": "ray" if use_ray else "local", "input_objects": len(items), "object_counts": counts,
              "scheduling": {"unit": "complete_object", "requested_partitions": object_partitions,
                             "actual_partitions": min(len(items), object_partitions or 1) if use_ray else 1},
              "object_count_conserved": sum(counts.values()) == len(items), "segments": len(segments),
              "frames": sum(len(r["frames"]) for r in results),
              "frame_failures": sum(len(r["frame_failures"]) for r in results),
              "timing_s": {"input_read": input_read_s, "output_write": write_s, "worker_stages": timings,
                           "wall_including_probes": time.perf_counter() - started},
              "duration_filter_scope": duration_filter_scope, "spec": spec, "pipeline": pipeline,
              "segments_uri": str(segments_out), "artifact_dir": str(out), "results": results,
              "scope": "complete declared CPU preparation/fanout/frame candidate; not target-data or performance acceptance"}
    if modality == "video":
        record.update(frames_uri=frame_uri, frame_failures_uri=frame_failure_uri)
    (out / "result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record
