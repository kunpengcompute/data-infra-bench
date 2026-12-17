"""audio 两层表（业务仿真，**非 metadata-only**）：

    audio_objects
      → object stage（清洗/转码/重采样/去静音/时长过滤——复用 audio_asr_prep_canonical 对象层算子）
      → 确定性 segmentation plan（fixed_interval_ms，先 plan 再切）
      → **物理切片**（ffmpeg -ss/-to 按 plan 真实切出 segment 文件）
      → audio_segments Lance（parent_id/segment_index/start_ms/end_ms/spec_fingerprint/modality/
        source_file_path/segment_path/segment_bytes/segment_duration_ms/segment_sha256）
      → derived stage（后续 segment 级 ASR/SNR/embedding，本轮空）

口径：不做"只写 metadata segments"
的正式版；fanout **必须真调 ffmpeg 产 segment 文件 + 富元数据**。metadata-only plan 仅
`--dry-run-plan`/单测 parity gate。**先确定性 plan 再 ffmpeg -ss/-to 切**，禁止用 segment muxer
自由分片数当基准。计数基准来自同一 plan → plannable 强制 exact；物理产物另验存在/bytes>0/duration 容差。

audio **无 Daft 原生切分**（policy: audio_* KEEP-UDF/ffmpeg/ffprobe）→ 无 video keyframe 那种
PyAV vs ffmpeg 定义差 → 不引入容差逻辑，plannable count 默认 exact。
纯逻辑（plan/分类/行组装）可本地单测；ffmpeg 切片 + daft/lance 物化是 IO 边界，由集成运行验证。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

from registry import step_dj_ops
from runner.segmentation_contract import (
    is_plannable,
    normalize_spec,
    plan_segments,
    spec_fingerprint,
)

# 对象层音频算子（整段处理/过滤，作用于 audio path，非 segment 行）。未知/非对象层 loud fail。
AUDIO_OBJECT_LAYER_OPS = frozenset({
    "audio_ffmpeg_wrapped_mapper",   # 转码/重采样/去静音/atrim 等（filter_name 区分）
    "audio_duration_filter",
    "audio_nmf_snr_filter",
    # 未来 audio_add_noise / audio_resample 等对象层算子在此扩展
})

# audio 派生（segment）层富元数据字段——物理切片后写 audio_segments Lance。
AUDIO_SEGMENT_FIELDS = (
    "parent_id",           # FK → media_objects.object_id/sample_id
    "segment_index",       # 对象内序号（0-based）
    "start_ms",
    "end_ms",
    "spec_fingerprint",    # 产生此派生层的 segmentation spec 指纹
    "modality",            # "audio"
    "source_file_path",    # 父对象（对象层输出）路径
    "segment_path",        # 物理切片文件路径（真实产物）
    "segment_bytes",       # 切片文件字节数（>0 验证）
    "segment_duration_ms", # 切片实测时长（ffprobe，供 duration 容差校验，不作 count 锚）
    "segment_sha256",      # 切片内容校验（可记录，不作跨架构 byte-exact 锚）
)


# 切分层算子：声明参数即 segmentation spec（strategy / interval_ms …），由 daft_audio_fanout 物理切片。
AUDIO_FANOUT_OPS = frozenset({"audio_segment_mapper"})
DEFAULT_AUDIO_SPEC: dict[str, Any] = {"strategy": "fixed_interval_ms", "interval_ms": 1000}


@dataclass(frozen=True)
class AudioStages:
    object_steps: list[dict[str, Any]]
    fanout_steps: list[dict[str, Any]] = field(default_factory=list)


def audio_op_layer(dj_ops: str) -> str:
    """audio 算子层：object | fanout。未知或误塞的非音频算子（如 video_extract_frames）loud fail。"""
    if dj_ops in AUDIO_OBJECT_LAYER_OPS:
        return "object"
    if dj_ops in AUDIO_FANOUT_OPS:
        return "fanout"
    raise KeyError(
        f"audio 算子 {dj_ops!r} 未归类到对象层或切分层（two_layer_audio 覆盖缺口 / 误塞非音频算子）"
    )


def partition_audio_pipeline(pipeline: list[dict[str, Any]]) -> AudioStages:
    """audio pipeline 分对象层与切分层；声明顺序须与执行顺序一致（对象层在前，切分至多一步）。

    sink（write_lance）跳过；未知算子 loud fail。
    """
    object_steps: list[dict[str, Any]] = []
    fanout_steps: list[dict[str, Any]] = []
    for step in pipeline:
        dj = step_dj_ops(step)
        if dj == "write_lance":
            continue
        if audio_op_layer(dj) == "fanout":
            fanout_steps.append(step)
        elif fanout_steps:
            raise ValueError(f"audio 对象层算子 {dj!r} 声明在切分之后；执行器先跑对象层再切分，声明须同序")
        else:
            object_steps.append(step)
    if len(fanout_steps) > 1:
        raise ValueError("audio pipeline 至多声明一个切分算子")
    return AudioStages(object_steps=object_steps, fanout_steps=fanout_steps)


def bind_audio_pipeline(pipeline: list[dict[str, Any]], *, cli_spec: Mapping[str, Any] | None = None,
                        task_id: str | None = None):
    """声明 → 注册表实现。返回 (ledger, spec, object_steps, fanout_fn)。

    切分规格取自声明的 audio_segment_mapper；命令行 --spec 只在声明缺切分时使用（记为隐式步骤，
    记录 consistent=false），与声明不一致时报错。对象层逐行算子按与 worker 相同的参数解析后登记。
    """
    from registry import OPERATOR_CATALOG, resolve_filter_fn, resolve_mapper_fn
    from runner.op_ledger import OperatorLedger

    stages = partition_audio_pipeline(pipeline)
    declared = [dict(s) for s in pipeline]
    if stages.fanout_steps:
        spec = dict(stages.fanout_steps[0].get("params") or {})
        if cli_spec is not None and normalize_spec(dict(cli_spec)) != normalize_spec(spec):
            raise ValueError(f"--spec {dict(cli_spec)} 与声明的 audio_segment_mapper 参数 {spec} 不一致")
    else:
        spec = dict(cli_spec) if cli_spec is not None else dict(DEFAULT_AUDIO_SPEC)
        declared.append({"dj_ops": "audio_segment_mapper", "category": "fanout", "params": spec, "implicit": True})
    ledger = OperatorLedger(declared, runner="two_layer_audio", task_id=task_id)
    for i, step in enumerate(declared):
        dj = step_dj_ops(step)
        if dj not in AUDIO_OBJECT_LAYER_OPS:
            continue
        params = step.get("params") or {}
        resolver = resolve_filter_fn if OPERATOR_CATALOG[dj].category == "filter" else resolve_mapper_fn
        ledger.bind_row(i, dj, resolver(dj, params, use_official_media_ops=False))
    fanout_fn = ledger.resolve("audio_segment_mapper", "audio_fanout")
    return ledger, spec, stages.object_steps, fanout_fn


def _object_id(row: Mapping[str, Any]) -> str:
    oid = row.get("object_id") or row.get("sample_id")
    if oid is None:
        raise KeyError("object row 需要 object_id 或 sample_id 作为 parent_id")
    return str(oid)


def _ffprobe_duration_ms(path: str) -> int:
    from ops.audio_ops import _ffprobe_duration
    return int(round(float(_ffprobe_duration(path)) * 1000))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ffmpeg_slice_segment(src: str, start_ms: int, end_ms: int, out_path: str) -> dict[str, Any]:
    """按 plan 的 [start_ms, end_ms) **真实** ffmpeg 切片（-ss/-to，输出端定位求准），
    产 segment 文件并采富元数据。**不用 segment muxer 自由分片**——边界由 plan 定，重跑一致。

    返回 {segment_path, segment_bytes, segment_duration_ms, segment_sha256}。切片失败 loud fail。
    """
    from ops.audio_ops import _find_ffmpeg

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ffmpeg = _find_ffmpeg()
    # 输出端 -ss/-to（在 -i 之后）：解码后按精确时间裁剪，不吸附到编码帧边界；重编码保精度。
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-y",
        "-i", src,
        "-ss", f"{start_ms / 1000.0:.3f}",
        "-to", f"{end_ms / 1000.0:.3f}",
        out_path,
    ]
    from ops._ffmpeg_utils import limit_threads
    subprocess.run(limit_threads(cmd), check=True, capture_output=True)
    if not os.path.exists(out_path) or os.path.getsize(out_path) <= 0:
        raise RuntimeError(f"ffmpeg 切片产物缺失/空: {out_path}")
    return {
        "segment_path": out_path,
        "segment_bytes": int(os.path.getsize(out_path)),
        "segment_duration_ms": _ffprobe_duration_ms(out_path),
        "segment_sha256": _sha256_file(out_path),
    }


def plan_object_segments(
    obj: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    duration_ms: int,
) -> list[dict[str, Any]]:
    """对单个（对象层存活）音频对象按 spec 生成确定性切分计划（不切文件）。

    返回每段 {parent_id, segment_index, start_ms, end_ms, spec_fingerprint, modality,
    source_file_path}——物理切片/元数据后续补齐。plannable 才可 plan（keyframe 拒绝）。
    """
    ns = normalize_spec(spec)
    if not is_plannable(ns):
        raise ValueError(f"audio 切分 spec 必须 plannable，got {ns['strategy']!r}（keyframe 非音频语义）")
    fp = spec_fingerprint(ns)
    pid = _object_id(obj)
    src = obj.get("file_path")
    rows: list[dict[str, Any]] = []
    for seg in plan_segments(duration_ms, ns):
        rows.append({
            "parent_id": pid,
            "segment_index": seg["segment_index"],
            "start_ms": seg["start_ms"],
            "end_ms": seg["end_ms"],
            "spec_fingerprint": fp,
            "modality": "audio",
            "source_file_path": src,
        })
    return rows


def build_audio_plan(
    survivors: list[Mapping[str, Any]],
    spec: Mapping[str, Any],
    *,
    duration_fn=None,
) -> list[dict[str, Any]]:
    """对所有存活音频对象生成切分计划（ffprobe 真实（对象层输出）时长 → plan）。

    时长取**处理后**音频（对象层可能 atrim/去静音改变时长）→ 业务正确。duration_fn 可注入以便单测；
    默认在**调用时**解析 `_ffprobe_duration_ms`（便于 monkeypatch）。
    """
    if duration_fn is None:
        duration_fn = _ffprobe_duration_ms
    objs = [obj for obj in survivors if obj.get("file_path")]
    # Each probe is an ffprobe subprocess (waiting releases the GIL). Probing one by one in the driver
    # left the allocated cores idle for minutes at 5k+ clips; probe concurrently, keep input order.
    workers = max(1, min(len(objs), len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            durations = list(pool.map(lambda obj: duration_fn(str(obj["file_path"])), objs))
    else:
        durations = [duration_fn(str(obj["file_path"])) for obj in objs]
    plan: list[dict[str, Any]] = []
    for obj, dur_ms in zip(objs, durations):
        plan.extend(plan_object_segments(obj, spec, duration_ms=dur_ms))
    return plan


def _segment_out_path(seg_dir: str, row: Mapping[str, Any], source_file_path: str) -> str:
    ext = os.path.splitext(source_file_path)[1] or ".wav"
    return os.path.join(seg_dir, str(row["parent_id"]), f"seg_{int(row['segment_index']):04d}{ext}")


def materialize_plan_physical(
    plan: list[dict[str, Any]],
    seg_dir: str,
    *,
    slice_fn=None,
    dry_run_plan: bool = False,
) -> list[dict[str, Any]]:
    """把切分计划**物理落地**：逐段真实 ffmpeg 切片 + 采元数据 → 完整 AUDIO_SEGMENT_FIELDS 行。

    dry_run_plan=True 时只补空物理字段（metadata-only，仅测试/parity gate，非正式业务链）。
    slice_fn 可注入以便单测；默认在**调用时**解析 `ffmpeg_slice_segment`（便于 monkeypatch）。
    """
    if slice_fn is None:
        slice_fn = ffmpeg_slice_segment
    out: list[dict[str, Any]] = []
    for p in plan:
        src = p["source_file_path"]
        if dry_run_plan:
            meta = {"segment_path": None, "segment_bytes": None,
                    "segment_duration_ms": p["end_ms"] - p["start_ms"], "segment_sha256": None}
        else:
            out_path = _segment_out_path(seg_dir, p, str(src))
            meta = slice_fn(str(src), int(p["start_ms"]), int(p["end_ms"]), out_path)
        out.append({**p, **meta})
    return out


def audio_segment_rows_by_parent(seg_rows) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in seg_rows:
        counts[str(r["parent_id"])] = counts.get(str(r["parent_id"]), 0) + 1
    return counts


def _audio_segment_arrow_schema():
    import pyarrow as pa
    return pa.schema([
        ("parent_id", pa.large_string()),
        ("segment_index", pa.int64()),
        ("start_ms", pa.int64()),
        ("end_ms", pa.int64()),
        ("spec_fingerprint", pa.large_string()),
        ("modality", pa.large_string()),
        ("source_file_path", pa.large_string()),
        ("segment_path", pa.large_string()),
        ("segment_bytes", pa.int64()),
        ("segment_duration_ms", pa.int64()),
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


def _write_audio_segments_lance(seg_rows: list[dict[str, Any]], segments_uri: str) -> None:
    """写 audio_segments 派生 Lance（真替换 overwrite；空也写带 schema 空表）。"""
    import lance
    import pyarrow as pa

    _clean_lance_for_overwrite(segments_uri)
    if seg_rows:
        lance.write_dataset(pa.Table.from_pylist(seg_rows, schema=_audio_segment_arrow_schema()),
                            segments_uri, mode="overwrite")
    else:
        lance.write_dataset(pa.Table.from_pylist([], schema=_audio_segment_arrow_schema()),
                            segments_uri, mode="overwrite")


# 对象层逐行失败码(设计口径:失败明确分流,不炸批;成功+失败+过滤==输入)。
AUDIO_OBJ_FAIL_EMPTY = "empty_or_invalid_output"   # ffmpeg 退 0 但产物空/无效(如整段被去静音)
AUDIO_OBJ_FAIL_FFMPEG = "ffmpeg_failed"            # ffmpeg 非零退出
AUDIO_OBJ_FAIL_INPUT_MISSING = "input_missing"
AUDIO_OBJ_FAIL_OP_ERROR = "op_error"


def _classify_audio_failure(msg: str) -> str:
    m = (msg or "").lower()
    if any(k in msg for k in ("产物缺失", "产物空", "产物无效", "产物时长为 0")) or "empty" in m \
            or "two consecutive" in m or "invalid data" in m:
        return AUDIO_OBJ_FAIL_EMPTY
    if "ffmpeg failed" in m:
        return AUDIO_OBJ_FAIL_FFMPEG
    return AUDIO_OBJ_FAIL_OP_ERROR


def run_audio_object_chain(src_path: Any, object_steps: list[dict[str, Any]], *,
                           official_media_ops: bool = False) -> dict[str, Any]:
    """**逐行**跑对象层链(mapper→路径变换 / filter→bool),隔离单片失败:一片坏不炸整批。

    返回 {status: ok|failed|filtered, path, [failure_code/detail/at_step]}:
    - mapper 抛异常(含 ffmpeg 崩 / 产物空)→ failed(失败分流);
    - filter 返回 False → filtered(合法过滤,非失败);
    - 全步通过 → ok。纯逐行,便于单测;真解码在 xarch 环境验证。
    """
    from registry import OPERATOR_CATALOG, resolve_filter_fn, resolve_mapper_fn, step_dj_ops
    if not src_path:
        return {"status": "failed", "path": src_path, "failure_code": AUDIO_OBJ_FAIL_INPUT_MISSING,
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
            return {"status": "failed", "path": cur, "failure_code": _classify_audio_failure(str(e)),
                    "detail": str(e)[:400], "at_step": dj}
    return {"status": "ok", "path": cur}


def run_audio_object_stage(
    objects_uri: str,
    pipeline: list[dict[str, Any]],
    *,
    audio_field: str = "file_path",
    object_partitions: int | None = None,
) -> tuple[list[dict[str, Any]], float, int, dict[str, Any]]:
    """audio 对象层执行：读 media_objects → 跑对象层清洗/过滤 → 物化存活对象。

    返回 (survivors, object_stage_s, rows_in, obj_parallel)；survivors 的 file_path 改写为
    对象层输出路径（处理后音频，供 fanout 按其真实时长 plan + 切片）。
    """
    import daft

    import platform

    from runner.object_parallel import (apply_object_partitions, resolve_object_partitions,
                                        validate_object_partitions)

    stages = partition_audio_pipeline(pipeline)
    validate_object_partitions(object_partitions)  # 负值 loud-fail,早于 read
    obj_df = daft.read_lance(objects_uri)
    rows_in = obj_df.count_rows()
    # 对象层分区并行:对象算子跨 Ray worker 并行,消 object_stage 串行地板。
    # 显式 object_partitions 恒优先;否则 apply 授权用标定 N=min(对象数,cpu),apply 关 → 串行基线。
    # Ray 下生效,native no-op;仅分区,不碰 ffprobe/ffmpeg spawn 与转码逻辑(那是后续单独步)。
    object_partitions = resolve_object_partitions(object_partitions, rows_in, arch=platform.machine())
    obj_df, obj_parallel = apply_object_partitions(obj_df, object_partitions)

    t0 = time.perf_counter()
    # 对象层链**始终逐行隔离**:一片坏(如 silenceremove 把整段静音清空 → 无效产物)只路由成
    # empty_or_invalid_output 失败、其余照跑,绝不炸批。方案A(2026-08-18):**去掉 VOLC_AUDIO_ISOLATE=0
    # 暗门**——安全性不由 env 开关/bundle 版本决定;媒体链 ffmpeg-spawn bound,逐行开销可忽略。
    # 旧列式非隔离会让单片 raise 穿透 Daft UDF → RayTaskError 整批 Aborted(例如含静音片)。
    if stages.object_steps:
        from daft import DataType, col

        _steps = stages.object_steps

        @daft.func(return_dtype=DataType.string())
        def _obj_chain_udf(src: str) -> str:
            return json.dumps(run_audio_object_chain(src, _steps, official_media_ops=False))

        rows = obj_df.with_column("_ac", _obj_chain_udf(col(audio_field))).to_pylist()
        survivors, failures, n_filtered = [], [], 0
        for r in rows:
            res = json.loads(r.pop("_ac"))
            st = res.get("status")
            if st == "ok":
                survivors.append({**r, "file_path": res["path"]})
            elif st == "failed":
                failures.append({"source_path": r.get(audio_field), "failure_code": res.get("failure_code"),
                                 "at_step": res.get("at_step"), "detail": res.get("detail")})
            else:
                n_filtered += 1
        if len(survivors) + len(failures) + n_filtered != len(rows):   # 守恒
            raise RuntimeError(
                f"audio object-stage 守恒破坏: ok{len(survivors)}+fail{len(failures)}+filter{n_filtered} != {len(rows)}")
        obj_parallel = {**obj_parallel, "object_stage_failures": {
            "n_ok": len(survivors), "n_failed": len(failures), "n_filtered": n_filtered, "n_input": len(rows),
            "conserved": True,
            "breakdown": {c: sum(1 for f in failures if f["failure_code"] == c)
                          for c in {f["failure_code"] for f in failures}},
            "samples": failures[:5]}}
        if failures:
            print(f"[audio-object-stage] {len(failures)}/{len(rows)} 片失败已隔离(不炸批): "
                  f"{obj_parallel['object_stage_failures']['breakdown']}")
    else:
        # 无对象层算子:输入行直接作为存活对象
        survivors = [{**r, "file_path": r.get(audio_field)} for r in obj_df.to_pylist()]
    object_stage_s = time.perf_counter() - t0

    return survivors, object_stage_s, rows_in, obj_parallel


# 每分区目标段数：实测（strict-16 的 16 胖分区 > best 的上百个 1 行分区）——过度分区徒增
# Ray 调度开销。按此批大小算分区数，再由 CPU 数封顶，得"胖分区"默认，避免 min(段数,CPU) 过度切分。
_TARGET_SEGMENTS_PER_PARTITION = 24


def _default_fanout_partitions(n_segments: int, cpu: int | None = None) -> int:
    """切片并行度默认：按每分区 ~24 段成批 → ceil(段数/批)，再 CPU 数封顶（cpu 可注入以便单测）。

    旧启发式 min(段数,CPU) 在大机上把 N 段切成 N 个 1 行分区，Ray 每任务开销 > 并行收益（实测
    best 慢于 strict-16）。胖分区更接近实测最优点。
    """
    import math
    cpu = cpu or os.cpu_count() or 8
    if n_segments <= 0:
        return 1
    by_batch = math.ceil(n_segments / _TARGET_SEGMENTS_PER_PARTITION)
    return max(1, min(by_batch, cpu))


AUDIO_SEG_FAIL_FFMPEG = "ffmpeg_failed"              # ffmpeg 切片非零退出
AUDIO_SEG_FAIL_INVALID = "empty_or_invalid_output"    # 产物缺失 / 空 / 探测不到时长（如短于一个 MP3 帧的尾片）
AUDIO_SEG_FAIL_OP_ERROR = "op_error"


def _classify_segment_failure(exc: BaseException) -> tuple[str, str]:
    """(failure_code, detail) of one failed physical slice; ffprobe 失败说明产物无效，归 invalid。"""
    if isinstance(exc, subprocess.CalledProcessError):
        tool = os.path.basename(str((exc.cmd or [""])[0]))
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        code = AUDIO_SEG_FAIL_INVALID if tool.startswith("ffprobe") else AUDIO_SEG_FAIL_FFMPEG
        return code, f"{tool} exit {exc.returncode}: {stderr.strip()[-500:]}"
    if isinstance(exc, (RuntimeError, ValueError)) or "产物" in str(exc):
        return AUDIO_SEG_FAIL_INVALID, f"{type(exc).__name__}: {str(exc)[:500]}"
    return AUDIO_SEG_FAIL_OP_ERROR, f"{type(exc).__name__}: {str(exc)[:500]}"


def _audio_segment_failure_schema():
    import pyarrow as pa
    return pa.schema([
        ("parent_id", pa.large_string()), ("segment_index", pa.int64()), ("start_ms", pa.int64()),
        ("end_ms", pa.int64()), ("spec_fingerprint", pa.large_string()), ("modality", pa.large_string()),
        ("source_file_path", pa.large_string()), ("failure_code", pa.large_string()),
        ("error_detail", pa.large_string()),
    ])


def _write_audio_segment_failures_lance(rows: list[dict[str, Any]], uri: str) -> None:
    import lance
    import pyarrow as pa
    _clean_lance_for_overwrite(uri)
    names = _audio_segment_failure_schema().names
    lance.write_dataset(pa.Table.from_pylist([{k: r.get(k) for k in names} for r in rows],
                                             schema=_audio_segment_failure_schema()), uri, mode="overwrite")


def default_segment_failures_uri(segments_out: str) -> str:
    """切片失败表与 segments 表同目录：<dir>/segment_failures.lance。"""
    return os.path.join(os.path.dirname(os.path.abspath(segments_out)), "segment_failures.lance")


def daft_audio_fanout(
    survivors: list[Mapping[str, Any]],
    spec: Mapping[str, Any],
    segments_out: str,
    seg_dir: str,
    *,
    dry_run_plan: bool = False,
    fanout_partitions: int | None = None,
    use_ray: bool = False,
    segment_failures_out: str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Daft 侧 fan-out：确定性 plan → **Daft 执行物理切片**（daft.func 调 ffmpeg）→ 写 audio_segments Lance。
    返回 (seg_rows, fanout_stage_s, parallel_info)。

    切片作为 Daft UDF 真实负载执行（不是 python 循环冒充 Daft）；plan 由 build_audio_plan 定。
    **并行只在 RayRunner 下生效**：`into_partitions` 在 NativeRunner 是 no-op（Daft 明确警告），
    故仅当调用方已 `set_runner_ray`（use_ray=True）才分区，跨进程并发跑 ffmpeg（子进程 wait
    释放 GIL → 真并行）；NativeRunner 单分区串行（诚实，不发无效 no-op 警告）。
    横向扩展路径=Daft+Ray（use_ray 由 CLI 显式传，不靠脆弱的运行时后端探测）。

    切片层逐段隔离（与对象层 run_audio_object_chain 同口径）：单段切片失败（如按 1 秒切分剩下的、短于一个
    MP3 帧的尾片编不出有效文件）不再穿透 Daft UDF 让整批失败，而是写入 segment_failures 表；切分计划不变，
    成功段 + 失败段 == 计划段数（守恒，不等即报错）。
    """
    import daft
    from daft import DataType, col

    t0 = time.perf_counter()
    plan = build_audio_plan(list(survivors), spec)
    is_ray = use_ray
    nparts = 1
    if dry_run_plan:
        seg_rows = materialize_plan_physical(plan, seg_dir, dry_run_plan=True)
    elif plan:
        # 每段打包成 json 作为一列，daft.func 内切片并回吐富元数据 json（Daft 执行 ffmpeg）。
        for p in plan:
            p["segment_path"] = _segment_out_path(seg_dir, p, str(p["source_file_path"]))
        plan_json = [json.dumps(p) for p in plan]

        @daft.func(return_dtype=DataType.string())
        def _slice_udf(pj: str) -> str:
            p = json.loads(pj)
            try:
                meta = ffmpeg_slice_segment(
                    str(p["source_file_path"]), int(p["start_ms"]), int(p["end_ms"]), str(p["segment_path"]))
            except Exception as exc:  # 逐段隔离：失败段记失败表，不让一段拖垮整批
                code, detail = _classify_segment_failure(exc)
                try:
                    os.remove(str(p["segment_path"]))
                except OSError:
                    pass
                return json.dumps({**p, "_failure": {"failure_code": code, "error_detail": detail}})
            return json.dumps({**p, **meta})

        df = daft.from_pydict({"_plan": plan_json})
        if is_ray:  # NativeRunner 上 into_partitions 是 no-op → 只在 Ray 下分区，避免无效警告
            # 缺省时:apply 开→ratified 策略常数(media_fanout_audio_v1,physical_segments,200 段/分区)；否则回落旧启发式。显式 fanout_partitions 恒优先。
            from runner.parallelism_apply import resolve_fanout_default
            from runner.ray_profile import profile_partitions
            nparts = (fanout_partitions
                      or profile_partitions(len(plan_json))
                      or resolve_fanout_default("segments", len(plan_json), workload_kind="physical_segments")
                      or _default_fanout_partitions(len(plan_json)))
            df = df.into_partitions(nparts)
        df = df.with_column("_seg", _slice_udf(col("_plan")))
        seg_rows = [json.loads(r["_seg"]) for r in df.select("_seg").to_pylist()]
    else:
        seg_rows = []
    failed = [{**{k: v for k, v in r.items() if k != "_failure"}, **r["_failure"]} for r in seg_rows if "_failure" in r]
    seg_rows = [r for r in seg_rows if "_failure" not in r]
    if not dry_run_plan and len(seg_rows) + len(failed) != len(plan):
        raise RuntimeError(f"audio fan-out 守恒破坏: ok{len(seg_rows)}+fail{len(failed)} != plan{len(plan)}")
    _write_audio_segments_lance(seg_rows, segments_out)
    failures_uri = segment_failures_out or default_segment_failures_uri(segments_out)
    if not dry_run_plan:
        _write_audio_segment_failures_lance(failed, failures_uri)
    if failed:
        print(f"[audio-fanout] {len(failed)}/{len(plan)} 段切片失败已隔离(不炸批) -> {failures_uri}")
    fanout_stage_s = time.perf_counter() - t0
    parallel_info = {"runner": "ray" if is_ray else "native",
                     "fanout_partitions": nparts, "parallel": is_ray and nparts > 1,
                     "segment_failures": {
                         "n_planned": len(plan), "n_ok": len(seg_rows), "n_failed": len(failed),
                         "uri": None if dry_run_plan else failures_uri,
                         "breakdown": {c: sum(1 for f in failed if f["failure_code"] == c)
                                       for c in sorted({f["failure_code"] for f in failed})},
                         "samples": [{k: f.get(k) for k in ("parent_id", "segment_index", "start_ms", "end_ms",
                                                            "failure_code", "error_detail")} for f in failed[:5]]}}
    return seg_rows, fanout_stage_s, parallel_info


def run_two_layer_audio(
    objects_uri: str,
    pipeline: list[dict[str, Any]],
    spec: Mapping[str, Any],
    segments_out: str,
    seg_dir: str,
    *,
    audio_field: str = "file_path",
    dry_run_plan: bool = False,
    fanout_partitions: int | None = None,
    object_partitions: int | None = None,
    use_ray: bool = False,
) -> dict[str, Any]:
    """audio 两层 staged 执行：object → fan-out（物理切片）→ derived（空），三段计时。"""
    survivors, object_stage_s, rows_in, obj_parallel = run_audio_object_stage(
        objects_uri, pipeline, audio_field=audio_field, object_partitions=object_partitions)
    seg_rows, fanout_stage_s, parallel_info = daft_audio_fanout(
        survivors, spec, segments_out, seg_dir, dry_run_plan=dry_run_plan,
        fanout_partitions=fanout_partitions, use_ray=use_ray)
    t2 = time.perf_counter()
    derived_stage_s = time.perf_counter() - t2  # 本轮无 segment 级算子
    counts = audio_segment_rows_by_parent(seg_rows)
    return {
        "object_stage_s": round(object_stage_s, 6),
        "fanout_stage_s": round(fanout_stage_s, 6),
        "derived_stage_s": round(derived_stage_s, 6),
        "total_e2e_s": round(object_stage_s + fanout_stage_s + derived_stage_s, 6),
        "object_rows_in": rows_in,
        "object_rows_surviving": len(survivors),
        "derived_rows": len(seg_rows),
        "per_parent_counts": counts,
        "segments_uri": segments_out,
        "dry_run_plan": dry_run_plan,
        "object_parallel": obj_parallel,
        "fanout_parallel": parallel_info,
    }
