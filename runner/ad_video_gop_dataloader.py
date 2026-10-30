"""AD 视频 GOP dataloader（pipeline_ad_video_gop_dataloader，F–I）。

输入是 A–E 已冻结的 ``ad_video_frames`` / ``ad_video_streams``（开跑前从磁盘重算两张表内容和每个
外部 stream.bin 的 sha，任一不符拒绝运行）。streams 表只存相对 ``stream_key``，机器上的根目录由
``stream_root`` 给出（默认 streams 表所在目录），冻结指纹不含任何机器路径，整份输入目录可以原样拷到
另一台机器复用。Lance 7.0 的外部 blob 只能引用本机绝对 URI，所以每次运行在计时外按
``stream_root/stream_key`` 建一张本机 blob 绑定表（``ad_video_stream_binding.lance``），H 从它取 BlobFile。

- F：内存中的冻结请求清单 ``daft.from_pylist`` ⋈ frames 索引（Daft 原生 left join，保留缺失目标）。
- G：按 (batch_id, stream_id, gop_id) 去重，(batch_id, stream_id) 分区窗口做首尾相接合并（Daft 原生）。
- H：Daft 类 UDF（``@daft.cls`` + ``@daft.method.batch``），native 或 Ray runner 执行：
  B1 每个目标一行，读 [关键帧起点, 目标帧末尾) 解码；B2 每个 (batch_id, stream_id) 一行，组内所有
  读取区间、唯一 GOP 和目标打包在同一行，同批同流的 GOP 复用关系不会被分区拆散。
- I：driver 进程里的 Python/NumPy（不是 Daft 原生，也不是 UDF）按请求顺序在 CPU 上组装 uint8 RGB24 张量，
  标准形状为 [history, camera, H, W, 3]，相机顺序固定为 ``CAMERAS``，历史 0 为当前 sample。张量全部物化即
  停表；oracle、sha、落盘、golden 都在停表后。窗口内另记 Daft 查询（F/G/H）与 I 组装各自的耗时。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from runner.ad_video_common import CAMERAS, default_stream_root, stream_file
from runner.ad_video_rosbag_ingest import lance_table_rollup, stream_files_check

FAIL_CODES = ("missing_camera", "missing_history", "frame_not_indexed", "decode_error", "input_hash_mismatch")
STANDARD_SHAPES = ("r1", "r2s")
REQUEST_COLUMNS = ("batch_id", "slot", "shape", "requested_sample_token", "history_index", "camera_id",
                   "target_stream_id", "target_frame_seq_id")
RESULT_COLUMNS = ("path", "batch_id", "slot", "shape", "requested_sample_token", "history_index", "camera_id",
                  "stream_id", "frame_seq_id", "gop_id", "width", "height", "status", "failure_code",
                  "rgb_sha256", "psnr_db")
RANGE_COLUMNS = ("batch_id", "stream_id", "run_id", "read_start", "read_end", "n_gops")
# UDF 输入：F 阶段 join 后每个目标一行的字段
TARGET_FIELDS = ("batch_id", "slot", "shape", "requested_sample_token", "history_index", "camera_id",
                 "resolved_stream_id", "resolved_frame_seq_id", "resolved_gop_id", "resolved_gop_start_offset",
                 "resolved_frame_offset", "resolved_stream_offset", "resolved_stream_size", "resolved_width",
                 "resolved_height", "status", "failure_code")
ITEM_FIELDS = ("batch_id", "slot", "shape", "requested_sample_token", "history_index", "camera_id", "stream_id",
               "frame_seq_id", "gop_id", "width", "height", "status", "failure_code")
TENSOR_SPEC = {
    "device": "cpu", "container": "numpy.ndarray（C 连续）", "dtype": "uint8", "color": "RGB24",
    "color_conversion": "PyAV to_ndarray(format='rgb24')：yuv420p → RGB24，libswscale 默认矩阵",
    "layout": "标准形状 [history, camera, height, width, channel=3]；非矩形请求（C/负例）为 [slot, height, width, 3]",
    "history_order": "history_index 升序，0 = 当前 sample，1/2 = 上一/上上个历史帧",
    "camera_order": "runner.ad_video_common.CAMERAS 固定顺序（只保留本批出现的相机）",
    "invalid_slots": "失败目标对应位置填 0，valid 掩码同形状为 False",
}
TIMING_BOUNDARY = (
    "start=内存中的冻结请求清单交给 daft.from_pylist；包含 F join、G 去重/合并规划、H Lance 外部 blob 读取 + "
    "PyAV 解码、I CPU 张量组装；stop=本查询窗口的全部张量物化完毕。不含：请求生成、输入冻结复核、oracle 解码、"
    "sha 计算、结果落盘、golden。交付点是 CPU 张量，不代表 NPU 已消费")


# 冻结输入的可移植身份：只有版本号与内容指纹，不含 frames_uri / streams_uri / stream_root 等机器路径
FREEZE_KEYS = ("frames_version", "frames_rollup_sha256", "streams_version", "streams_rollup_sha256",
               "stream_rollup_sha256")


class VideoInputFreezeError(ValueError):
    """入湖输入被移动、改写或不是指定 Lance version。"""


@dataclass(frozen=True)
class ExecConfig:
    """H 阶段执行配置；整份写进 run_result，跨轮/跨机比对时必须一致。"""
    runner: str = "native"            # native | ray
    ray_num_cpus: int | None = None
    partitions: int = 1               # Ray 下 B1 目标行 / B2 (batch, stream) 组行的分区数；native 不分区
    udf_concurrency: int = 1          # 每个解码 UDF 的实例数（>1 时传 daft.cls max_concurrency）
    udf_use_process: bool = False     # UDF 是否放进独立进程；Daft 0.7.2 只要给了 max_concurrency 就会起进程池
    udf_batch_size: int = 64          # 每次 UDF 调用的行数（B1 目标 / B2 组）
    decode_threads: int = 1           # libavcodec 线程数；1 = 单线程确定性基线
    batches_per_query: int = 1        # 每个 Daft 查询窗口包含的 dataloader batch 数

    def validate(self) -> None:
        if self.runner not in ("native", "ray"):
            raise ValueError(f"runner 只能是 native / ray，得到 {self.runner!r}")
        for name in ("partitions", "udf_concurrency", "udf_batch_size", "decode_threads", "batches_per_query"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"ExecConfig.{name} 必须 ≥ 1")


def _cls_kwargs(cfg: ExecConfig) -> dict[str, Any]:
    """daft.cls 参数。实测 Daft 0.7.2 native：传 max_concurrency（哪怕 =1）就改走子进程池，每次查询多付
    进程启动 + 导入的固定开销；单实例且不要求进程隔离时只能不传它。实际执行进程以 UDF 回报的 pid 为准。"""
    if cfg.udf_concurrency == 1 and not cfg.udf_use_process:
        return {"use_process": False}
    return {"max_concurrency": cfg.udf_concurrency, "use_process": True if cfg.udf_use_process else None}


def expected_udf_in_driver(cfg: ExecConfig) -> bool:
    """解码 UDF 应在哪个进程：只有 native + 单实例 + 不要求进程隔离时留在 driver；Ray 一律在 Ray worker。"""
    return cfg.runner == "native" and _cls_kwargs(cfg).get("use_process") is False


def _json_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    lines = sorted(json.dumps(dict(row), sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str)
                   for row in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _normalise_ingest_result(value: Mapping[str, Any]) -> dict[str, Any]:
    """同时接受 ingest CLI 的 ``{pipeline: run_result}`` 与 metrics 里的 run_result。"""
    if "pipeline_ad_video_rosbag_ingest" in value:
        value = value["pipeline_ad_video_rosbag_ingest"]
    if "run_result" in value:
        value = value["run_result"]
    return dict(value)


def load_ingest_result(path: str | Path) -> dict[str, Any]:
    return _normalise_ingest_result(json.loads(Path(path).read_text(encoding="utf-8")))


def freeze_input(frames_uri: str | Path, streams_uri: str | Path,
                 stream_root: str | Path | None = None) -> dict[str, Any]:
    """从磁盘重算 M2 的全部输入指纹，绝不信任旁路 manifest 或表里缓存的 sha。

    stream_rollup_sha256 由每个外部 stream.bin（stream_root/stream_key）的文件实算 sha 构成；文件与
    streams 表记录不符时另记在 stream_file_mismatches 里，verify 时直接拒绝。三个指纹都不含机器路径。
    """
    import lance

    frames = lance.dataset(str(frames_uri))
    streams = lance.dataset(str(streams_uri))
    files = stream_files_check(streams_uri, stream_root)
    return {
        "frames_uri": str(frames_uri), "frames_version": int(frames.version),
        "frames_rollup_sha256": lance_table_rollup(frames_uri),
        "streams_uri": str(streams_uri), "streams_version": int(streams.version),
        "streams_rollup_sha256": lance_table_rollup(streams_uri),
        "stream_rollup_sha256": files["rollup"],
        "stream_root": files["stream_root"],
        "stream_files_checked": files["n_streams"],
        "stream_file_mismatches": files["mismatches"],
    }


def verify_frozen_input(frames_uri: str | Path, streams_uri: str | Path,
                        expected: Mapping[str, Any], stream_root: str | Path | None = None) -> dict[str, Any]:
    actual = freeze_input(frames_uri, streams_uri, stream_root)
    required = FREEZE_KEYS
    missing = [key for key in required if expected.get(key) is None]
    if missing:
        raise VideoInputFreezeError(f"入湖 run_result 缺冻结字段 {missing}；请用当前 M1 代码重跑入湖后再运行 M2")
    if actual["stream_file_mismatches"]:
        raise VideoInputFreezeError(f"外部 stream.bin 与 streams 表记录不符，拒绝运行：{actual['stream_file_mismatches'][:3]}")
    mismatches = {key: {"expected": expected.get(key), "actual": actual.get(key)}
                  for key in required if str(expected.get(key)) != str(actual.get(key))}
    if mismatches:
        raise VideoInputFreezeError(f"M2 输入冻结不符，拒绝运行：{mismatches}")
    return {**actual, "verified": True}


# ============================================================================ 请求清单（计时外生成并冻结）
def _sample_order(frames: list[dict[str, Any]]) -> dict[str, list[str]]:
    """每个 clip 的 sample_token 时间序列；多路相机同 token 只取一次。"""
    found: dict[tuple[str, str], int] = {}
    for row in frames:
        token = row.get("sample_token")
        if token is not None:
            key = (str(row["clip_id"]), str(token))
            found[key] = min(found.get(key, int(row["timestamp_ns"])), int(row["timestamp_ns"]))
    out: dict[str, list[str]] = defaultdict(list)
    for (clip, token), _ in sorted(found.items(), key=lambda item: (item[0][0], item[1], item[0][1])):
        out[clip].append(token)
    return dict(out)


def camera_order(present: Iterable[str]) -> list[str]:
    """固定相机顺序：先按 CAMERAS，再把不在其中的相机按名字排在后面。"""
    present = set(present)
    return [c for c in CAMERAS if c in present] + sorted(present - set(CAMERAS))


def build_requests(frames_uri: str | Path, *, shape: str = "r1", batch_limit: int | None = None,
                   batch_stride: int = 1, cameras: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """生成冻结前的有序请求清单；slot = history_index × 相机数 + 相机序号。

    候选 batch 按 (clip, 时间) 排序后编号，batch_stride=k 只保留编号能被 k 整除的批（等间隔覆盖全部 clip），
    batch_id 用候选编号，所以同一档不同 stride 的同号批内容相同。

    R1 取 ``s, s.prev, s.prev.prev`` 的关键帧；R2s 取关键帧及同一流前 1/2 帧，
    是明确标为压力档的合成形状。只有能构成完整历史的 batch 才进入标准清单；
    ``missing_history`` 由 C/外部请求清单的负例覆盖。
    """
    import lance

    frames = lance.dataset(str(frames_uri)).to_table().to_pylist()
    cam_list = list(cameras) if cameras is not None else camera_order(str(r["camera_id"]) for r in frames)
    by_sample_cam = {(r.get("sample_token"), r["camera_id"]): r for r in frames if r.get("sample_token")}
    by_stream_seq = {(r["stream_id"], int(r["frame_seq_id"])): r for r in frames}
    if batch_stride < 1:
        raise ValueError("batch_stride 必须 ≥ 1")
    rows: list[dict[str, Any]] = []
    cand = emitted = 0
    if shape == "r1":
        for clip, tokens in sorted(_sample_order(frames).items()):
            for pos in range(2, len(tokens)):
                current = tokens[pos]
                chosen = [tokens[pos], tokens[pos - 1], tokens[pos - 2]]
                candidates = [by_sample_cam.get((tok, cam)) for tok in chosen for cam in cam_list]
                if any(x is None for x in candidates):
                    continue
                cand += 1
                if (cand - 1) % batch_stride:
                    continue
                batch_id = f"r1-{cand - 1:06d}"
                slot = 0
                for history_index, token in enumerate(chosen):
                    for camera in cam_list:
                        target = by_sample_cam[(token, camera)]
                        rows.append({"batch_id": batch_id, "slot": slot, "shape": "r1",
                                     "requested_sample_token": current, "history_index": history_index,
                                     "camera_id": camera, "target_stream_id": target["stream_id"],
                                     "target_frame_seq_id": int(target["frame_seq_id"])})
                        slot += 1
                emitted += 1
                if batch_limit is not None and emitted >= batch_limit:
                    return rows
    elif shape == "r2s":
        anchors = sorted((r for r in frames if r.get("sample_token")),
                         key=lambda r: (str(r["clip_id"]), int(r["timestamp_ns"]), str(r["camera_id"])))
        # 以 token 聚合，使一个 batch 始终是同一个样本的所有相机。
        by_token: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in anchors:
            by_token[str(row["sample_token"])].append(row)
        for token, anchor_rows in sorted(by_token.items(), key=lambda item: min(int(r["timestamp_ns"]) for r in item[1])):
            by_camera = {r["camera_id"]: r for r in anchor_rows}
            if any(cam not in by_camera or int(by_camera[cam]["frame_seq_id"]) < 2 for cam in cam_list):
                continue
            cand += 1
            if (cand - 1) % batch_stride:
                continue
            batch_id, slot = f"r2s-{cand - 1:06d}", 0
            for history_index in range(3):
                for camera in cam_list:
                    anchor = by_camera[camera]
                    target = by_stream_seq[(anchor["stream_id"], int(anchor["frame_seq_id"]) - history_index)]
                    rows.append({"batch_id": batch_id, "slot": slot, "shape": "r2s",
                                 "requested_sample_token": token, "history_index": history_index,
                                 "camera_id": camera, "target_stream_id": target["stream_id"],
                                 "target_frame_seq_id": int(target["frame_seq_id"])})
                    slot += 1
            emitted += 1
            if batch_limit is not None and emitted >= batch_limit:
                return rows
    else:
        raise ValueError(f"未知请求形状 {shape!r}（仅 r1 / r2s；C 用 --request-file）")
    return rows


def request_rollup(rows: Iterable[Mapping[str, Any]]) -> str:
    return _json_hash(rows)


def normalise_requests(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """请求清单只保留 REQUEST_COLUMNS 并统一类型；缺列直接拒绝。"""
    out = []
    for i, r in enumerate(rows):
        missing = [c for c in REQUEST_COLUMNS if c not in r]
        if missing:
            raise ValueError(f"请求第 {i} 行缺列 {missing}")
        out.append({"batch_id": str(r["batch_id"]), "slot": int(r["slot"]), "shape": str(r["shape"]),
                    "requested_sample_token": None if r["requested_sample_token"] is None else str(r["requested_sample_token"]),
                    "history_index": int(r["history_index"]), "camera_id": str(r["camera_id"]),
                    "target_stream_id": str(r["target_stream_id"]), "target_frame_seq_id": int(r["target_frame_seq_id"])})
    return out


def write_request_manifest(rows: list[dict[str, Any]], path: str | Path) -> str:
    """冻结请求清单为 JSONL（native / Ray 复用同一份），返回内容 rollup。"""
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                          encoding="utf-8")
    return request_rollup(rows)


# ============================================================================ F / G：Daft 原生计划
def _resolved_df(frames_uri: str | Path, requests: list[dict[str, Any]]):
    """F：左 join 保留所有目标；找不到帧的目标按历史位置给 missing_history / missing_camera。"""
    import daft
    import daft.functions as F
    from daft import DataType as T, col, lit

    req = daft.from_pylist(requests) if requests else daft.from_pydict({name: [] for name in REQUEST_COLUMNS})
    fr = daft.read_lance(str(frames_uri)).select(
        col("stream_id").alias("resolved_stream_id"), col("frame_seq_id").alias("resolved_frame_seq_id"),
        col("gop_id").alias("resolved_gop_id"), col("gop_start_offset").alias("resolved_gop_start_offset"),
        col("gop_end_offset").alias("resolved_gop_end_offset"),
        col("frame_offset_from_keyframe").alias("resolved_frame_offset"), col("width").alias("resolved_width"),
        col("height").alias("resolved_height"), col("stream_offset").alias("resolved_stream_offset"),
        col("stream_size").alias("resolved_stream_size"), "stream_id", "frame_seq_id")
    joined = req.join(fr, left_on=["target_stream_id", "target_frame_seq_id"],
                      right_on=["stream_id", "frame_seq_id"], how="left").exclude("stream_id", "frame_seq_id")
    return joined.with_columns({
        "status": F.when(col("resolved_stream_id").is_null(), lit("failed")).otherwise(lit("ok")),
        "failure_code": F.when(col("resolved_stream_id").is_null() & (col("history_index") > lit(0)), lit("missing_history"))
                         .when(col("resolved_stream_id").is_null(), lit("missing_camera"))
                         .otherwise(lit(None).cast(T.string())),
    })


def _gop_plan(joined):
    """G：批内唯一 GOP + (batch_id, stream_id) 分区窗口的 gaps-and-islands 合并。"""
    from daft import DataType as T, Window, col, lit

    targets = joined.where(col("status") == lit("ok"))
    gops = targets.groupby("batch_id", col("resolved_stream_id").alias("stream_id"),
                           col("resolved_gop_id").alias("gop_id")).agg(
        col("resolved_gop_start_offset").min().alias("gop_start_offset"),
        col("resolved_gop_end_offset").max().alias("gop_end_offset"),
        col("slot").count().alias("target_count"))
    w = Window().partition_by("batch_id", "stream_id").order_by("gop_start_offset")
    cumul = w.rows_between(Window.unbounded_preceding, Window.current_row)
    gops = gops.with_column("prev_end", col("gop_end_offset").lag(1).over(w))
    gops = gops.with_column("new_run", (col("prev_end").is_null() | (col("prev_end") != col("gop_start_offset"))).cast(T.int64()))
    gops = gops.with_column("run_id", col("new_run").sum().over(cumul).cast(T.int64()))
    ranges = gops.groupby("batch_id", "stream_id", "run_id").agg(
        col("gop_start_offset").min().alias("read_start"), col("gop_end_offset").max().alias("read_end"),
        col("gop_id").count().alias("n_gops"))
    return gops, ranges


def _daft_resolve_and_plan(frames_uri: str | Path, requests: list[dict[str, Any]]):
    joined = _resolved_df(frames_uri, requests)
    gops, ranges = _gop_plan(joined)
    return joined, gops, ranges


def _to_rows(df) -> list[dict[str, Any]]:
    return df.to_arrow().to_pylist()


def plan_requests(frames_uri: str | Path, requests: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """物化 F/G 计划，返回有序 resolved targets、唯一 GOP、连续 read ranges（计时外的诊断用）。"""
    joined, gops, ranges = _daft_resolve_and_plan(frames_uri, requests)
    resolved = sorted(_to_rows(joined), key=lambda r: (str(r["batch_id"]), int(r["slot"])))
    return resolved, sorted(_to_rows(gops), key=lambda r: (str(r["batch_id"]), str(r["stream_id"]), int(r["gop_id"]))), \
        sorted(_to_rows(ranges), key=lambda r: (str(r["batch_id"]), str(r["stream_id"]), int(r["run_id"])))


# ============================================================================ H：外部 blob 读取 + PyAV 解码
def bind_streams(streams_uri: str | Path, stream_root: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """计时外：按 stream_root/stream_key 为本机建 blob 绑定表，H 从这张表取 Lance BlobFile。

    冻结的 streams 表是可搬运 catalog，只存相对 stream_key，没有 blob 列；Lance 7.0 外部 blob 只认本机绝对 URI，
    所以绑定表是运行期临时表，不冻结、不搬运，每次运行在本机重建，native / Ray、ARM / x86 走同一条读取路径。
    绑定后逐条核对 BlobFile 大小等于 stream_bytes。
    """
    import lance
    import pyarrow as pa
    from lance.blob import Blob, blob_array, blob_field

    root = Path(stream_root).resolve()
    rows = sorted(lance.dataset(str(streams_uri)).to_table(
        columns=["stream_id", "stream_key", "stream_bytes", "stream_sha256", "status"]).to_pylist(),
        key=lambda r: r["stream_id"])
    tbl = pa.table({
        "stream_id": [r["stream_id"] for r in rows],
        "stream": blob_array([Blob.from_uri(stream_file(root, r["stream_key"]).as_uri()) for r in rows]),
        "stream_bytes": pa.array([int(r["stream_bytes"]) for r in rows], pa.int64()),
        "stream_sha256": [r["stream_sha256"] for r in rows], "status": [r["status"] for r in rows],
    }, schema=pa.schema([pa.field("stream_id", pa.string()), blob_field("stream"),
                         pa.field("stream_bytes", pa.int64()), pa.field("stream_sha256", pa.string()),
                         pa.field("status", pa.string())]))
    uri = Path(out_dir) / "ad_video_stream_binding.lance"
    if uri.exists():
        shutil.rmtree(uri)
    ds = lance.write_dataset(tbl, str(uri), mode="create", data_storage_version="2.2",
                             allow_external_blob_outside_bases=True)
    sizes = [b.size() for b in ds.take_blobs("stream", indices=list(range(len(rows))))] if rows else []
    bad = [r["stream_id"] for r, n in zip(rows, sizes) if n != int(r["stream_bytes"])]
    if bad:
        raise VideoInputFreezeError(f"本机 blob 绑定的大小与 streams 表不符：{bad[:3]}")
    return {"uri": str(uri), "stream_root": str(root), "n_streams": len(rows)}


class _BlobReader:
    """本机 blob 绑定表（bind_streams）上的 range reader；按 stream_id 缓存 BlobFile。"""
    def __init__(self, blob_uri: str | Path):
        import lance
        self.ds = lance.dataset(str(blob_uri))
        rows = self.ds.to_table(columns=["stream_id", "stream_bytes", "stream_sha256", "status"],
                                with_row_id=True).to_pylist()
        self.by_stream = {r["stream_id"]: {**r, "row_id": int(r["_rowid"])} for r in rows}
        self.files: dict[str, Any] = {}

    def read(self, stream_id: str, start: int, end: int) -> bytes:
        if stream_id not in self.by_stream:
            raise KeyError(f"stream 不在 streams 表：{stream_id}")
        if not (0 <= start <= end <= int(self.by_stream[stream_id]["stream_bytes"])):
            raise ValueError(f"非法 range [{start},{end}) for {stream_id}")
        blob = self.files.get(stream_id)
        if blob is None:
            blob = self.ds.take_blobs("stream", ids=[self.by_stream[stream_id]["row_id"]])[0]
            self.files[stream_id] = blob
        blob.seek(start)
        raw = blob.read(end - start)
        if len(raw) != end - start:
            raise IOError(f"short external-blob read {stream_id}: want {end - start}, got {len(raw)}")
        return raw


def _decode_hevc(raw: bytes, threads: int = 1) -> list[Any]:
    """H.265 elementary-stream decode；parser 也要显式 flush，末帧才不会丢。"""
    import av
    decoder = av.CodecContext.create("hevc", "r")
    decoder.thread_count = int(threads)
    if threads > 1:
        decoder.thread_type = "AUTO"
    frames: list[Any] = []
    for packet in decoder.parse(raw):
        frames.extend(decoder.decode(packet))
    for packet in decoder.parse(None):
        frames.extend(decoder.decode(packet))
    frames.extend(decoder.decode(None))
    return frames


def _item(target: Mapping[str, Any], code: str | None, frame: Any = None) -> dict[str, Any]:
    """UDF 输出的一个目标；成功时带 RGB24 字节，失败时只带失败码。"""
    ok = code is None
    return {"batch_id": target["batch_id"], "slot": int(target["slot"]), "shape": target["shape"],
            "requested_sample_token": target["requested_sample_token"], "history_index": int(target["history_index"]),
            "camera_id": target["camera_id"], "stream_id": target.get("resolved_stream_id"),
            "frame_seq_id": target.get("resolved_frame_seq_id"), "gop_id": target.get("resolved_gop_id"),
            "width": int(frame.width) if ok else target.get("resolved_width"),
            "height": int(frame.height) if ok else target.get("resolved_height"),
            "status": "ok" if ok else "failed", "failure_code": code,
            "rgb": frame.to_ndarray(format="rgb24").tobytes() if ok else None}


def _item_dtype():
    from daft import DataType as T
    return T.struct({"batch_id": T.string(), "slot": T.int64(), "shape": T.string(),
                     "requested_sample_token": T.string(), "history_index": T.int64(), "camera_id": T.string(),
                     "stream_id": T.string(), "frame_seq_id": T.int64(), "gop_id": T.int64(), "width": T.int64(),
                     "height": T.int64(), "status": T.string(), "failure_code": T.string(), "rgb": T.binary()})


def _make_b1(cfg: ExecConfig, blob_uri: str | Path):
    """B1 解码 UDF：每个目标独立读 [keyframe, target-end)，不去重也不合并。"""
    import daft
    from daft import DataType as T
    out_t = T.struct({"item": _item_dtype(), "read_calls": T.int64(), "encoded_bytes": T.int64(),
                      "decoded_frames": T.int64(), "worker_pid": T.int64()})

    @daft.cls(**_cls_kwargs(cfg))
    class B1Decoder:
        def __init__(self, uri: str, threads: int):
            self.reader, self.threads = _BlobReader(uri), threads

        @daft.method.batch(return_dtype=out_t, batch_size=cfg.udf_batch_size)
        def __call__(self, targets):
            out, pid = [], os.getpid()
            for t in targets.to_pylist():
                if t["status"] != "ok":
                    out.append({"item": _item(t, str(t["failure_code"])), "read_calls": 0, "encoded_bytes": 0,
                                "decoded_frames": 0, "worker_pid": pid})
                    continue
                calls = nbytes = nframes = 0
                try:
                    start = int(t["resolved_gop_start_offset"])
                    end = int(t["resolved_stream_offset"]) + int(t["resolved_stream_size"])
                    raw = self.reader.read(str(t["resolved_stream_id"]), start, end)
                    calls, nbytes = 1, len(raw)
                    frames = _decode_hevc(raw, self.threads)
                    nframes = len(frames)
                    item = _item(t, None, frames[int(t["resolved_frame_offset"])])
                except Exception:  # 单目标失败可观测，不炸整批
                    item = _item(t, "decode_error")
                out.append({"item": item, "read_calls": calls, "encoded_bytes": nbytes, "decoded_frames": nframes,
                            "worker_pid": pid})
            return out

    return B1Decoder(str(blob_uri), cfg.decode_threads)


def _make_b2(cfg: ExecConfig, blob_uri: str | Path):
    """B2 解码 UDF：一行 = 一个 (batch_id, stream_id) 组；组内每个唯一 GOP 解一次，相邻 GOP 一次读取。"""
    import daft
    from daft import DataType as T
    out_t = T.struct({"items": T.list(_item_dtype()), "read_calls": T.int64(), "encoded_bytes": T.int64(),
                      "decoded_gops": T.int64(), "decoded_frames": T.int64(), "worker_pid": T.int64()})

    @daft.cls(**_cls_kwargs(cfg))
    class B2Decoder:
        def __init__(self, uri: str, threads: int):
            self.reader, self.threads = _BlobReader(uri), threads

        @daft.method.batch(return_dtype=out_t, batch_size=cfg.udf_batch_size)
        def __call__(self, stream_id, targets, ranges, gops):
            out, pid = [], os.getpid()
            for sid, tl, rl, gl in zip(stream_id.to_pylist(), targets.to_pylist(), ranges.to_pylist(), gops.to_pylist()):
                decoded: dict[int, list[Any]] = {}
                calls = nbytes = nframes = 0
                for rng in sorted(rl or [], key=lambda r: int(r["read_start"])):
                    rs, re_ = int(rng["read_start"]), int(rng["read_end"])
                    try:
                        raw = self.reader.read(str(sid), rs, re_)
                    except Exception:
                        continue
                    calls, nbytes = calls + 1, nbytes + len(raw)
                    for g in gl or []:
                        gs, ge = int(g["gop_start_offset"]), int(g["gop_end_offset"])
                        if rs <= gs < re_:
                            try:
                                decoded[int(g["gop_id"])] = _decode_hevc(raw[gs - rs:ge - rs], self.threads)
                                nframes += len(decoded[int(g["gop_id"])])
                            except Exception:
                                pass
                items = []
                for t in tl:
                    if t["status"] != "ok":
                        items.append(_item(t, str(t["failure_code"])))
                        continue
                    frames = decoded.get(int(t["resolved_gop_id"]))
                    offset = int(t["resolved_frame_offset"])
                    items.append(_item(t, None, frames[offset]) if frames is not None and offset < len(frames)
                                 else _item(t, "decode_error"))
                out.append({"items": items, "read_calls": calls, "encoded_bytes": nbytes,
                            "decoded_gops": len(decoded), "decoded_frames": nframes, "worker_pid": pid})
            return out

    return B2Decoder(str(blob_uri), cfg.decode_threads)


def _target_struct():
    import daft.functions as F
    from daft import col
    return F.to_struct(*[col(name) for name in TARGET_FIELDS])


def _b1_query(frames_uri: str | Path, blob_uri: str | Path, requests: list[dict[str, Any]], cfg: ExecConfig):
    df = _resolved_df(frames_uri, requests)
    if cfg.runner == "ray" and cfg.partitions > 1:
        df = df.into_partitions(cfg.partitions)
    return df.select(_make_b1(cfg, blob_uri)(_target_struct()).alias("out"))


def _b2_query(frames_uri: str | Path, blob_uri: str | Path, requests: list[dict[str, Any]], cfg: ExecConfig):
    """B2 的一行 = (batch_id, stream_id)：目标、唯一 GOP、合并区间都在同一行，分区不会拆散 GOP 复用。"""
    import daft.functions as F
    from daft import col
    joined = _resolved_df(frames_uri, requests)
    gops, ranges = _gop_plan(joined)
    target_groups = joined.with_column("group_stream", F.coalesce(col("resolved_stream_id"), col("target_stream_id"))) \
        .groupby("batch_id", "group_stream").agg(_target_struct().list_agg().alias("targets"))
    range_groups = ranges.groupby("batch_id", col("stream_id").alias("group_stream")).agg(
        F.to_struct(col("run_id"), col("read_start"), col("read_end"), col("n_gops")).list_agg().alias("ranges"))
    gop_groups = gops.groupby("batch_id", col("stream_id").alias("group_stream")).agg(
        F.to_struct(col("gop_id"), col("gop_start_offset"), col("gop_end_offset")).list_agg().alias("gops"))
    groups = target_groups.join(range_groups, on=["batch_id", "group_stream"], how="left") \
        .join(gop_groups, on=["batch_id", "group_stream"], how="left")
    if cfg.runner == "ray" and cfg.partitions > 1:
        groups = groups.into_partitions(cfg.partitions)
    dec = _make_b2(cfg, blob_uri)
    return groups.select("batch_id", "group_stream", "ranges",
                         dec(col("group_stream"), col("targets"), col("ranges"), col("gops")).alias("out"))


# ============================================================================ I：CPU 张量组装
def _struct_columns(arr) -> dict[str, Any]:
    """StructArray → {字段名: 已按父偏移/空值对齐的子数组}。"""
    return dict(zip([f.name for f in arr.type], arr.flatten()))


def _binary_views(arr) -> list[memoryview | None]:
    """Binary/LargeBinary 数组的零拷贝逐元素视图。"""
    import numpy as np
    import pyarrow as pa
    if len(arr) == 0:
        return []
    _, offsets_buf, data_buf = arr.buffers()[:3]
    off_t = np.int64 if pa.types.is_large_binary(arr.type) else np.int32
    offsets = np.frombuffer(offsets_buf, dtype=off_t)[arr.offset:arr.offset + len(arr) + 1]
    data = memoryview(data_buf) if data_buf is not None else memoryview(b"")
    valid = arr.is_valid().to_pylist()
    return [data[int(offsets[i]):int(offsets[i + 1])] if valid[i] else None for i in range(len(arr))]


def _collect_items(tbl, nested: bool) -> tuple[list[dict[str, Any]], list[memoryview | None], dict[str, Any]]:
    """UDF 输出表 → (目标元数据, RGB 视图, 读/解码计数)。"""
    import pyarrow.compute as pc
    meta: list[dict[str, Any]] = []
    views: list[memoryview | None] = []
    stats: dict[str, Any] = defaultdict(int)
    pids: set[int] = set()
    for chunk in tbl.column("out").chunks:
        out = _struct_columns(chunk)
        for name, arr in out.items():
            if name == "worker_pid":
                pids.update(x for x in arr.to_pylist() if x is not None)
            elif name not in ("item", "items"):
                stats[name] += int(pc.sum(arr).as_py() or 0)
        items = pc.list_flatten(out["items"]) if nested else out["item"]
        fields = _struct_columns(items)
        cols = {name: fields[name].to_pylist() for name in ITEM_FIELDS}
        meta.extend({name: cols[name][i] for name in ITEM_FIELDS} for i in range(len(items)))
        views.extend(_binary_views(fields["rgb"]))
    stats["worker_pids"] = sorted(pids)
    return meta, views, dict(stats)


def assemble_tensors(requests: list[dict[str, Any]], meta: list[dict[str, Any]],
                     views: list[memoryview | None]) -> dict[str, dict[str, Any]]:
    """按请求顺序把每批目标拷进一块 uint8 RGB24 内存；矩形批 reshape 成 [history, camera, H, W, 3]。"""
    import numpy as np
    index = {(m["batch_id"], int(m["slot"])): (m, v) for m, v in zip(meta, views)}
    by_batch: dict[str, list[dict[str, Any]]] = {}
    for r in requests:
        by_batch.setdefault(r["batch_id"], []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for batch_id, reqs in by_batch.items():
        sizes = {(int(m["height"]), int(m["width"])) for m, _ in (index.get((batch_id, int(r["slot"])), (None, None))
                                                               for r in reqs) if m is not None and m["status"] == "ok"}
        if len(sizes) > 1:
            raise ValueError(f"batch {batch_id} 混合分辨率 {sorted(sizes)}，不能直接组成一个张量（未定义跨分辨率缩放规则）")
        h, w = sizes.pop() if sizes else (0, 0)
        flat = np.empty((len(reqs), h, w, 3), dtype=np.uint8)
        valid = np.zeros(len(reqs), dtype=bool)
        for i, r in enumerate(reqs):
            m, v = index.get((batch_id, int(r["slot"])), (None, None))
            if m is not None and m["status"] == "ok" and v is not None:
                flat[i] = np.frombuffer(v, dtype=np.uint8).reshape(h, w, 3)
                valid[i] = True
            else:
                flat[i] = 0
        hist = sorted({int(r["history_index"]) for r in reqs})
        cams = camera_order(r["camera_id"] for r in reqs)
        rect = len(reqs) == len(hist) * len(cams) and all(
            int(r["slot"]) == i and i == hist.index(int(r["history_index"])) * len(cams) + cams.index(r["camera_id"])
            for i, r in enumerate(reqs))
        if rect:
            tensor, mask, layout = flat.reshape(len(hist), len(cams), h, w, 3), valid.reshape(len(hist), len(cams)), \
                "history,camera,height,width,channel"
        else:
            tensor, mask, layout = flat, valid, "slot,height,width,channel"
        out[batch_id] = {"tensor": tensor, "valid": mask, "flat": flat, "layout": layout, "cameras": cams,
                         "history": hist}
    return out


def _run_window(path: str, frames_uri: str | Path, blob_uri: str | Path, requests: list[dict[str, Any]],
                cfg: ExecConfig) -> dict[str, Any]:
    """一个计时窗口：F/G/H 的 Daft 查询 + I 张量物化。调用方在进入前后掐表。

    phase_s 拆开两段：daft_fgh_s = Daft 查询物化成 Arrow（F/G/H，含 UDF）；i_assemble_s = driver 上的
    Python/NumPy 取出 UDF 结果并拷进张量（I）。两段之和约等于窗口墙钟，I 不归因给 Daft 原生。
    """
    if path not in ("b1", "b2"):
        raise ValueError(f"路径 {path!r} 不走张量窗口")
    t0 = time.perf_counter()
    query = _b1_query if path == "b1" else _b2_query
    tbl = query(frames_uri, blob_uri, requests, cfg).to_arrow()
    t1 = time.perf_counter()
    meta, views, stats = _collect_items(tbl, nested=path == "b2")
    tensors = assemble_tensors(requests, meta, views)
    t2 = time.perf_counter()
    if path == "b2":
        stats["groups"] = tbl.num_rows
    return {"tensors": tensors, "meta": meta, "stats": stats, "_arrow": tbl,
            "phase_s": {"daft_fgh_s": t1 - t0, "i_assemble_s": t2 - t1}}


def _b2_ranges(tbl: Any) -> list[dict[str, Any]]:
    """停表后从 B2 结果取出本窗口实际执行的读取计划（落盘对账用）。"""
    return [{"batch_id": b, "stream_id": s, **r} for b, s, rl in zip(
        tbl.column("batch_id").to_pylist(), tbl.column("group_stream").to_pylist(), tbl.column("ranges").to_pylist())
        for r in (rl or [])]


def _result_rows(path: str, requests: list[dict[str, Any]], window: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict]:
    """停表后：按请求顺序生成结果行，rgb_sha256 取自交付张量的对应切片。"""
    index = {(m["batch_id"], int(m["slot"])): m for m in window["meta"]}
    rows, pixels = [], {}
    pos: dict[str, int] = defaultdict(int)
    for r in requests:
        key = (r["batch_id"], int(r["slot"]))
        m = index.get(key)
        t = window["tensors"][r["batch_id"]]
        i = pos[r["batch_id"]]
        pos[r["batch_id"]] += 1
        if m is None:
            rows.append({"path": path, **{k: r.get(k) for k in ("batch_id", "slot", "shape", "requested_sample_token",
                                                                "history_index", "camera_id")},
                         "stream_id": None, "frame_seq_id": None, "gop_id": None, "width": None, "height": None,
                         "status": "failed", "failure_code": "decode_error", "rgb_sha256": None, "psnr_db": None})
            continue
        sha = hashlib.sha256(t["flat"][i]).hexdigest() if m["status"] == "ok" else None
        if m["status"] == "ok":
            pixels[key] = t["flat"][i]
        rows.append({"path": path, **{k: m[k] for k in ITEM_FIELDS}, "rgb_sha256": sha, "psnr_db": None})
    return rows, pixels


def _windows(requests: list[dict[str, Any]], batches_per_query: int) -> list[list[dict[str, Any]]]:
    order: list[str] = []
    by: dict[str, list[dict[str, Any]]] = {}
    for r in requests:
        if r["batch_id"] not in by:
            order.append(r["batch_id"])
            by[r["batch_id"]] = []
        by[r["batch_id"]].append(r)
    return [[r for b in order[i:i + batches_per_query] for r in by[b]] for i in range(0, len(order), batches_per_query)]


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def _write_lance(rows: list[dict[str, Any]], uri: Path, columns: tuple[str, ...] = RESULT_COLUMNS) -> None:
    import lance
    import pyarrow as pa
    if uri.exists():
        shutil.rmtree(uri)
    if rows:
        lance.write_dataset(pa.Table.from_pylist(rows), str(uri), mode="create")
    else:
        # 结果不能为空并不表示 schema 可以消失；这里的最小空表只用于异常清单。
        lance.write_dataset(pa.table({name: pa.array([], type=pa.string()) for name in columns}), str(uri), mode="create")


def _exec_facts(cfg: ExecConfig) -> dict[str, Any]:
    import av
    import daft
    actual = daft.get_or_create_runner().name
    if actual != cfg.runner:
        raise RuntimeError(f"ExecConfig.runner={cfg.runner} 但当前 Daft runner 是 {actual}；先 set_runner 再运行")
    facts = {**asdict(cfg), "daft_runner": actual, "daft_version": daft.__version__, "pyav_version": av.__version__,
             "decode_thread_type": "AUTO" if cfg.decode_threads > 1 else "single",
             "udf_cls_kwargs": _cls_kwargs(cfg), "driver_pid": os.getpid(),
             "expected_udf_in_driver": expected_udf_in_driver(cfg),
             # 性能口径：每个 Daft 查询窗口都重新构造解码 UDF 实例（Ray 下重起 actor、native 进程池重起进程），
             # 窗口计时含 UDF 冷启动；摊薄只能调 batches_per_query。跨窗口常驻 worker 不是本实现的口径。
             "udf_lifecycle": "per_query_window_cold"}
    if actual == "ray":
        import ray
        facts["ray_cluster_cpus"] = ray.cluster_resources().get("CPU") if ray.is_initialized() else None
    return facts


def placement_check(exec_config: Mapping[str, Any] | None, path_metrics: Mapping[str, Any],
                    paths: Iterable[str]) -> dict[str, Any]:
    """H 的解码 UDF 是否真的在声明的位置执行：Daft runner 与配置一致；Ray（或 native 进程池）下所有
    UDF pid 都不是 driver pid，native 单实例下恰好是 driver pid。防止 Ray 悄悄退回 driver 执行仍过 golden。"""
    ex = dict(exec_config or {})
    driver = ex.get("driver_pid")
    try:    # 期望位置从配置字段重新推出，不信任运行自报的 expected_udf_in_driver
        want_in = expected_udf_in_driver(ExecConfig(**{k: ex[k] for k in ExecConfig.__dataclass_fields__}))
    except (KeyError, TypeError):
        want_in = None
    per_path: dict[str, Any] = {}
    ok = bool(ex) and ex.get("daft_runner") == ex.get("runner") and driver is not None and want_in is not None \
        and ex.get("expected_udf_in_driver") == want_in
    for path in paths:
        if path not in ("b1", "b2"):
            continue
        pids = set((path_metrics.get(path) or {}).get("udf_worker_pids") or [])
        in_driver = bool(pids) and pids == {driver}
        off_driver = bool(pids) and driver not in pids
        per_path[path] = {"udf_worker_pids": sorted(pids), "in_driver": in_driver, "off_driver": off_driver}
        ok = ok and (in_driver if want_in else off_driver)
    return {"ok": bool(ok and per_path), "daft_runner": ex.get("daft_runner"), "runner": ex.get("runner"),
            "driver_pid": driver, "expected_udf_in_driver": want_in, "paths": per_path}


def dataloader_gates(out_dir: str | Path, frames_uri: str | Path, streams_uri: str | Path,
                     expected_freeze: Mapping[str, Any], run_facts: Mapping[str, Any] | None = None, *,
                     oracle: Any = None, stream_root: str | Path | None = None) -> dict[str, Any]:
    """从落盘的请求/结果/oracle/range 表 + 独立 oracle 重算 golden 事实。

    oracle 未给出时（golden 抽取器）重新从 stream.bin 顺序完整解码；期望的唯一 GOP 与读取区间由 oracle
    用纯 Python 从请求清单 + frames 表独立算出，不复用被测 G 计划。
    """
    import lance
    from runner.ad_video_oracle import IndependentOracle

    out = Path(out_dir)
    facts = dict(run_facts or {})
    req = lance.dataset(str(out / "ad_video_requests.lance")).to_table().to_pylist()
    res = lance.dataset(str(out / "ad_video_target_results.lance")).to_table().to_pylist()
    oracle_tbl = lance.dataset(str(out / "ad_video_oracle.lance")).to_table().to_pylist()
    ranges = lance.dataset(str(out / "ad_video_read_ranges.lance")).to_table().to_pylist()
    gates: dict[str, bool] = {}
    details: dict[str, Any] = {}
    try:
        verify_frozen_input(frames_uri, streams_uri, expected_freeze, stream_root)
        gates["input_freeze"] = True
    except VideoInputFreezeError as exc:
        gates["input_freeze"] = False
        details["input_freeze"] = str(exc)[:500]
    if oracle is None:
        oracle = IndependentOracle(frames_uri, streams_uri, req, stream_root)
        oracle.decode()
    gates["request_integrity"] = not oracle.problems and bool(req)
    details["oracle_problems"] = oracle.problems[:20]

    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in res:
        by_path[str(row["path"])].append(row)
    want_paths = list(facts.get("paths") or sorted(by_path))
    gates["all_paths_reported"] = bool(want_paths) and sorted(by_path) == sorted(want_paths)
    violations: list[str] = []
    n_ok: dict[str, int] = {}
    for path, rows in by_path.items():
        cmp = oracle.compare(path, rows)
        violations += cmp["violations"]
        n_ok[path] = cmp["n_ok"]
    gates["targets_match_oracle"] = bool(by_path) and not violations
    details["target_violations"] = violations[:20]
    details["n_ok"] = n_ok
    allowed = set(FAIL_CODES)
    gates["failure_codes_known"] = all(r.get("status") == "ok" or r.get("failure_code") in allowed for r in res)
    # 任何一条路径都不能“全部失败也算通过”；标准形状（r1/r2s）要求每个目标都成功。
    gates["targets_decoded"] = bool(n_ok) and all(v > 0 for v in n_ok.values())
    shapes = {str(r["shape"]) for r in req}
    if shapes <= set(STANDARD_SHAPES):
        gates["standard_shape_all_ok"] = all(e["status"] == "ok" for e in oracle.expected) and \
            all(r.get("status") == "ok" for r in res)
    want_oracle = {(r["batch_id"], int(r["slot"])): r.get("rgb_sha256") for r in oracle.oracle_rows()}
    got_oracle = {(r["batch_id"], int(r["slot"])): r.get("rgb_sha256") for r in oracle_tbl}
    gates["oracle_table_consistent"] = want_oracle == got_oracle
    want_ranges = oracle.expected_ranges()
    got_ranges = sorted((str(r["batch_id"]), str(r["stream_id"]), int(r["read_start"]), int(r["read_end"]),
                         int(r["n_gops"])) for r in ranges)
    gates["range_plan"] = got_ranges == want_ranges
    details["expected_unique_gops"] = len(oracle.expected_gops())
    details["expected_read_ranges"] = len(want_ranges)
    pm = facts.get("path_metrics") or {}
    if "b2" in want_paths:
        b2 = pm.get("b2") or {}
        # 每个唯一 GOP 恰好解码一次、每段合并区间恰好读一次（每轮每窗口）
        gates["b2_gop_reuse"] = b2.get("decoded_gops") == len(oracle.expected_gops()) and \
            b2.get("read_calls") == len(want_ranges)
    if facts:
        gates["rounds_consistent"] = bool(facts.get("rounds_consistent"))
        gates["timing_boundary_declared"] = facts.get("timing_boundary") == TIMING_BOUNDARY
        if any(p in ("b1", "b2") for p in want_paths):
            placement = placement_check(facts.get("exec_config"), pm, want_paths)
            gates["execution_placement"] = placement["ok"]
            details["execution_placement"] = placement
    return {"all_ok": all(gates.values()), "gates": gates, "details": details,
            "counts": {"requests": len(req), "results": len(res), "oracle": len(oracle_tbl), "ranges": len(ranges)}}


def run_ad_video_gop_dataloader(frames_uri: str | Path, streams_uri: str | Path, out_dir: str | Path, *,
                                ingest_result: Mapping[str, Any], shape: str = "r1", paths: Iterable[str] = ("b1", "b2"),
                                batch_limit: int | None = 1, batch_stride: int = 1, request_rows: list[dict[str, Any]] | None = None,
                                exec_config: ExecConfig | None = None, rounds: int = 1, warmup: int = 0,
                                stream_root: str | Path | None = None) -> dict[str, Any]:
    """运行 F–I。B1/B2 在 Daft（native/Ray）上执行并按 TIMING_BOUNDARY 计时。

    每轮每路径、每个查询窗口单独掐表；停表后才算 sha、比 oracle。第一轮计时结果落盘，其余轮次的
    sha 必须与第一轮逐目标相同（rounds_consistent）。单次通过只是正确性，不是吞吐结论。
    """
    from runner.ad_video_oracle import IndependentOracle

    cfg = exec_config or ExecConfig()
    cfg.validate()
    if rounds < 1 or warmup < 0:
        raise ValueError("rounds ≥ 1, warmup ≥ 0")
    exec_facts = _exec_facts(cfg)
    expected = _normalise_ingest_result(ingest_result).get("frozen_output") or {}
    root = Path(stream_root) if stream_root is not None else default_stream_root(streams_uri)
    freeze = verify_frozen_input(frames_uri, streams_uri, expected, root)
    requested = normalise_requests(request_rows if request_rows is not None
                                   else build_requests(frames_uri, shape=shape, batch_limit=batch_limit,
                                                      batch_stride=batch_stride))
    if not requested:
        raise ValueError(f"shape={shape} 没有能构成完整历史的请求；检查输入帧表或降低历史深度")
    shapes = sorted({r["shape"] for r in requested})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    req_sha = write_request_manifest(requested, out / "ad_video_requests.jsonl")
    binding = bind_streams(streams_uri, root, out)   # 计时外；H 只从本机绑定表读 BlobFile

    # 开跑前全量过一遍独立参照（计时外）
    oracle = IndependentOracle(frames_uri, streams_uri, requested, root)
    oracle.decode()
    if oracle.problems:
        raise ValueError(f"请求清单或输入未通过 oracle 预检：{oracle.problems[:5]}")

    chosen = tuple(paths)
    unknown = [p for p in chosen if p not in ("b1", "b2")]
    if unknown or not chosen:
        raise ValueError(f"paths 只能取 b1、b2：{list(chosen)}")
    tensor_paths = list(chosen)
    windows = _windows(requested, cfg.batches_per_query)
    timing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    first_rows: dict[str, list[dict[str, Any]]] = {}
    first_sha: dict[str, dict[tuple[str, int], str | None]] = {}
    first_stats: dict[str, dict[str, int]] = {}
    b2_ranges: list[dict[str, Any]] = []
    violations: list[str] = []
    rounds_consistent = True
    tensor_facts: dict[str, Any] = {}
    pid_sets: dict[str, set[int]] = defaultdict(set)
    schedule = [("warmup", i) for i in range(warmup)] + [("timed", i) for i in range(rounds)]
    for kind, idx in schedule:
        order = tensor_paths if idx % 2 == 0 else list(reversed(tensor_paths))   # 各轮交替先后
        for path in order:
            rows_all: list[dict[str, Any]] = []
            stats_all: dict[str, int] = defaultdict(int)
            for w_idx, wreqs in enumerate(windows):
                t0 = time.perf_counter()
                win = _run_window(path, frames_uri, binding["uri"], wreqs, cfg)
                wall = time.perf_counter() - t0
                # ---- 停表 ----
                tbl = win.pop("_arrow")
                n_batches = len(win["tensors"])
                if kind == "timed":
                    timing[path].append({"round": idx, "window": w_idx, "n_batches": n_batches,
                                         "n_targets": len(wreqs), "wall_s": round(wall, 6),
                                         **{k: round(v, 6) for k, v in win["phase_s"].items()}})
                rows, pixels = _result_rows(path, wreqs, win)
                if kind == "timed" and idx == 0:
                    cmp = oracle.compare(path, rows, pixels, subset=[(r["batch_id"], r["slot"]) for r in wreqs])
                    violations += cmp["violations"]
                    for r in rows:
                        r["psnr_db"] = cmp["psnr_db"].get((r["batch_id"], int(r["slot"])))
                    if not tensor_facts:
                        sample = next(iter(win["tensors"].values()))
                        tensor_facts = {"example_batch_shape": list(sample["tensor"].shape),
                                        "dtype": str(sample["tensor"].dtype), "layout": sample["layout"],
                                        "cameras": sample["cameras"], "history": sample["history"],
                                        "c_contiguous": bool(sample["flat"].flags["C_CONTIGUOUS"])}
                    if path == "b2":
                        b2_ranges += _b2_ranges(tbl)
                for k, v in win["stats"].items():
                    if k == "worker_pids":
                        pid_sets[path].update(v)
                    else:
                        stats_all[k] += int(v)
                rows_all += rows
                del win, pixels, tbl
            sha = {(r["batch_id"], int(r["slot"])): r["rgb_sha256"] for r in rows_all}
            if kind == "timed" and idx == 0:
                first_rows[path], first_sha[path], first_stats[path] = rows_all, sha, dict(stats_all)
                # 整条路径的顺序/条目核对（窗口内比对只看各自子集）
                keys = [(r["batch_id"], int(r["slot"])) for r in rows_all]
                if keys != [(r["batch_id"], int(r["slot"])) for r in requested]:
                    violations.append(f"{path}: 结果顺序/条目与请求清单不一致")
            elif path in first_sha and sha != first_sha[path]:
                rounds_consistent = False

    if "b2" not in chosen:
        _, _, plan_ranges = plan_requests(frames_uri, requested)   # 计时外，仅为落盘读取计划
        b2_ranges = plan_ranges
    result_rows = [r for p in chosen for r in first_rows.get(p, [])]
    _write_lance(requested, out / "ad_video_requests.lance", REQUEST_COLUMNS)
    _write_lance(result_rows, out / "ad_video_target_results.lance")
    _write_lance(oracle.oracle_rows(), out / "ad_video_oracle.lance")
    _write_lance([{k: r[k] for k in RANGE_COLUMNS} for r in b2_ranges], out / "ad_video_read_ranges.lance", RANGE_COLUMNS)

    path_metrics: dict[str, Any] = {}
    for path in tensor_paths:
        walls = [w["wall_s"] for w in timing[path]]
        per_batch = [w["wall_s"] / w["n_batches"] for w in timing[path] if w["n_batches"]]
        per_round = [sum(w["wall_s"] for w in timing[path] if w["round"] == i) for i in range(rounds)]
        pids = pid_sets[path]
        fgh = sum(w["daft_fgh_s"] for w in timing[path])
        i_s = sum(w["i_assemble_s"] for w in timing[path])
        path_metrics[path] = {**first_stats[path], "udf_worker_processes": len(pids),
                              "udf_worker_pids": sorted(pids),
                              "udf_in_driver_process": pids == {os.getpid()}, "rounds_wall_s": [round(x, 6) for x in per_round],
                              "window_wall_s_p50": _pct(walls, 0.5), "window_wall_s_p90": _pct(walls, 0.9),
                              "batch_wall_s_p50": _pct(per_batch, 0.5), "batch_wall_s_p90": _pct(per_batch, 0.9),
                              # 窗口内分相（全部计时轮之和）：Daft 查询 F/G/H vs driver Python/NumPy 组装 I
                              "daft_fgh_s_total": round(fgh, 6), "i_assemble_s_total": round(i_s, 6),
                              "i_assemble_share": round(i_s / sum(walls), 4) if sum(walls) else None,
                              "windows": timing[path]}
    run_facts = {"paths": list(chosen), "path_metrics": path_metrics, "rounds_consistent": rounds_consistent,
                 "timing_boundary": TIMING_BOUNDARY, "exec_config": exec_facts}
    gates = dataloader_gates(out, frames_uri, streams_uri, expected, run_facts, oracle=oracle, stream_root=root)
    if violations:
        gates["gates"]["in_run_oracle"] = False
        gates["all_ok"] = False
    gates["details"]["in_run_violations"] = violations[:20]
    import lance
    outputs = {name: str(out / f"{name}.lance") for name in ("ad_video_requests", "ad_video_target_results", "ad_video_oracle", "ad_video_read_ranges")}
    formal = bool(gates["all_ok"] and freeze["verified"])
    psnr_values = [r["psnr_db"] for r in result_rows if r.get("psnr_db") is not None]
    psnr_min = min(psnr_values) if psnr_values else None
    run_result = {"status": "ok", "formal": formal,
                  "scope": {"shape": shape if request_rows is None else ",".join(shapes), "shapes": shapes,
                            "paths": list(chosen), "batches": len({r["batch_id"] for r in requested}),
                            "batch_limit": batch_limit if request_rows is None else None,
                            "batch_stride": batch_stride if request_rows is None else None,
                            "request_file": request_rows is not None},
                  "fingerprints": {"input_fingerprint": _json_hash([{k: freeze[k] for k in FREEZE_KEYS},
                                                                    {"request_rollup_sha256": req_sha}]),
                                   **{k: v for k, v in freeze.items() if k.endswith("sha256")}},
                  "frozen_input": freeze, "stream_binding": binding, "request_rollup_sha256": req_sha,
                  "request_manifest": str(out / "ad_video_requests.jsonl"),
                  "exec_config": exec_facts, "rounds": rounds, "warmup": warmup,
                  "timing_boundary": TIMING_BOUNDARY, "tensor_spec": {**TENSOR_SPEC, **tensor_facts},
                  "path_metrics": path_metrics, "rounds_consistent": rounds_consistent,
                  "psnr_db_min": "inf" if psnr_min == math.inf else psnr_min,   # 诊断；inf = 全部逐字节相同
                  "formal_perf": False,
                  "perf_note": "单次运行只作正确性与诊断；吞吐结论须按冻结的轮次规则在 benchmark 主机上采集",
                  "gates": gates, "lance_outputs": outputs,
                  "lance_output_versions": {name: lance.dataset(uri).version for name, uri in outputs.items()},
                  "primary_output": "ad_video_target_results"}
    return {"shape": run_result["scope"]["shape"], "paths": list(chosen), "requests": len(requested),
            "unique_gops": len(oracle.expected_gops()), "read_ranges": len(oracle.expected_ranges()),
            "path_metrics": path_metrics, "run_result": run_result}
