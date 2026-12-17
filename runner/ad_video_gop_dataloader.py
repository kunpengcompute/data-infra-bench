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

路径 E 是可选的 Lance 媒体引擎：它需要 media-reference 索引表，普通 Lance 7 环境没有这个 ABI，故在
preflight 失败时 loud fail，绝不悄悄退化成 B2。E 只交回 RGB sha，不进 I 的张量计时。
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from runner.ad_video_common import (CAMERAS, DEFAULT_PIXEL_FORMAT, default_stream_root, frame_pixels,
                                    pixel_array, pixel_spec, stream_file)
from runner.ad_video_rosbag_ingest import lance_table_rollup, stream_files_check

FAIL_CODES = ("missing_camera", "missing_history", "frame_not_indexed", "decode_error", "input_hash_mismatch")
STANDARD_SHAPES = ("r1", "r2s", "r2g", "t10")
_FRAME_HISTORY_STRIDE = {"r2s": 1, "r2g": 2}   # 合成形状：同一流上历史帧与锚点的帧间隔
# 按真实时间戳取历史帧的形状 t10：当前帧 + 前 0.1 s + 前 0.2 s，六路相机共 18 个目标。
# 采样空间：锚点 = nuScenes 关键帧 sample（约 2 Hz）；同一 sample 的六路相机各取自己的关键帧作为当前帧（按 sample_token
# 对齐，不是同一时刻）。历史帧：在同一路流里“不晚于当前帧”的帧中，选与目标时间（当前帧时间 − 偏移）绝对差最小的一帧，
# 该帧可能早于也可能晚于目标时间；|实际 − 目标| > TIME_HISTORY_TOL_NS 的批整批拒绝并记录原因，不插值、不补帧、
# 不改时间戳。源相机名义约 12 Hz；nuScenes mini 的相机时间戳落在 50 ms 网格上。
# “随机 clip”= 有效锚点按固定种子打乱顺序后输出，不是生产随机采样合同。
_TIME_HISTORY_S = {"t10": (0.0, 0.1, 0.2)}
TIME_HISTORY_TOL_NS = 50_000_000
TIME_SHAPE_SEED = 20261112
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
# worker 内公共后处理（worker_tensor_size 给出时）的计时边界：缩放与组装发生在 Daft 查询内的 UDF 里，
# 不能再把查询段称作纯 F/G/H，也不能把 driver 取 Arrow 视图称作 I 组装；两段只按实际含义命名，不由差值推导纯 Daft 开销。
TIMING_BOUNDARY_WORKER = (
    "start=内存中的冻结请求清单交给 daft.from_pylist；包含 F join、G 去重/合并规划、H Lance 外部 blob 读取 + "
    "PyAV 解码、按 batch 聚合、worker 内公共缩放（libswscale BILINEAR，threads=1）与 CPU 张量组装、Arrow 返回 driver；"
    "stop=driver 取得本窗口全部张量的只读视图。分段：daft_query_incl_worker_postprocess_s（查询物化，含 worker 内缩放与组装）、"
    "driver_arrow_view_s（driver 从 Arrow 取视图与元数据，不含像素拷贝）。不含：请求生成、输入冻结复核、oracle 解码、"
    "sha 计算、结果落盘、golden。交付点是 CPU 张量，不代表 NPU 已消费")


def tensor_spec_for(pixel_format: str = DEFAULT_PIXEL_FORMAT) -> dict[str, Any]:
    """交付张量规格；rgb24 即 TENSOR_SPEC 原样，gray12le 为无通道轴的小端 uint16 GRAY12LE。"""
    if pixel_format == DEFAULT_PIXEL_FORMAT:
        return dict(TENSOR_SPEC)
    spec = pixel_spec(pixel_format)
    return {**TENSOR_SPEC, "dtype": "uint16（小端）", "color": spec["color"],
            "value_range": list(spec["value_range"]),
            "color_conversion": f"解码帧 → {spec['color']}（libswscale；12-bit 单色源为同格式逐行拷贝，样本不变）",
            "layout": f"标准形状 [history, camera, {spec['layout_suffix'].replace(',', ', ')}]；"
                      f"非矩形请求（C/负例）为 [slot, {spec['layout_suffix'].replace(',', ', ')}]"}


def timing_boundary_for(exec_config: Mapping[str, Any] | None) -> str:
    return TIMING_BOUNDARY_WORKER if (exec_config or {}).get("worker_tensor_size") else TIMING_BOUNDARY


# 冻结输入的可移植身份：只有版本号与内容指纹，不含 frames_uri / streams_uri / stream_root 等机器路径
FREEZE_KEYS = ("frames_version", "frames_rollup_sha256", "streams_version", "streams_rollup_sha256",
               "stream_rollup_sha256")


class VideoInputFreezeError(ValueError):
    """入湖输入被移动、改写或不是指定 Lance version。"""


class MediaEnginePreflightError(RuntimeError):
    """路径 E 未运行时必须给出具体缺失项。"""


# 路径 E 的正式基线：the configured media-engine build@b76ee5ba（宿主零拷贝 e287dea6 + 线程选项 dfda45ff
# + 补齐 python/Cargo.lock）。只认精确提交号：历史 dfda45ff / legacy-build 与任何后代都标 legacy，只作对照。
MEDIA_ENGINE_CURRENT_COMMIT = "b76ee5ba15d88c72d0ea3982e941f1623dc0ddf1"
# GRAY12LE 测试线的引擎：外部媒体引擎之上新增 GRAY12LE 输出的版本。
# B（原版 FFmpeg 8.1.2）与 FB（同版本 + 七补丁）由同一提交构建，只差 FFmpeg 源码；按输出格式各认各的提交，
# rgb24 线的正式基线不变。
MEDIA_ENGINE_GRAY12LE_COMMIT = "570a5fa9124233b339aa293a230320495175f73f"


def media_engine_commit_for(pixel_format: str = DEFAULT_PIXEL_FORMAT) -> str:
    """该输出格式认定的引擎提交：rgb24 = 正式基线，gray12le = GRAY12LE 测试线。"""
    if pixel_format == DEFAULT_PIXEL_FORMAT:
        return MEDIA_ENGINE_CURRENT_COMMIT
    if pixel_format == "gray12le":
        return MEDIA_ENGINE_GRAY12LE_COMMIT
    raise MediaEnginePreflightError(f"没有为 {pixel_format} 认定的引擎提交")
# FFmpeg provider 的部署期输出格式；未设置 = rgb24（旧引擎没有这个变量，只能输出 RGB24）。
MEDIA_OUTPUT_PIXEL_FORMAT_ENV = "LANCE_FFMPEG_OUTPUT_PIXEL_FORMAT"
# FFmpeg provider 的部署期线程配置；未设置 = 引擎默认严格单线程，设置时引擎同时绑定帧级线程。
MEDIA_DECODER_THREADS_ENV = "LANCE_FFMPEG_DECODER_THREADS"
MEDIA_BUILD_STAMP_KEYS = ("source_rev", "dirty", "python_extension_sha256", "engine_sha256")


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
    # 公共缩放 + worker 内组装：给出（如 "1280x704"）时，解码后在同一 Daft 查询里按 batch 聚到一个 Ray worker，
    # 用 ad_video_common.resize_rgb 缩放、组装成 uint8 张量后整块返回；None = 原分辨率、driver 组装（既有行为）
    worker_tensor_size: str | None = None
    # 输出像素格式：由入湖结果 frozen_output.output_pixel_format 决定（缺省 rgb24）；运行时与入湖不一致即拒绝
    pixel_format: str = DEFAULT_PIXEL_FORMAT

    def validate(self) -> None:
        if self.runner not in ("native", "ray"):
            raise ValueError(f"runner 只能是 native / ray，得到 {self.runner!r}")
        for name in ("partitions", "udf_concurrency", "udf_batch_size", "decode_threads", "batches_per_query"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"ExecConfig.{name} 必须 ≥ 1")
        if self.decode_threads > 64:
            raise ValueError("ExecConfig.decode_threads 不得超过 64（与引擎线程变量的上限一致）")
        if self.worker_tensor_size is not None:
            from runner.ad_video_common import parse_tensor_size
            parse_tensor_size(self.worker_tensor_size)
        pixel_spec(self.pixel_format)


# 各阶段实现：run_ad_video_gop_dataloader 开跑前经 bind_stage_impls 从注册表绑定（registry.OP_IMPLS），
# 查询构造时用 _stage 取用；直接调用查询函数（单测）时取模块默认实现。
_STAGE_IMPLS: dict[str, Any] = {}

PATH_STAGES: dict[str, tuple[str, ...]] = {
    "b1": ("ad_video_frame_lookup_join", "ad_video_pyav_b1_decode"),
    "b2": ("ad_video_frame_lookup_join", "ad_video_gop_deduplicate", "ad_video_adjacent_gop_coalesce",
           "ad_video_pyav_b2_decode"),
    "seq": ("ad_video_frame_lookup_join", "ad_video_pyav_seq_decode"),
    "e": ("ad_video_frame_lookup_join", "ad_video_media_engine_decode"),
}


def _stage(name: str, default: Any) -> Any:
    return _STAGE_IMPLS.get(name, default)


def bind_stage_impls(ledger: Any, path: str, cfg: "ExecConfig") -> None:
    """按路线把 F/G/H/I 各算子绑定到注册表实现并登记（G 的去重与相邻合并由同一实现完成）。"""
    for name in PATH_STAGES[path]:
        _STAGE_IMPLS[name] = ledger.resolve(name, "ad_stage", route=path)
    if path == "b2" and _STAGE_IMPLS["ad_video_gop_deduplicate"] is not _STAGE_IMPLS["ad_video_adjacent_gop_coalesce"]:
        raise ValueError("G 段 GOP 去重与相邻合并由同一实现完成，两个算子须绑定同一实现")
    tensor = "ad_video_worker_tensor_assemble" if cfg.worker_tensor_size is not None else "ad_video_tensor_assemble"
    _STAGE_IMPLS[tensor] = ledger.resolve(tensor, "ad_stage", route=path)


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
    """从磁盘重算取帧阶段的全部输入指纹，绝不信任旁路 manifest 或表里缓存的 sha。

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
        raise VideoInputFreezeError(f"入湖 run_result 缺冻结字段 {missing}；请用当前代码重跑入湖后再运行取帧")
    if actual["stream_file_mismatches"]:
        raise VideoInputFreezeError(f"外部 stream.bin 与 streams 表记录不符，拒绝运行：{actual['stream_file_mismatches'][:3]}")
    mismatches = {key: {"expected": expected.get(key), "actual": actual.get(key)}
                  for key in required if str(expected.get(key)) != str(actual.get(key))}
    if mismatches:
        raise VideoInputFreezeError(f"取帧输入冻结不符，拒绝运行：{mismatches}")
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
                   batch_stride: int = 1, cameras: Iterable[str] | None = None,
                   sample_tokens: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """生成冻结前的有序请求清单；slot = history_index × 相机数 + 相机序号。

    ``sample_tokens`` 给出时（难例挖掘的 hc_events），R1 只为这些 sample 建批，batch_id 仍是全量候选编号，
    缺完整历史的 token 不进清单（由调用方用 :func:`token_coverage` 报告）；此时不允许再按 stride 抽样。

    候选 batch 按 (clip, 时间) 排序后编号，batch_stride=k 只保留编号能被 k 整除的批（等间隔覆盖全部 clip），
    batch_id 用候选编号，所以同一档不同 stride 的同号批内容相同。

    R1 取 ``s, s.prev, s.prev.prev`` 的关键帧；R2s 取关键帧及同一流前 1/2 帧，是明确标为压力档的合成形状；
    R2g 取关键帧及同一流前 2/4 帧，同样是合成形状：3 帧跨度不超过 5 帧，每路落在 1～2 个 GOP（5 帧 GOP），
    用来接近 AD“3 个 token 落在连续 2 个 GOP 内”的读取形状。只有能构成完整历史的 batch 才进入标准清单；
    ``missing_history`` 由 C/外部请求清单的负例覆盖。
    """
    import lance

    frames = lance.dataset(str(frames_uri)).to_table().to_pylist()
    cam_list = list(cameras) if cameras is not None else camera_order(str(r["camera_id"]) for r in frames)
    by_sample_cam = {(r.get("sample_token"), r["camera_id"]): r for r in frames if r.get("sample_token")}
    by_stream_seq = {(r["stream_id"], int(r["frame_seq_id"])): r for r in frames}
    if batch_stride < 1:
        raise ValueError("batch_stride 必须 ≥ 1")
    wanted = None if sample_tokens is None else {str(t) for t in sample_tokens}
    if wanted is not None and (shape != "r1" or batch_stride != 1):
        raise ValueError("外部 sample_tokens 只用于 r1 且不可与 batch_stride 同用")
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
                if (cand - 1) % batch_stride or (wanted is not None and current not in wanted):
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
    elif shape in _FRAME_HISTORY_STRIDE:
        stride = _FRAME_HISTORY_STRIDE[shape]
        anchors = sorted((r for r in frames if r.get("sample_token")),
                         key=lambda r: (str(r["clip_id"]), int(r["timestamp_ns"]), str(r["camera_id"])))
        # 以 token 聚合，使一个 batch 始终是同一个样本的所有相机。
        by_token: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in anchors:
            by_token[str(row["sample_token"])].append(row)
        for token, anchor_rows in sorted(by_token.items(), key=lambda item: min(int(r["timestamp_ns"]) for r in item[1])):
            by_camera = {r["camera_id"]: r for r in anchor_rows}
            if any(cam not in by_camera or int(by_camera[cam]["frame_seq_id"]) < 2 * stride for cam in cam_list):
                continue
            cand += 1
            if (cand - 1) % batch_stride:
                continue
            batch_id, slot = f"{shape}-{cand - 1:06d}", 0
            for history_index in range(3):
                for camera in cam_list:
                    anchor = by_camera[camera]
                    target = by_stream_seq[(anchor["stream_id"], int(anchor["frame_seq_id"]) - history_index * stride)]
                    rows.append({"batch_id": batch_id, "slot": slot, "shape": shape,
                                 "requested_sample_token": token, "history_index": history_index,
                                 "camera_id": camera, "target_stream_id": target["stream_id"],
                                 "target_frame_seq_id": int(target["frame_seq_id"])})
                    slot += 1
            emitted += 1
            if batch_limit is not None and emitted >= batch_limit:
                return rows
    elif shape in _TIME_HISTORY_S:
        rows = _time_history_requests(frames, shape, cam_list, batch_limit=batch_limit, batch_stride=batch_stride)
    else:
        raise ValueError(f"未知请求形状 {shape!r}（仅 r1 / r2s / r2g / t10；C 用 --request-file）")
    return rows


def _time_history_plan(frames: list[dict[str, Any]], shape: str, cam_list: list[str]) -> dict[str, Any]:
    """t10 的选帧计划：accepted = [(token, 当前帧按相机, [[每个历史位置、每路相机的目标帧]], [[目标时间 ns]])]，
    rejected = 每个被拒锚点的原因与证据；按锚点时间排序。"""
    offsets = _TIME_HISTORY_S[shape]
    by_stream: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in frames:
        by_stream[str(r["stream_id"])].append(r)
    for rows in by_stream.values():
        rows.sort(key=lambda r: int(r["frame_seq_id"]))
    by_token: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in frames:
        if r.get("sample_token"):
            by_token[str(r["sample_token"])][str(r["camera_id"])] = r
    accepted, rejected = [], []
    for token, by_camera in sorted(by_token.items(), key=lambda kv: min(int(r["timestamp_ns"]) for r in kv[1].values())):
        missing = [cam for cam in cam_list if cam not in by_camera]
        if missing:
            rejected.append({"sample_token": token, "reason": "missing_camera", "cameras": missing})
            continue
        grid: list[list[dict[str, Any]]] = []
        wants: list[list[int]] = []
        why = None
        for h, off in enumerate(offsets):
            row_targets, row_wants = [], []
            for cam in cam_list:
                anchor = by_camera[cam]
                want = int(anchor["timestamp_ns"]) - round(off * 1_000_000_000)
                not_later = [f for f in by_stream[str(anchor["stream_id"])]
                             if int(f["frame_seq_id"]) <= int(anchor["frame_seq_id"])]
                best = min(not_later, key=lambda f: (abs(int(f["timestamp_ns"]) - want), -int(f["frame_seq_id"])))
                dev = int(best["timestamp_ns"]) - want
                if abs(dev) > TIME_HISTORY_TOL_NS:
                    why = {"sample_token": token, "reason": "no_frame_within_tolerance", "history_index": h,
                           "camera_id": cam, "want_ns": want, "nearest_ns": int(best["timestamp_ns"]),
                           "nearest_frame_seq_id": int(best["frame_seq_id"]), "deviation_ms": dev / 1e6}
                    break
                row_targets.append(best)
                row_wants.append(want)
            if why:
                break
            grid.append(row_targets)
            wants.append(row_wants)
        if why is None:
            for c, cam in enumerate(cam_list):
                seqs = [int(grid[h][c]["frame_seq_id"]) for h in range(len(offsets))]
                if len(set(seqs)) != len(seqs):   # 两个历史位置落到同一帧：不复用当前帧冒充历史
                    why = {"sample_token": token, "reason": "duplicate_frame", "camera_id": cam, "frame_seq_ids": seqs}
                    break
        if why is None:
            accepted.append((token, by_camera, grid, wants))
        else:
            rejected.append(why)
    return {"accepted": accepted, "rejected": rejected, "requested": len(by_token)}


def _time_history_requests(frames: list[dict[str, Any]], shape: str, cam_list: list[str], *,
                           batch_limit: int | None, batch_stride: int) -> list[dict[str, Any]]:
    import random
    cands = _time_history_plan(frames, shape, cam_list)["accepted"]
    batches = []
    for cand, (token, _, grid, _wants) in enumerate(cands, 1):
        if (cand - 1) % batch_stride:
            continue
        batch_id = f"{shape}-{cand - 1:06d}"
        rows, slot = [], 0
        for history_index, targets in enumerate(grid):
            for camera, target in zip(cam_list, targets):
                rows.append({"batch_id": batch_id, "slot": slot, "shape": shape, "requested_sample_token": token,
                             "history_index": history_index, "camera_id": camera,
                             "target_stream_id": target["stream_id"], "target_frame_seq_id": int(target["frame_seq_id"])})
                slot += 1
        batches.append(rows)
    random.Random(TIME_SHAPE_SEED).shuffle(batches)          # 随机 clip 访问；固定种子，可复现
    if batch_limit is not None:
        batches = batches[:batch_limit]
    return [r for rows in batches for r in rows]


def request_time_offsets(frames_uri: str | Path, requests: Iterable[Mapping[str, Any]],
                         targets_path: str | Path | None = None) -> dict[str, Any] | None:
    """按时间取帧的形状：锚点数（请求 / 接受 / 拒绝及原因）、逐历史位置的实际偏移汇总；其他形状返回 None。

    targets_path 给出时逐目标写 JSONL：当前帧时间、目标时间、实际帧时间与偏差（实际 − 目标，ms）。
    """
    reqs = list(requests)
    shapes = {str(r["shape"]) for r in reqs}
    if not shapes or not shapes <= set(_TIME_HISTORY_S):
        return None
    import lance
    shape = sorted(shapes)[0]
    frames = lance.dataset(str(frames_uri)).to_table().to_pylist()
    plan = _time_history_plan(frames, shape, camera_order(str(r["camera_id"]) for r in frames))
    ts = {(str(r["stream_id"]), int(r["frame_seq_id"])): int(r["timestamp_ns"]) for r in frames}
    current = {(r["batch_id"], r["camera_id"]): ts[(str(r["target_stream_id"]), int(r["target_frame_seq_id"]))]
               for r in reqs if int(r["history_index"]) == 0}
    offsets = _TIME_HISTORY_S[shape]
    by_h: dict[int, list[float]] = defaultdict(list)
    dev_h: dict[int, list[float]] = defaultdict(list)
    records = []
    for r in reqs:
        h = int(r["history_index"])
        t = ts[(str(r["target_stream_id"]), int(r["target_frame_seq_id"]))]
        t0 = current[(r["batch_id"], r["camera_id"])]
        want = t0 - round(offsets[h] * 1_000_000_000)
        by_h[h].append((t0 - t) / 1e6)
        dev_h[h].append((t - want) / 1e6)
        records.append({"batch_id": r["batch_id"], "slot": int(r["slot"]), "history_index": h,
                        "camera_id": r["camera_id"], "stream_id": r["target_stream_id"],
                        "frame_seq_id": int(r["target_frame_seq_id"]), "current_ns": t0, "want_ns": want,
                        "actual_ns": t, "deviation_ms": (t - want) / 1e6})
    if targets_path is not None:
        Path(targets_path).write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in records), encoding="utf-8")
    reasons: dict[str, int] = defaultdict(int)
    for x in plan["rejected"]:
        reasons[x["reason"]] += 1

    def stats(v: list[float]) -> dict[str, Any]:
        return {"min": min(v), "max": max(v), "mean": round(sum(v) / len(v), 3), "n": len(v)}
    return {"shape": shape, "requested_offsets_ms": [o * 1000 for o in offsets],
            "tolerance_ms": TIME_HISTORY_TOL_NS / 1e6, "seed": TIME_SHAPE_SEED,
            "selection": "同一路流中不晚于当前帧的帧里，与目标时间绝对差最小者；可早于或晚于目标时间",
            "anchors": {"requested": plan["requested"], "accepted": len(plan["accepted"]),
                        "rejected": len(plan["rejected"]), "rejected_by_reason": dict(sorted(reasons.items())),
                        "rejected_examples": plan["rejected"][:20],
                        "emitted_batches": len({r["batch_id"] for r in reqs})},
            "actual_offsets_ms": {str(h): stats(v) for h, v in sorted(by_h.items())},
            "deviation_ms": {str(h): stats(v) for h, v in sorted(dev_h.items())},
            "targets_file": None if targets_path is None else str(targets_path)}


def token_coverage(requests: Iterable[Mapping[str, Any]], sample_tokens: Iterable[str]) -> dict[str, Any]:
    """外部 token 清单落进请求清单的情况：未进清单的 token 逐个列出（不静默丢）。"""
    wanted = sorted({str(t) for t in sample_tokens})
    got = {str(r["requested_sample_token"]) for r in requests}
    dropped = [t for t in wanted if t not in got]
    return {"n_tokens": len(wanted), "n_batches": len(got & set(wanted)), "dropped": dropped,
            "dropped_reason": "无完整 2 帧历史或缺相机关键帧"}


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
    """物化 F/G 计划，返回有序 resolved targets、唯一 GOP、连续 read ranges（计时外的诊断/路径 E 用）。"""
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
        decoder.thread_type = "FRAME"   # 与引擎的 LANCE_FFMPEG_DECODER_THREADS 同为帧级线程；AUTO 会叠加 SLICE
    frames: list[Any] = []
    for packet in decoder.parse(raw):
        frames.extend(decoder.decode(packet))
    for packet in decoder.parse(None):
        frames.extend(decoder.decode(packet))
    frames.extend(decoder.decode(None))
    return frames


def _item(target: Mapping[str, Any], code: str | None, frame: Any = None,
          pixel_format: str = DEFAULT_PIXEL_FORMAT) -> dict[str, Any]:
    """UDF 输出的一个目标；成功时带 pixel_format 紧排像素字节（字段名沿用 rgb），失败时只带失败码。"""
    ok = code is None
    return {"batch_id": target["batch_id"], "slot": int(target["slot"]), "shape": target["shape"],
            "requested_sample_token": target["requested_sample_token"], "history_index": int(target["history_index"]),
            "camera_id": target["camera_id"], "stream_id": target.get("resolved_stream_id"),
            "frame_seq_id": target.get("resolved_frame_seq_id"), "gop_id": target.get("resolved_gop_id"),
            "width": int(frame.width) if ok else target.get("resolved_width"),
            "height": int(frame.height) if ok else target.get("resolved_height"),
            "status": "ok" if ok else "failed", "failure_code": code,
            "rgb": frame_pixels(frame, pixel_format) if ok else None}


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
        def __init__(self, uri: str, threads: int, pixel_format: str):
            self.reader, self.threads, self.pixel_format = _BlobReader(uri), threads, pixel_format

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
                    item = _item(t, None, frames[int(t["resolved_frame_offset"])], self.pixel_format)
                except Exception:  # 单目标失败可观测，不炸整批
                    item = _item(t, "decode_error")
                out.append({"item": item, "read_calls": calls, "encoded_bytes": nbytes, "decoded_frames": nframes,
                            "worker_pid": pid})
            return out

    return B1Decoder(str(blob_uri), cfg.decode_threads, cfg.pixel_format)


def _make_b2(cfg: ExecConfig, blob_uri: str | Path):
    """B2 解码 UDF：一行 = 一个 (batch_id, stream_id) 组；组内每个唯一 GOP 解一次，相邻 GOP 一次读取。

    读取覆盖整个 GOP（与引擎的读取计划同一字节区间），解码只到组内该 GOP 最后一个被请求的帧为止：
    整组解完会多解尾部用不到的 P 帧（mini s10 r1 实测比 B1 多解 65% 帧）。
    """
    import daft
    from daft import DataType as T
    out_t = T.struct({"items": T.list(_item_dtype()), "read_calls": T.int64(), "encoded_bytes": T.int64(),
                      "decoded_gops": T.int64(), "decoded_frames": T.int64(), "worker_pid": T.int64()})

    @daft.cls(**_cls_kwargs(cfg))
    class B2Decoder:
        def __init__(self, uri: str, threads: int, pixel_format: str):
            self.reader, self.threads, self.pixel_format = _BlobReader(uri), threads, pixel_format

        @daft.method.batch(return_dtype=out_t, batch_size=cfg.udf_batch_size)
        def __call__(self, stream_id, targets, ranges, gops):
            out, pid = [], os.getpid()
            for sid, tl, rl, gl in zip(stream_id.to_pylist(), targets.to_pylist(), ranges.to_pylist(), gops.to_pylist()):
                decoded: dict[int, list[Any]] = {}
                calls = nbytes = nframes = 0
                need_end: dict[int, int] = {}   # gop_id → 组内最后一个目标帧的字节终点
                for t in tl:
                    if t["status"] == "ok":
                        gid = int(t["resolved_gop_id"])
                        end = int(t["resolved_stream_offset"]) + int(t["resolved_stream_size"])
                        need_end[gid] = max(need_end.get(gid, 0), end)
                for rng in sorted(rl or [], key=lambda r: int(r["read_start"])):
                    rs, re_ = int(rng["read_start"]), int(rng["read_end"])
                    try:
                        raw = self.reader.read(str(sid), rs, re_)
                    except Exception:
                        continue
                    calls, nbytes = calls + 1, nbytes + len(raw)
                    for g in gl or []:
                        gs, ge = int(g["gop_start_offset"]), int(g["gop_end_offset"])
                        if rs <= gs < re_ and int(g["gop_id"]) in need_end:
                            stop = min(ge, need_end[int(g["gop_id"])])
                            try:
                                decoded[int(g["gop_id"])] = _decode_hevc(raw[gs - rs:stop - rs], self.threads)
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
                    items.append(_item(t, None, frames[offset], self.pixel_format)
                                 if frames is not None and offset < len(frames) else _item(t, "decode_error"))
                out.append({"items": items, "read_calls": calls, "encoded_bytes": nbytes,
                            "decoded_gops": len(decoded), "decoded_frames": nframes, "worker_pid": pid})
            return out

    return B2Decoder(str(blob_uri), cfg.decode_threads, cfg.pixel_format)


def _target_struct():
    import daft.functions as F
    from daft import col
    return F.to_struct(*[col(name) for name in TARGET_FIELDS])


def _b1_query(frames_uri: str | Path, blob_uri: str | Path, requests: list[dict[str, Any]], cfg: ExecConfig):
    df = _stage("ad_video_frame_lookup_join", _resolved_df)(frames_uri, requests)
    if cfg.runner == "ray" and cfg.partitions > 1:
        df = df.into_partitions(cfg.partitions)
    return df.select(_stage("ad_video_pyav_b1_decode", _make_b1)(cfg, blob_uri)(_target_struct()).alias("out"))


def _b2_query(frames_uri: str | Path, blob_uri: str | Path, requests: list[dict[str, Any]], cfg: ExecConfig):
    """B2 的一行 = (batch_id, stream_id)：目标、唯一 GOP、合并区间都在同一行，分区不会拆散 GOP 复用。"""
    import daft.functions as F
    from daft import col
    joined = _stage("ad_video_frame_lookup_join", _resolved_df)(frames_uri, requests)
    gops, ranges = _stage("ad_video_gop_deduplicate", _gop_plan)(joined)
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
    dec = _stage("ad_video_pyav_b2_decode", _make_b2)(cfg, blob_uri)
    return groups.select("batch_id", "group_stream", "ranges",
                         dec(col("group_stream"), col("targets"), col("ranges"), col("gops")).alias("out"))


def _make_seq(cfg: ExecConfig, blob_uri: str | Path):
    """SEQ 解码 UDF（无帧索引对照）：一行 = (batch_id, stream_id)；不用 GOP 偏移，从流起点读到组内最后一个
    目标帧的终点，顺序解码后按帧序号取目标。回答"入湖建的 GOP 索引让按需解码省了多少"，不代表业界实现。"""
    import daft
    from daft import DataType as T
    out_t = T.struct({"items": T.list(_item_dtype()), "read_calls": T.int64(), "encoded_bytes": T.int64(),
                      "decoded_frames": T.int64(), "worker_pid": T.int64()})

    @daft.cls(**_cls_kwargs(cfg))
    class SeqDecoder:
        def __init__(self, uri: str, threads: int, pixel_format: str):
            self.reader, self.threads, self.pixel_format = _BlobReader(uri), threads, pixel_format

        @daft.method.batch(return_dtype=out_t, batch_size=cfg.udf_batch_size)
        def __call__(self, stream_id, targets):
            out, pid = [], os.getpid()
            for sid, tl in zip(stream_id.to_pylist(), targets.to_pylist()):
                ok = [t for t in tl if t["status"] == "ok"]
                frames: list[Any] | None = None
                calls = nbytes = 0
                if ok:
                    end = max(int(t["resolved_stream_offset"]) + int(t["resolved_stream_size"]) for t in ok)
                    try:
                        raw = self.reader.read(str(sid), 0, end)
                        calls, nbytes = 1, len(raw)
                        frames = _decode_hevc(raw, self.threads)
                    except Exception:  # 整组读/解失败：组内目标逐个记 decode_error，不炸整批
                        frames = None
                items = []
                for t in tl:
                    if t["status"] != "ok":
                        items.append(_item(t, str(t["failure_code"])))
                        continue
                    seq = int(t["resolved_frame_seq_id"])
                    items.append(_item(t, None, frames[seq], self.pixel_format)
                                 if frames is not None and seq < len(frames) else _item(t, "decode_error"))
                out.append({"items": items, "read_calls": calls, "encoded_bytes": nbytes,
                            "decoded_frames": len(frames or []), "worker_pid": pid})
            return out

    return SeqDecoder(str(blob_uri), cfg.decode_threads, cfg.pixel_format)


def _seq_query(frames_uri: str | Path, blob_uri: str | Path, requests: list[dict[str, Any]], cfg: ExecConfig):
    """SEQ 的一行 = (batch_id, stream_id)，只做 F 的 join，不做 G 的 GOP 规划。"""
    import daft.functions as F
    from daft import col
    groups = _stage("ad_video_frame_lookup_join", _resolved_df)(frames_uri, requests) \
        .with_column("group_stream", F.coalesce(col("resolved_stream_id"), col("target_stream_id"))) \
        .groupby("batch_id", "group_stream").agg(_target_struct().list_agg().alias("targets"))
    if cfg.runner == "ray" and cfg.partitions > 1:
        groups = groups.into_partitions(cfg.partitions)
    return groups.select("batch_id", "group_stream", _stage("ad_video_pyav_seq_decode", _make_seq)(cfg, blob_uri)(col("group_stream"), col("targets")).alias("out"))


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
    envs: set[str] = set()
    for chunk in tbl.column("out").chunks:
        out = _struct_columns(chunk)
        for name, arr in out.items():
            if name == "worker_pid":
                pids.update(x for x in arr.to_pylist() if x is not None)
            elif name == "decoder_threads_env":
                envs.update(x for x in arr.to_pylist() if x is not None)
            elif name not in ("item", "items"):
                stats[name] += int(pc.sum(arr).as_py() or 0)
        items = pc.list_flatten(out["items"]) if nested else out["item"]
        fields = _struct_columns(items)
        cols = {name: fields[name].to_pylist() for name in ITEM_FIELDS}
        meta.extend({name: cols[name][i] for name in ITEM_FIELDS} for i in range(len(items)))
        views.extend(_binary_views(fields["rgb"]))
    stats["worker_pids"] = sorted(pids)
    if envs:
        stats["decoder_threads_env"] = sorted(envs)
    return meta, views, dict(stats)


def assemble_tensors(requests: list[dict[str, Any]], meta: list[dict[str, Any]],
                     views: list[memoryview | None],
                     pixel_format: str = DEFAULT_PIXEL_FORMAT) -> dict[str, dict[str, Any]]:
    """按请求顺序把每批目标拷进一块连续内存；矩形批 reshape 成 [history, camera, H, W(, 3)]。"""
    import numpy as np
    spec = pixel_spec(pixel_format)
    px = spec["pixel_shape"]
    index = {(m["batch_id"], int(m["slot"])): (m, v) for m, v in zip(meta, views)}
    by_batch: dict[str, list[dict[str, Any]]] = {}
    for r in requests:
        by_batch.setdefault(r["batch_id"], []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for batch_id, reqs in by_batch.items():
        sizes = {(int(m["height"]), int(m["width"])) for m, _ in (index.get((batch_id, int(r["slot"])), (None, None))
                                                               for r in reqs) if m is not None and m["status"] == "ok"}
        if len(sizes) > 1:
            raise ValueError(f"batch {batch_id} 混合分辨率 {sorted(sizes)}，不能直接组成一个张量（缩放规则待 AD Q3）")
        h, w = sizes.pop() if sizes else (0, 0)
        flat = np.empty((len(reqs), h, w, *px), dtype=spec["dtype"])
        valid = np.zeros(len(reqs), dtype=bool)
        for i, r in enumerate(reqs):
            m, v = index.get((batch_id, int(r["slot"])), (None, None))
            if m is not None and m["status"] == "ok" and v is not None:
                flat[i] = pixel_array(v, h, w, pixel_format)
                valid[i] = True
            else:
                flat[i] = 0
        hist = sorted({int(r["history_index"]) for r in reqs})
        cams = camera_order(r["camera_id"] for r in reqs)
        rect = len(reqs) == len(hist) * len(cams) and all(
            int(r["slot"]) == i and i == hist.index(int(r["history_index"])) * len(cams) + cams.index(r["camera_id"])
            for i, r in enumerate(reqs))
        if rect:
            tensor, mask, layout = flat.reshape(len(hist), len(cams), h, w, *px), valid.reshape(len(hist), len(cams)), \
                f"history,camera,{spec['layout_suffix']}"
        else:
            tensor, mask, layout = flat, valid, f"slot,{spec['layout_suffix']}"
        out[batch_id] = {"tensor": tensor, "valid": mask, "flat": flat, "layout": layout, "cameras": cams,
                         "history": hist}
    return out


_TENSOR_META_FIELDS = ITEM_FIELDS + ("rgb_sha256",)


def _rect_layout(items: list[Mapping[str, Any]]) -> tuple[bool, list[int], list[str]]:
    """按 slot 排好的目标是否构成 [history, camera] 矩形（与 assemble_tensors 同一规则）。"""
    hist = sorted({int(r["history_index"]) for r in items})
    cams = camera_order(r["camera_id"] for r in items)
    rect = len(items) == len(hist) * len(cams) and all(
        int(r["slot"]) == i and i == hist.index(int(r["history_index"])) * len(cams) + cams.index(r["camera_id"])
        for i, r in enumerate(items))
    return rect, hist, cams


def assemble_resized(items: list[Mapping[str, Any]], width: int, height: int, resizer: Any = None,
                     pixel_format: str = DEFAULT_PIXEL_FORMAT) -> dict[str, Any]:
    """一个 batch 的解码结果 → 公共缩放后的张量（worker 内调用，driver 不再组装）。

    items 按 slot 排序；失败目标位置填 0 并在 valid 里标 False。返回 C 连续张量与逐目标 sha（缩放后像素）。
    rgb24 为 uint8 [.., H, W, 3]；gray12le 为小端 uint16 [.., H, W]。
    """
    import numpy as np
    from runner.ad_video_common import resize_pixels
    spec = pixel_spec(pixel_format)
    resize = resizer if resizer is not None else (lambda a, w, h: resize_pixels(a, w, h, pixel_format))
    items = sorted(items, key=lambda r: int(r["slot"]))
    flat = np.zeros((len(items), height, width, *spec["pixel_shape"]), dtype=spec["dtype"])
    valid = np.zeros(len(items), dtype=bool)
    meta = []
    seg = {"seg_resize_us": 0, "seg_sha_us": 0, "conversions_resize": 0}
    for i, it in enumerate(items):
        sha = None
        if it["status"] == "ok" and it.get("rgb") is not None:
            src = pixel_array(it["rgb"], it["height"], it["width"], pixel_format)
            t0 = time.perf_counter_ns()
            flat[i] = resize(src, width, height)
            t1 = time.perf_counter_ns()
            valid[i] = True
            seg["seg_resize_us"] += (t1 - t0) // 1000
            seg["conversions_resize"] += 1
            if pixel_format == DEFAULT_PIXEL_FORMAT:
                # rgb24 线沿用既有行为（worker 内逐目标 sha）；结果行的 sha 在停表后由 driver 从交付张量重算，
                # 新测试线不在计时窗口里做比对用的 sha
                sha = hashlib.sha256(flat[i]).hexdigest()
                seg["seg_sha_us"] += (time.perf_counter_ns() - t1) // 1000
        meta.append({**{k: it.get(k) for k in ITEM_FIELDS}, "rgb_sha256": sha})
    rect, hist, cams = _rect_layout(items)
    if rect:
        tensor = flat.reshape(len(hist), len(cams), height, width, *spec["pixel_shape"])
        layout = f"history,camera,{spec['layout_suffix']}"
    else:
        tensor, layout = flat, f"slot,{spec['layout_suffix']}"
    return {"tensor": tensor, "valid": valid, "meta": meta, "layout": layout, "cameras": cams, "history": hist,
            "seg": seg}


def _make_tensor_stage(cfg: ExecConfig):
    """worker 内公共缩放 + 张量组装 UDF：一行 = 一个 batch 的全部解码输出（各路线 UDF 的 out 结构体列表）。"""
    import daft
    from daft import DataType as T
    from runner.ad_video_common import parse_tensor_size
    width, height = parse_tensor_size(cfg.worker_tensor_size)
    meta_t = T.struct({"batch_id": T.string(), "slot": T.int64(), "shape": T.string(),
                       "requested_sample_token": T.string(), "history_index": T.int64(), "camera_id": T.string(),
                       "stream_id": T.string(), "frame_seq_id": T.int64(), "gop_id": T.int64(), "width": T.int64(),
                       "height": T.int64(), "status": T.string(), "failure_code": T.string(),
                       "rgb_sha256": T.string()})
    out_t = T.struct({"tensor": T.binary(), "tensor_shape": T.list(T.int64()), "dtype": T.string(),
                      "layout": T.string(), "valid": T.list(T.bool()), "meta": T.list(meta_t),
                      "decode_stats": T.string(), "tensor_worker_pid": T.int64()})

    @daft.cls(**_cls_kwargs(cfg))
    class TensorAssembler:
        def __init__(self, w: int, h: int, pixel_format: str):
            from runner.ad_video_common import SharedResizer
            self.w, self.h, self.pixel_format = w, h, pixel_format
            self.resizer = SharedResizer(pixel_format)      # 复用 swscale 上下文（threads=1）；不缓存帧或结果

        @daft.method.batch(return_dtype=out_t, batch_size=cfg.udf_batch_size)
        def __call__(self, outs):
            res, pid = [], os.getpid()
            for ol in outs.to_pylist():
                items: list[dict[str, Any]] = []
                stats: dict[str, Any] = defaultdict(int)
                pids, envs = set(), set()
                for o in ol or []:
                    items.extend(o["items"] if "items" in o else [o["item"]])
                    for k, v in o.items():
                        if k in ("item", "items"):
                            continue
                        if k == "worker_pid":
                            pids.add(v)
                        elif k == "decoder_threads_env":
                            envs.add(v)
                        elif v is not None:
                            stats[k] += int(v)
                stats["worker_pids"] = sorted(x for x in pids if x is not None)
                if envs - {None}:
                    stats["decoder_threads_env"] = sorted(envs - {None})
                t0 = time.perf_counter_ns()
                a = assemble_resized(items, self.w, self.h, self.resizer, self.pixel_format)
                t1 = time.perf_counter_ns()
                payload = a["tensor"].tobytes()
                t2 = time.perf_counter_ns()
                for k, v in a["seg"].items():
                    stats[k] += int(v)
                # 组装 = 张量分配 + 逐目标缩放写入（不含缩放本身）；序列化 = 整块拷成 Arrow binary
                stats["seg_tensor_assemble_us"] += max(0, (t1 - t0) // 1000 - a["seg"]["seg_resize_us"]
                                                       - a["seg"]["seg_sha_us"])
                stats["seg_serialize_us"] += (t2 - t1) // 1000
                res.append({"tensor": payload, "tensor_shape": list(a["tensor"].shape),
                            "dtype": str(a["tensor"].dtype), "layout": a["layout"], "valid": a["valid"].tolist(),
                            "meta": a["meta"], "decode_stats": json.dumps(stats), "tensor_worker_pid": pid})
            return res

    return TensorAssembler(width, height, cfg.pixel_format)


def _run_worker_tensor_window(path: str, df, nested: bool, requests: list[dict[str, Any]], cfg: ExecConfig) -> dict[str, Any]:
    """解码查询 → 按 batch 聚合 → worker 内缩放与组装 → 整块张量返回 driver（零拷贝视图，不再拷贝像素）。"""
    import numpy as np
    from daft import col
    import pyarrow as pa
    key = col("out")["items"].get(0)["batch_id"] if nested else col("out")["item"]["batch_id"]
    aggs = [col("out").list_agg().alias("outs")]
    if path == "b2":   # 停表后对账用的读取计划随 batch 一起带回（不进张量 UDF）
        aggs += [col("group_stream").list_agg().alias("group_streams"), col("ranges").list_agg().alias("ranges_l")]
    g = df.with_column("tensor_batch_id", key).groupby("tensor_batch_id").agg(*aggs)
    if cfg.runner == "ray" and cfg.partitions > 1:
        g = g.into_partitions(cfg.partitions)
    keep = [col("tensor_batch_id")] + ([col("group_streams"), col("ranges_l")] if path == "b2" else [])
    t0 = time.perf_counter()
    tbl = g.select(*keep, _stage("ad_video_worker_tensor_assemble", _make_tensor_stage)(cfg)(col("outs")).alias("t")).to_arrow()
    t1 = time.perf_counter()
    cols = _struct_columns(tbl.column("t").combine_chunks())
    views = _binary_views(cols["tensor"])
    shapes, layouts = cols["tensor_shape"].to_pylist(), cols["layout"].to_pylist()
    valids, metas = cols["valid"].to_pylist(), cols["meta"].to_pylist()
    tensors: dict[str, dict[str, Any]] = {}
    meta: list[dict[str, Any]] = []
    stats: dict[str, Any] = defaultdict(int)
    pids, tpids, envs = set(), set(), set()
    spec = pixel_spec(cfg.pixel_format)
    px = spec["pixel_shape"]
    for i, bid in enumerate(tbl.column("tensor_batch_id").to_pylist()):
        arr = np.frombuffer(views[i], dtype=spec["dtype"]).reshape(shapes[i])    # CPU 张量：Arrow 缓冲区上的只读视图
        h, w = shapes[i][-2 - len(px)], shapes[i][-1 - len(px)]
        m = metas[i]
        hist = sorted({int(x["history_index"]) for x in m})
        tensors[bid] = {"tensor": arr, "valid": np.asarray(valids[i], dtype=bool).reshape(arr.shape[:-2 - len(px)]),
                        "flat": arr.reshape(-1, h, w, *px), "layout": layouts[i],
                        "cameras": camera_order(x["camera_id"] for x in m), "history": hist}
        meta.extend(m)
        st = json.loads(cols["decode_stats"][i].as_py())
        pids.update(st.pop("worker_pids", []))
        envs.update(st.pop("decoder_threads_env", []))
        for k, v in st.items():
            stats[k] += int(v)
        tpids.add(cols["tensor_worker_pid"][i].as_py())
    t2 = time.perf_counter()
    stats = dict(stats)
    stats["worker_pids"] = sorted(pids)
    stats["tensor_worker_pids"] = sorted(tpids)
    if envs:
        stats["decoder_threads_env"] = sorted(envs)
    plan = None
    if path == "b2":
        bids = tbl.column("tensor_batch_id").to_pylist()
        gs, rl = tbl.column("group_streams").to_pylist(), tbl.column("ranges_l").to_pylist()
        plan = pa.table({"batch_id": [b for b, g_ in zip(bids, gs) for _ in g_],
                         "group_stream": [s for g_ in gs for s in g_], "ranges": [r for r_ in rl for r in r_]})
        stats["groups"] = plan.num_rows
    return {"tensors": tensors, "meta": meta, "stats": stats, "_arrow": plan, "worker_tensor": True,
            "phase_s": {"daft_query_incl_worker_postprocess_s": t1 - t0, "driver_arrow_view_s": t2 - t1}}


def _run_window(path: str, frames_uri: str | Path, blob_uri: str | Path, requests: list[dict[str, Any]],
                cfg: ExecConfig, media: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """一个计时窗口：F/G/H 的 Daft 查询 + I 张量物化。调用方在进入前后掐表。

    phase_s 拆开两段：daft_fgh_s = Daft 查询物化成 Arrow（F/G/H，含 UDF）；i_assemble_s = driver 上的
    Python/NumPy 取出 UDF 结果并拷进张量（I）。两段之和约等于窗口墙钟，I 不归因给 Daft 原生。
    """
    if path not in _TENSOR_QUERIES:
        raise ValueError(f"路径 {path!r} 不走张量窗口")
    query, nested = _TENSOR_QUERIES[path]
    if cfg.worker_tensor_size is not None:
        df = query(frames_uri, blob_uri, requests, cfg, media) if path == "e" else query(frames_uri, blob_uri, requests, cfg)
        return _run_worker_tensor_window(path, df, nested, requests, cfg)
    t0 = time.perf_counter()
    tbl = (query(frames_uri, blob_uri, requests, cfg, media) if path == "e"
           else query(frames_uri, blob_uri, requests, cfg)).to_arrow()
    t1 = time.perf_counter()
    meta, views, stats = _collect_items(tbl, nested=nested)
    tensors = _stage("ad_video_tensor_assemble", assemble_tensors)(requests, meta, views, cfg.pixel_format)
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _public_remote_url(value: str) -> str:
    """构建记录不比较 HTTPS remote 的本地用户名或 token。"""
    return re.sub(r"^(https?://)[^/@]+@", r"\1", value)


def _media_abi_version(fork_root: Path) -> str | None:
    source = fork_root / "rust" / "lance-media-abi" / "src" / "lib.rs"
    try:
        raw = source.read_text(encoding="utf-8")
    except OSError:
        return None
    epoch = re.search(r"pub const ABI_EPOCH: u32 = (\d+);", raw)
    lance = re.search(r"pub const LANCE_MAIN_ABI_VERSION: u32 = (\d+);", raw)
    if not epoch or not lance:
        return None
    return f"epoch={epoch.group(1)};lance_main={lance.group(1)}"


def _neon_function_count(engine: Path) -> int | None:
    for tool, args in (("objdump", ("-t",)), ("nm", ("-a",))):
        executable = shutil.which(tool)
        if executable is None:
            continue
        probe = subprocess.run([executable, *args, str(engine)], text=True, capture_output=True, check=False)
        if probe.returncode == 0:
            return len(re.findall(r"ff_[a-z0-9_]*(?:neon|sve2?)[a-z0-9_]*", probe.stdout, re.IGNORECASE))
    return None


def _git_or_none(root: Path, *args: str) -> str | None:
    probe = subprocess.run(["git", "-C", str(root), *args], text=True, capture_output=True, check=False)
    return (probe.stdout.strip() or None) if probe.returncode == 0 else None


def verify_media_build_stamp(record: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, Any] | None:
    """构建戳（build_media_engine_fork.sh 产出）只作来源记录：没有戳返回 None；有戳时附上与当前扩展、
    引擎 .so、fork 提交的差异（"_mismatch"），不拒绝运行。"""
    path = record.get("build_stamp_path")
    if not path:
        return None
    try:
        stamp = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"_unreadable": f"{path}: {exc}"}
    expected = {"source_rev": actual.get("fork_commit"), "dirty": False,
                "python_extension_sha256": actual["python_extension_sha256"], "engine_sha256": actual["engine_sha256"]}
    mismatch = {key: {"stamp": stamp.get(key), "actual": expected[key]}
                for key in MEDIA_BUILD_STAMP_KEYS if stamp.get(key) != expected[key]}
    return {**stamp, "_mismatch": mismatch or None}


def media_engine_generation(fork_root: str | Path, commit: str, pixel_format: str = DEFAULT_PIXEL_FORMAT) -> str:
    """current = 提交号精确等于该输出格式认定的引擎提交（media_engine_commit_for）；其余提交（含后代）一律 legacy。"""
    probe = subprocess.run(["git", "-C", str(fork_root), "rev-parse", "--verify", f"{commit}^{{commit}}"],
                           text=True, capture_output=True, check=False)
    if probe.returncode != 0:
        raise MediaEnginePreflightError(f"fork 仓库中解析不到提交 {commit}：{probe.stderr.strip()}")
    return "current" if probe.stdout.strip() == media_engine_commit_for(pixel_format) else "legacy"


def check_media_decoder_threads(decoder_threads: int, generation: str, env_value: str | None) -> str | None:
    """B 与 E 的线程档必须同时设置：1 = 两边默认（E 不设变量），>1 = E 设同值并绑定帧级线程。"""
    expected = None if int(decoder_threads) == 1 else str(int(decoder_threads))
    if expected is not None and generation != "current":
        raise MediaEnginePreflightError(f"{generation} 引擎没有 {MEDIA_DECODER_THREADS_ENV}，只能跑默认档 decode_threads=1")
    if env_value != expected:
        raise MediaEnginePreflightError(
            f"线程档不对等：decode_threads={decoder_threads} 要求 {MEDIA_DECODER_THREADS_ENV}="
            f"{'未设置' if expected is None else expected}，实际 {'未设置' if env_value is None else env_value}")
    return expected


def check_media_output_format(pixel_format: str, env_value: str | None) -> str | None:
    """E 的输出格式须与本次入湖决定的格式一致：rgb24 不设变量（或设 rgb24），gray12le 必须显式设置。"""
    pixel_spec(pixel_format)
    ok = env_value == pixel_format or (pixel_format == DEFAULT_PIXEL_FORMAT and env_value is None)
    if not ok:
        raise MediaEnginePreflightError(
            f"输出格式不对等：入湖要求 {pixel_format}，{MEDIA_OUTPUT_PIXEL_FORMAT_ENV}="
            f"{'未设置' if env_value is None else env_value}")
    return env_value


def media_engine_preflight(media_uri: str | Path | None, engine_path: str | Path | None,
                           build_record: str | Path | None = None, *, decoder_threads: int = 1,
                           allow_legacy: bool = False, pixel_format: str = DEFAULT_PIXEL_FORMAT) -> dict[str, Any]:
    """路径 E 的 fail-closed 检查。入湖产出的通用 blob 表不是 media-reference 表，不能偷换。"""
    import lance
    method = getattr(lance.LanceDataset, "read_frames_batch", None)
    if method is None:
        raise MediaEnginePreflightError(
            f"当前 Lance 没有 read_frames_batch；需 the configured media-engine build@{MEDIA_ENGINE_CURRENT_COMMIT[:8]}")
    if media_uri is None or engine_path is None:
        raise MediaEnginePreflightError("路径 E 需要 --media-uri（media-reference 表）和 --media-engine-path")
    p = Path(engine_path)
    if not p.is_file():
        raise MediaEnginePreflightError(f"路径 E 媒体引擎动态库不存在：{p}")
    ds = lance.dataset(str(media_uri))
    columns = set(ds.schema.names)
    if "_ads_media" not in columns or not {"_ads_row_kind", "_ads_media_id", "_ads_frame_seq_id",
                                            "stream_id", "frame_seq_id"} <= columns:
        raise MediaEnginePreflightError(
            "--media-uri 不是 ads_ffmpeg.import_table 生成的 media-reference 表；"
            "不能对普通 stream blob 调 read_frames_batch")
    if build_record is None:
        raise MediaEnginePreflightError("路径 E 需要 --media-build-record（扩展与引擎 .so 的 sha256）")
    record = json.loads(Path(build_record).read_text(encoding="utf-8"))
    # 扩展与引擎 .so 的 sha256 必须与构建记录一致（防止步骤之间换文件）；fork 提交、remote、ABI、NEON
    # 只在记录与本机两边都可得时比对，fork 目录不是 git 仓库或没有 rust 源码时记 null，不拒绝。
    missing = [key for key in ("python_extension_sha256", "engine_sha256") if record.get(key) in (None, "")]
    fork = Path(str(record.get("fork_root") or "."))
    try:
        ext = Path(importlib.import_module("lance.lance").__file__).resolve()
        actual_url = _git_or_none(fork, "remote", "get-url", "origin") if record.get("fork_root") else None
        actual = {
            "fork_url": _public_remote_url(actual_url) if actual_url else None,
            "fork_commit": _git_or_none(fork, "rev-parse", "HEAD") if record.get("fork_root") else None,
            "python_extension_path": str(ext),
            "python_extension_sha256": _sha256_file(ext),
            "engine_sha256": _sha256_file(p),
            "abi_version": _media_abi_version(fork) if record.get("fork_root") else None,
            "neon_functions": _neon_function_count(p),
        }
    except (OSError, ImportError) as exc:
        raise MediaEnginePreflightError(f"路径 E 无法复核构建记录：{exc}") from exc
    mismatch = {key: {"record": record.get(key), "actual": actual.get(key)} for key in actual
                if record.get(key) is not None and actual.get(key) is not None
                and str(record.get(key)) != str(actual.get(key))}
    if missing or mismatch:
        raise MediaEnginePreflightError(f"路径 E 构建记录不完整或与当前构建不符：missing={missing} mismatch={mismatch}")
    stamp = verify_media_build_stamp(record, actual)
    actual_commit = actual["fork_commit"]
    # 引擎代别只决定能否用 decode_threads>1（帧级线程变量）；提交不可得时记 unverified，按默认档运行
    generation = media_engine_generation(fork, actual_commit, pixel_format) if actual_commit else "unverified"
    threads_env = check_media_decoder_threads(decoder_threads, generation, os.environ.get(MEDIA_DECODER_THREADS_ENV))
    output_env = check_media_output_format(pixel_format, os.environ.get(MEDIA_OUTPUT_PIXEL_FORMAT_ENV))
    return {"available": True, "api_signature": str(inspect.signature(method)),
            "engine_path": str(p.resolve()), "engine_sha256": actual["engine_sha256"],
            "media_uri": str(media_uri), "media_version": int(ds.version), "build_record": record,
            "build_stamp": stamp, "media_engine_generation": generation,
            "decoder_threads_env": threads_env, "output_pixel_format_env": output_env,
            # B / FB：同一引擎源码只差 FFmpeg 源（构建戳记录；旧戳或没有戳即 None）
            "ffmpeg_variant": (stamp or {}).get("ffmpeg_variant"), "ffmpeg_source": (stamp or {}).get("ffmpeg_source")}


def _media_pixel_bytes(frame: Any, pixel_format: str = DEFAULT_PIXEL_FORMAT) -> bytes:
    """MediaFrame → 紧排 pixel_format 字节；E 返回其它像素格式时拒收，不能把 YUV/RGB 当灰度（或反之）交付。"""
    if str(frame.pixel_format).lower() != pixel_format or len(frame.planes) != 1:
        raise ValueError(f"E 返回 {frame.pixel_format!r}/{len(frame.planes)} plane，不是 {pixel_format}")
    plane = frame.planes[0]
    row_bytes = int(frame.width) * pixel_spec(pixel_format)["bytes_per_pixel"]
    rows, stride = int(plane.rows), int(plane.stride)
    if int(plane.width_bytes) != row_bytes or rows != int(frame.height):
        raise ValueError(f"E {pixel_format} plane 尺寸与 frame 宽高不一致")
    data = memoryview(plane.data)
    if stride == row_bytes:
        return bytes(data[:rows * row_bytes])
    return b"".join(bytes(data[i * stride:i * stride + row_bytes]) for i in range(rows))


def _item_from_rgb(target: Mapping[str, Any], width: int, height: int, rgb: bytes) -> dict[str, Any]:
    return {**_item(target, "decode_error"), "width": int(width), "height": int(height), "status": "ok",
            "failure_code": None, "rgb": rgb}


def _make_e(cfg: ExecConfig, media: Mapping[str, Any]):
    """E 解码 UDF：一行 = 一个 batch；整批目标按 media 分组，一次 read_frames_batch，由引擎自己去重/规划读取。

    与 B1/B2 同一计时窗口、同一张量交付；只能在导入 media fork Lance 扩展的环境里运行（preflight 已核构建戳）。
    每行回报 UDF 进程看到的线程变量，门禁据此确认 Ray worker 与 driver 的线程档一致。
    """
    import daft
    from daft import DataType as T
    out_t = T.struct({"items": T.list(_item_dtype()), "read_calls": T.int64(), "worker_pid": T.int64(),
                      "decoder_threads_env": T.string(),
                      # 分段（微秒，UDF 内各批之和）：定位分组 / 引擎调用（读取规划 + 读取 + 解码 + 目标帧转换，引擎内部
                      # 不再细分，需诊断导出）/ 取出像素；以及目标帧数与引擎交回的帧数
                      "seg_locate_group_us": T.int64(), "seg_engine_call_us": T.int64(),
                      "seg_pixel_unpack_us": T.int64(), "target_frames": T.int64(), "frames_returned": T.int64()})

    @daft.cls(**_cls_kwargs(cfg))
    class EngineDecoder:
        def __init__(self, uri: str, version: int, engine: str, pixel_format: str):
            import lance
            self.ds, self.engine, self.pixel_format = lance.dataset(uri, version=version), engine, pixel_format
            rows = self.ds.to_table(columns=["_ads_row_kind", "_ads_media_id", "_ads_frame_seq_id", "stream_id",
                                             "frame_seq_id"], with_row_id=True).to_pylist()
            self.media_ref = {r["_ads_media_id"]: r["_rowid"] for r in rows if r["_ads_row_kind"] == "media"}
            self.target_ref = {(r["stream_id"], int(r["frame_seq_id"])): (r["_ads_media_id"], int(r["_ads_frame_seq_id"]))
                               for r in rows if r["_ads_row_kind"] == "frame"}

        @daft.method.batch(return_dtype=out_t, batch_size=cfg.udf_batch_size)
        def __call__(self, targets):
            from lance.dataset import MediaFrame
            out, pid = [], os.getpid()
            env = os.environ.get(MEDIA_DECODER_THREADS_ENV, "")
            for tl in targets.to_pylist():
                t0 = time.perf_counter_ns()
                items: list[dict[str, Any] | None] = [None] * len(tl)
                groups: dict[str, list[tuple[int, int]]] = {}
                for i, t in enumerate(tl):
                    if t["status"] != "ok":
                        items[i] = _item(t, str(t["failure_code"]))
                        continue
                    ref = self.target_ref.get((str(t["resolved_stream_id"]), int(t["resolved_frame_seq_id"])))
                    if ref is None or ref[0] not in self.media_ref:
                        items[i] = _item(t, "frame_not_indexed")
                        continue
                    groups.setdefault(ref[0], []).append((i, ref[1]))
                calls = returned = 0
                t1 = t2 = time.perf_counter_ns()
                if groups:
                    order = list(groups)
                    batch = [(self.media_ref[m], [seq for _, seq in groups[m]]) for m in order]
                    t1 = time.perf_counter_ns()
                    reply = self.ds.read_frames_batch("_ads_media", batch, self.engine)
                    t2 = time.perf_counter_ns()
                    calls = 1
                    if len(reply) != len(order) or any(len(f) != len(groups[m]) for m, f in zip(order, reply)):
                        raise MediaEnginePreflightError("read_frames_batch 返回长度与请求的媒体组/目标数不符")
                    for m, frames in zip(order, reply):
                        for (i, _), frame in zip(groups[m], frames):
                            t = tl[i]
                            try:
                                if not isinstance(frame, MediaFrame):
                                    raise ValueError("非 MediaFrame")
                                returned += 1
                                items[i] = _item_from_rgb(t, frame.width, frame.height,
                                                          _media_pixel_bytes(frame, self.pixel_format))
                            except Exception:  # 单目标失败可观测，不炸整批
                                items[i] = _item(t, "decode_error")
                t3 = time.perf_counter_ns()
                out.append({"items": items, "read_calls": calls, "worker_pid": pid, "decoder_threads_env": env,
                            "seg_locate_group_us": (t1 - t0) // 1000, "seg_engine_call_us": (t2 - t1) // 1000,
                            "seg_pixel_unpack_us": (t3 - t2) // 1000 if groups else 0,
                            "target_frames": sum(1 for t in tl if t["status"] == "ok"), "frames_returned": returned})
            return out

    return EngineDecoder(str(media["uri"]), int(media["version"]), str(media["engine_path"]), cfg.pixel_format)


def _e_query(frames_uri: str | Path, blob_uri: str | Path, requests: list[dict[str, Any]], cfg: ExecConfig,
             media: Mapping[str, Any] | None = None):
    """E 的一行 = 一个 batch：F 的 join 解出目标帧，读取规划交给引擎（不做 G）。"""
    from daft import col
    if media is None:
        raise MediaEnginePreflightError("路径 E 需先通过 media_engine_preflight")
    groups = _stage("ad_video_frame_lookup_join", _resolved_df)(frames_uri, requests) \
        .groupby("batch_id").agg(_target_struct().list_agg().alias("targets"))
    if cfg.runner == "ray" and cfg.partitions > 1:
        groups = groups.into_partitions(cfg.partitions)
    return groups.select("batch_id", _stage("ad_video_media_engine_decode", _make_e)(cfg, media)(col("targets")).alias("out"))


# 走张量窗口的路线：查询函数与 UDF 输出是否按组嵌套
_TENSOR_QUERIES = {"b1": (_b1_query, False), "b2": (_b2_query, True), "seq": (_seq_query, True),
                   "e": (_e_query, True)}
TENSOR_PATHS = tuple(_TENSOR_QUERIES)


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
    import lance
    actual = daft.get_or_create_runner().name
    if actual != cfg.runner:
        raise RuntimeError(f"ExecConfig.runner={cfg.runner} 但当前 Daft runner 是 {actual}；先 set_runner 再运行")
    facts = {**asdict(cfg), "daft_runner": actual, "daft_version": daft.__version__, "pyav_version": av.__version__,
             "lance_version": lance.__version__,   # B 路线须为开源 PyPI 版本；E 在 fork 环境里运行
             "decode_thread_type": "FRAME" if cfg.decode_threads > 1 else "single",
             # default = 两条路线各自的默认配置（B 钉 1 线程、E 不设线程变量），即验收档；其余为部署配置实验
             "thread_tier": "default" if cfg.decode_threads == 1 else f"explicit_{cfg.decode_threads}_frame",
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
        want_in = expected_udf_in_driver(ExecConfig(**{k: ex[k] for k in ExecConfig.__dataclass_fields__ if k in ex}))
    except (KeyError, TypeError):
        want_in = None
    per_path: dict[str, Any] = {}
    ok = bool(ex) and ex.get("daft_runner") == ex.get("runner") and driver is not None and want_in is not None \
        and ex.get("expected_udf_in_driver") == want_in
    for path in paths:
        if path not in TENSOR_PATHS:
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
        size = (facts.get("exec_config") or {}).get("worker_tensor_size")
        from runner.ad_video_common import parse_tensor_size
        oracle = IndependentOracle(frames_uri, streams_uri, req, stream_root,
                                   output_size=parse_tensor_size(size) if size else None)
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
    # 任何一条路径都不能“全部失败也算通过”；标准形状（r1/r2s/r2g）要求每个目标都成功。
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
        # 每个 GOP 只解到组内最后一个目标帧：解码帧数 = Σ(最后目标的 GOP 内偏移 + 1)，由 oracle 独立重算
        details["expected_b2_decoded_frames"] = oracle.expected_b2_decoded_frames()
        gates["b2_decode_minimal"] = b2.get("decoded_frames") == details["expected_b2_decoded_frames"]
    if "e" in want_paths:
        # UDF 进程实际看到的引擎线程变量必须正好是线程档要求的值（1 档 = 未设置）
        threads = int((facts.get("exec_config") or {}).get("decode_threads") or 1)
        want_env = [""] if threads == 1 else [str(threads)]
        details["e_decoder_threads_env_seen"] = (pm.get("e") or {}).get("decoder_threads_env_seen")
        gates["e_decoder_threads_env"] = details["e_decoder_threads_env_seen"] == want_env
    if "seq" in want_paths:
        # 无索引对照：每个 (batch, stream) 从流起点解到组内最后一个目标帧
        details["expected_seq_decoded_frames"] = oracle.expected_seq_decoded_frames()
        gates["seq_decode_from_start"] = (pm.get("seq") or {}).get("decoded_frames") == \
            details["expected_seq_decoded_frames"]
    if facts:
        gates["rounds_consistent"] = bool(facts.get("rounds_consistent"))
        gates["timing_boundary_declared"] = facts.get("timing_boundary") == timing_boundary_for(facts.get("exec_config"))
        if any(p in TENSOR_PATHS for p in want_paths):
            placement = placement_check(facts.get("exec_config"), pm, want_paths)
            gates["execution_placement"] = placement["ok"]
            details["execution_placement"] = placement
    return {"all_ok": all(gates.values()), "gates": gates, "details": details,
            "counts": {"requests": len(req), "results": len(res), "oracle": len(oracle_tbl), "ranges": len(ranges)}}


def run_ad_video_gop_dataloader(frames_uri: str | Path, streams_uri: str | Path, out_dir: str | Path, *,
                                ingest_result: Mapping[str, Any], shape: str = "r1", paths: Iterable[str] = ("b1", "b2"),
                                batch_limit: int | None = 1, batch_stride: int = 1, request_rows: list[dict[str, Any]] | None = None,
                                exec_config: ExecConfig | None = None, rounds: int = 1, warmup: int = 0,
                                media_uri: str | Path | None = None, media_engine_path: str | Path | None = None,
                                media_build_record: str | Path | None = None,
                                allow_legacy_media_engine: bool = False, sample_tokens: Iterable[str] | None = None,
                                stream_root: str | Path | None = None) -> dict[str, Any]:
    """运行 F–I。B1/B2 在 Daft（native/Ray）上执行并按 TIMING_BOUNDARY 计时；E 只在专用 media-reference 输入已提供时放行。

    每轮每路径、每个查询窗口单独掐表；停表后才算 sha、比 oracle。第一轮计时结果落盘，其余轮次的
    sha 必须与第一轮逐目标相同（rounds_consistent）。单次通过只是正确性，不是吞吐结论。
    """
    from runner.ad_video_oracle import IndependentOracle

    from dataclasses import replace
    cfg = exec_config or ExecConfig()
    expected = _normalise_ingest_result(ingest_result).get("frozen_output") or {}
    # 输出像素格式只认入湖结果；调用方显式给了不同的格式即拒绝，避免灰度码流按 RGB 交付（或反之）
    ingest_format = expected.get("output_pixel_format", DEFAULT_PIXEL_FORMAT)
    if cfg.pixel_format not in (DEFAULT_PIXEL_FORMAT, ingest_format):
        raise ValueError(f"ExecConfig.pixel_format={cfg.pixel_format} 与入湖输出格式 {ingest_format} 不一致")
    cfg = replace(cfg, pixel_format=ingest_format)
    cfg.validate()
    if rounds < 1 or warmup < 0:
        raise ValueError("rounds ≥ 1, warmup ≥ 0")
    exec_facts = _exec_facts(cfg)
    root = Path(stream_root) if stream_root is not None else default_stream_root(streams_uri)
    freeze = verify_frozen_input(frames_uri, streams_uri, expected, root)
    requested = normalise_requests(request_rows if request_rows is not None
                                   else build_requests(frames_uri, shape=shape, batch_limit=batch_limit,
                                                      batch_stride=batch_stride, sample_tokens=sample_tokens))
    coverage = token_coverage(requested, sample_tokens) if sample_tokens is not None and request_rows is None else None
    if not requested:
        raise ValueError(f"shape={shape} 没有能构成完整历史的请求；检查输入帧表或降低历史深度")
    shapes = sorted({r["shape"] for r in requested})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    req_sha = write_request_manifest(requested, out / "ad_video_requests.jsonl")
    binding = bind_streams(streams_uri, root, out)   # 计时外；H 只从本机绑定表读 BlobFile

    # 开跑前全量过一遍独立参照（计时外）
    from runner.ad_video_common import parse_tensor_size
    oracle = IndependentOracle(frames_uri, streams_uri, requested, root,
                               output_size=parse_tensor_size(cfg.worker_tensor_size) if cfg.worker_tensor_size else None,
                               pixel_format=cfg.pixel_format)
    oracle.decode()
    if oracle.problems:
        raise ValueError(f"请求清单或输入未通过 oracle 预检：{oracle.problems[:5]}")

    chosen = tuple(paths)
    unknown = [p for p in chosen if p not in TENSOR_PATHS]
    if unknown:
        raise ValueError(f"未知路线 {unknown}（可选 {list(TENSOR_PATHS)}）")
    tensor_paths = list(chosen)
    # 计时外：各路线 F/G/H/I 的实现从注册表绑定并登记（工作流按任务声明核对）
    from runner.op_ledger import OperatorLedger
    ledger = OperatorLedger(None, runner="ad_video_gop_dataloader")
    _STAGE_IMPLS.clear()
    for path in tensor_paths:
        bind_stage_impls(ledger, path, cfg)
    media_ctx: dict[str, Any] | None = None
    media_preflight: dict[str, Any] | None = None
    if "e" in chosen:   # 计时外：构建戳、版本代际、线程档对等全部核过才放行
        if media_uri is None or media_engine_path is None or media_build_record is None:
            raise MediaEnginePreflightError("路径 E 需要 --media-uri、--media-engine-path 和 --media-build-record")
        media_preflight = media_engine_preflight(media_uri, media_engine_path, media_build_record,
                                                 decoder_threads=cfg.decode_threads,
                                                 allow_legacy=allow_legacy_media_engine,
                                                 pixel_format=cfg.pixel_format)
        media_ctx = {"uri": str(media_uri), "version": media_preflight["media_version"],
                     "engine_path": media_preflight["engine_path"]}
    windows = _windows(requested, cfg.batches_per_query)
    timing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    first_rows: dict[str, list[dict[str, Any]]] = {}
    first_sha: dict[str, dict[tuple[str, int], str | None]] = {}
    first_stats: dict[str, dict[str, int]] = {}
    b2_ranges: list[dict[str, Any]] = []
    violations: list[str] = []
    rounds_consistent = True
    tensor_facts: dict[str, Any] = {}
    tensor_pid_sets: dict[str, set[int]] = defaultdict(set)
    pid_sets: dict[str, set[int]] = defaultdict(set)
    env_sets: dict[str, set[str]] = defaultdict(set)
    round_records: dict[str, list[dict[str, Any]]] = defaultdict(list)   # 每个计时轮：墙钟、分段累计、计数、整机负载
    from runner.ad_video_common import MachineLoad
    schedule = [("warmup", i) for i in range(warmup)] + [("timed", i) for i in range(rounds)]
    for kind, idx in schedule:
        order = tensor_paths if idx % 2 == 0 else list(reversed(tensor_paths))   # 各轮交替先后
        for path in order:
            rows_all: list[dict[str, Any]] = []
            stats_all: dict[str, int] = defaultdict(int)
            load = MachineLoad().start() if kind == "timed" else None
            round_wall = 0.0
            for w_idx, wreqs in enumerate(windows):
                t0 = time.perf_counter()
                win = _run_window(path, frames_uri, binding["uri"], wreqs, cfg, media_ctx)
                wall = time.perf_counter() - t0
                round_wall += wall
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
                                        "c_contiguous": bool(sample["flat"].flags["C_CONTIGUOUS"]),
                                        # daft_udf：在 Daft UDF 里组装（Ray 下即 Ray worker，见 tensor_worker_pids）；driver：driver 进程组装
                                        "assembled_in": "daft_udf" if win.get("worker_tensor") else "driver",
                                        "runner": cfg.runner}
                        if win.get("worker_tensor"):
                            from runner.ad_video_common import resize_identity, resize_rule
                            tensor_facts.update({
                                "worker_tensor_size": cfg.worker_tensor_size, "resize_rule": resize_rule(cfg.pixel_format),
                                "resize_identity": resize_identity(),
                                "source_sizes": sorted({f"{m['width']}x{m['height']}" for m in win["meta"]
                                                        if m["status"] == "ok"}),
                                "returned_as": "Arrow binary 整块返回 driver，numpy.frombuffer 只读视图（不再拷贝像素）"})
                    if path == "b2":
                        b2_ranges += _b2_ranges(tbl)
                for k, v in win["stats"].items():
                    if v is None:
                        continue
                    if k == "tensor_worker_pids":
                        tensor_pid_sets[path].update(v)
                    elif k == "worker_pids":
                        pid_sets[path].update(v)
                    elif k == "decoder_threads_env":
                        env_sets[path].update(v)
                    else:
                        stats_all[k] += int(v)
                rows_all += rows
                del win, pixels, tbl
            if load is not None:
                round_records[path].append({"round": idx, "windows_wall_s": round(round_wall, 6),
                                        "machine_load": load.stop(),
                                        "segments_us": {k: v for k, v in stats_all.items() if k.startswith("seg_")},
                                        "counts": {k: v for k, v in stats_all.items() if not k.startswith("seg_")}})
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
    _STAGE_IMPLS["write_lance"] = ledger.resolve("write_lance", "ad_result_table")
    _STAGE_IMPLS["write_lance"](result_rows, out / "ad_video_target_results.lance")
    _write_lance(oracle.oracle_rows(), out / "ad_video_oracle.lance")
    _write_lance([{k: r[k] for k in RANGE_COLUMNS} for r in b2_ranges], out / "ad_video_read_ranges.lance", RANGE_COLUMNS)

    path_metrics: dict[str, Any] = {}
    for path in tensor_paths:
        walls = [w["wall_s"] for w in timing[path]]
        per_batch = [w["wall_s"] / w["n_batches"] for w in timing[path] if w["n_batches"]]
        per_round = [sum(w["wall_s"] for w in timing[path] if w["round"] == i) for i in range(rounds)]
        pids = pid_sets[path]
        worker_mode = bool(timing[path]) and "daft_query_incl_worker_postprocess_s" in timing[path][0]
        fgh = sum(w.get("daft_fgh_s", 0.0) for w in timing[path])
        i_s = sum(w.get("i_assemble_s", 0.0) for w in timing[path])
        q_w = sum(w.get("daft_query_incl_worker_postprocess_s", 0.0) for w in timing[path])
        v_s = sum(w.get("driver_arrow_view_s", 0.0) for w in timing[path])
        path_metrics[path] = {**first_stats[path], "udf_worker_processes": len(pids),
                              "udf_worker_pids": sorted(pids),
                              "tensor_worker_pids": sorted(tensor_pid_sets[path]),
                              "tensor_in_driver_process": (os.getpid() in tensor_pid_sets[path]) if tensor_pid_sets[path] else None,
                              "udf_in_driver_process": pids == {os.getpid()}, "rounds_wall_s": [round(x, 6) for x in per_round],
                              "window_wall_s_p50": _pct(walls, 0.5), "window_wall_s_p90": _pct(walls, 0.9),
                              "batch_wall_s_p50": _pct(per_batch, 0.5), "batch_wall_s_p90": _pct(per_batch, 0.9),
                              # 窗口内分相（全部计时轮之和）。driver 组装模式：Daft 查询 F/G/H vs driver Python/NumPy 组装 I；
                              # worker 模式：含 worker 内缩放与组装的查询段 vs driver 取 Arrow 视图（见 TIMING_BOUNDARY_WORKER）
                              **({"daft_query_incl_worker_postprocess_s_total": round(q_w, 6),
                                  "driver_arrow_view_s_total": round(v_s, 6)} if worker_mode else
                                 {"daft_fgh_s_total": round(fgh, 6), "i_assemble_s_total": round(i_s, 6),
                                  "i_assemble_share": round(i_s / sum(walls), 4) if sum(walls) else None}),
                              "windows": timing[path],
                              # 逐轮：窗口墙钟之和、UDF 内分段累计（微秒，各 worker 之和，不与墙钟相加）、计数、整机负载
                              "per_round": round_records[path]}
        if path == "e":
            path_metrics[path]["decoder_threads_env_seen"] = sorted(env_sets[path])
            path_metrics[path]["media_engine"] = {k: media_preflight[k] for k in (
                "engine_path", "engine_sha256", "media_uri", "media_version", "media_engine_generation",
                "decoder_threads_env", "api_signature", "output_pixel_format_env", "ffmpeg_variant", "ffmpeg_source")}
    run_facts = {"paths": list(chosen), "path_metrics": path_metrics, "rounds_consistent": rounds_consistent,
                 "timing_boundary": timing_boundary_for(exec_facts), "exec_config": exec_facts}
    gates = dataloader_gates(out, frames_uri, streams_uri, expected, run_facts, oracle=oracle, stream_root=root)
    if violations:
        gates["gates"]["in_run_oracle"] = False
        gates["all_ok"] = False
    gates["details"]["in_run_violations"] = violations[:20]
    import lance
    outputs = {name: str(out / f"{name}.lance") for name in ("ad_video_requests", "ad_video_target_results", "ad_video_oracle", "ad_video_read_ranges")}
    media_generation = media_preflight["media_engine_generation"] if media_preflight is not None else None
    # 引擎代别（current / legacy / unverified）只记录，不影响结果是否有效（来源核验不拦截）；
    # 代别只约束 decode_threads>1（check_media_decoder_threads）
    formal = bool(gates["all_ok"] and freeze["verified"])
    psnr_values = [r["psnr_db"] for r in result_rows if r.get("psnr_db") is not None]
    psnr_min = min(psnr_values) if psnr_values else None
    run_result = {"status": "ok", "formal": formal,
                  "scope": {"shape": shape if request_rows is None else ",".join(shapes), "shapes": shapes,
                            "paths": list(chosen), "batches": len({r["batch_id"] for r in requested}),
                            "batch_limit": batch_limit if request_rows is None else None,
                            "batch_stride": batch_stride if request_rows is None else None,
                            "request_file": request_rows is not None,
                            "request_source": "hc_events" if coverage is not None else
                            ("request_file" if request_rows is not None else "frames_table"),
                            "token_coverage": coverage,
                            "time_offsets": request_time_offsets(frames_uri, requested,
                                                                 out / "ad_video_time_targets.jsonl")},
                  "fingerprints": {"input_fingerprint": _json_hash([{k: freeze[k] for k in FREEZE_KEYS},
                                                                    {"request_rollup_sha256": req_sha}]),
                                   **{k: v for k, v in freeze.items() if k.endswith("sha256")}},
                  "frozen_input": freeze, "stream_binding": binding, "request_rollup_sha256": req_sha,
                  "request_manifest": str(out / "ad_video_requests.jsonl"),
                  "exec_config": exec_facts, "media_engine_generation": media_generation,
                  "rounds": rounds, "warmup": warmup,
                  "timing_boundary": timing_boundary_for(exec_facts), "tensor_spec": {**tensor_spec_for(cfg.pixel_format), **tensor_facts},
                  "path_metrics": path_metrics, "rounds_consistent": rounds_consistent,
                  "psnr_db_min": "inf" if psnr_min == math.inf else psnr_min,   # 诊断；inf = 全部逐字节相同
                  "formal_perf": False,
                  "perf_note": "本地主机/单次运行只作正确性与诊断；吞吐结论需benchmark主机按常驻 worker 吞吐口径冻结的轮次规则采集",
                  "gates": gates, "lance_outputs": outputs,
                  "lance_output_versions": {name: lance.dataset(uri).version for name, uri in outputs.items()},
                  "primary_output": "ad_video_target_results",
                  "operator_execution": ledger.report()}
    return {"shape": run_result["scope"]["shape"], "paths": list(chosen), "requests": len(requested),
            "unique_gops": len(oracle.expected_gops()), "read_ranges": len(oracle.expected_ranges()),
            "path_metrics": path_metrics, "run_result": run_result}
