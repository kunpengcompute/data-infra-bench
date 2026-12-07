"""AD 视频取帧两条 pipeline 的共用件。

- 分档：configs/ad_video_tiers.json（s0 自带 scene 清单；s10/s100/all 复用 AD hardcase 已提交分档）
- H.265 Annex-B 解析：NAL 切分、按帧（access unit）切分、NAL 类型判定
- rosbag 消息类型：foxglove_msgs/CompressedVideo（format=h265，一条消息恰好一帧，关键帧带 VPS/SPS/PPS）
- 冻结：bag 清单 rollup

这里只放确定性的纯函数和常量，不依赖 Daft；生成脚本与入湖 runner 共用同一套判定，避免两处各写一份。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
MSGTYPE = "foxglove_msgs/msg/CompressedVideo"
# ROS1 版定义（Foxglove 官方 schema：timestamp / frame_id / data / format）
MSGDEF_ROS1 = "time timestamp\nstring frame_id\nuint8[] data\nstring format\n"
VIDEO_FORMAT = "h265"


# ---------------------------------------------------------------- 视频处理计时口径
# 各段都计时、分别报告，不相加。当前分析范围只看视频处理：从冻结请求交给 Daft 到本窗口 CPU 张量物化
# （见 ad_video_gop_dataloader.TIMING_BOUNDARY_WORKER）。构建（原图 → H.265 / rosbag）、入湖（bag → Lance）、
# 请求生成、媒体表 / 容器准备照常计时，单独报告，不属于当前分析范围。
ANALYSIS_SCOPE = "video_processing"
OTHER_TIMED_STAGES = ("build_s", "ingest_wall_s", "request_generation_s", "media_prep_s", "b1c_container_build_s")


def nearest_rank(values: list[float], q: float) -> float | None:
    """最近秩分位数（与 ad_video_gop_dataloader._pct 相同）；各路线必须用同一定义。"""
    import math

    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def video_processing_metrics(windows: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """由计时轮的窗口记录统一算视频处理指标；各路线同一算法，不用各子结果自带的分位数。"""
    if not windows:
        return None
    rounds = sorted({int(w["round"]) for w in windows})
    walls = [float(w["wall_s"]) for w in windows]
    per_batch = [float(w["wall_s"]) / w["n_batches"] for w in windows if w.get("n_batches")]
    return {"timed_rounds": len(rounds), "windows": len(windows),
            "batches": sum(int(w.get("n_batches") or 0) for w in windows),
            "rounds_wall_s": [round(sum(float(w["wall_s"]) for w in windows if int(w["round"]) == r), 6) for r in rounds],
            "window_wall_s_p50": nearest_rank(walls, 0.5), "window_wall_s_p90": nearest_rank(walls, 0.9),
            "batch_wall_s_p50": nearest_rank(per_batch, 0.5), "batch_wall_s_p90": nearest_rank(per_batch, 0.9)}


def topic_for(channel: str) -> str:
    return f"/{channel}/h265"


# ---------------------------------------------------------------- 分档
def _names_sha256(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def video_profile_spec(cfg: dict[str, Any], profile: str) -> dict[str, Any]:
    """视频处理设置档 → {encoder, output_pixel_format}；rgb24 用顶层 encoder（既有主线）。"""
    if profile == DEFAULT_PIXEL_FORMAT:
        return {"encoder": cfg["encoder"], "output_pixel_format": DEFAULT_PIXEL_FORMAT}
    spec = (cfg.get("video_profiles") or {}).get(profile)
    if not isinstance(spec, dict) or not isinstance(spec.get("encoder"), dict):
        raise ValueError(f"视频处理设置档 {profile!r} 未在 video_profiles 中定义")
    pixel_spec(spec["output_pixel_format"])
    return {"encoder": spec["encoder"], "output_pixel_format": spec["output_pixel_format"]}


def load_video_tier(cfg_path: str | Path, tier: str, version: str = "v1.0-trainval",
                    profile: str = "rgb24") -> dict[str, Any]:
    """tier → {tier, names, names_sha256, bag_rollup_sha256, encoder, cameras, video_profile, output_pixel_format}；
    清单被改动即拒绝。非 rgb24 档的冻结 rollup 取分档下 profiles.<档>，两档 bag 不混用。"""
    cfg_path = Path(cfg_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vp = video_profile_spec(cfg, profile)
    tiers = cfg.get("tiers") or {}
    if tier not in tiers:
        raise ValueError(f"{cfg_path} 没有分档 {tier!r}（已有：{sorted(tiers)}）；正式范围只能取已提交清单")
    t = tiers[tier]
    if "scene_names" in t:
        names = list(t["scene_names"])
        if len(set(names)) != len(names) or _names_sha256(names) != t["names_sha256"]:
            raise ValueError(f"{cfg_path} 分档 {tier} 的 scene 清单与 names_sha256 不符（被改动？）")
        names_sha = t["names_sha256"]
    else:
        from runner.ad_hardcase import load_tier
        src = cfg_path.parent / Path(cfg["scene_source"]).name
        ht = load_tier(src, version, t["from_scene_tier"])
        names, names_sha = ht["names"], ht["names_sha256"]
    slot = t if profile == DEFAULT_PIXEL_FORMAT else ((t.get("profiles") or {}).get(profile) or {})
    frozen = slot.get("bag_rollup_sha256")
    return {"tier": tier, "names": names, "names_sha256": names_sha, "bag_rollup_sha256": frozen,
            # 尚无冻结值、且配置允许时，本次从原始数据构建的 bag 即确立冻结值（结果里记 freeze_state=first_build）
            "freeze_on_first_build": bool(slot.get("freeze_on_first_build")) and not frozen,
            "encoder": vp["encoder"], "cameras": tuple(cfg["cameras"]), "video_profile": profile,
            "output_pixel_format": vp["output_pixel_format"]}


# ---------------------------------------------------------------- 冻结
def sha256_file(path: str | Path, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_files(paths: list[str | Path], max_workers: int = 32) -> list[str]:
    """逐个文件的 sha256，结果与输入同序；hashlib 处理大块时释放 GIL，用线程池并行（计时窗口外的核对）。"""
    if len(paths) < 2:
        return [sha256_file(p) for p in paths]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(paths)))) as pool:
        return list(pool.map(sha256_file, paths))


def bag_rollup(bags: list[dict[str, Any]]) -> str:
    """bag 清单 rollup：按 name 排序的 name\\tbytes\\tsha256 行的 sha256。"""
    lines = sorted(f"{b['name']}\t{b['bytes']}\t{b['sha256']}" for b in bags)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def default_stream_root(streams_uri: str | Path) -> Path:
    """stream_key 的默认根：streams 表所在的入湖输出目录（整个目录拷到别的机器即可复用）。"""
    return Path(streams_uri).resolve().parent


# stream_key 的每一段（clip_id、camera_id）只许这些字符：不含路径分隔符、不以 . 开头、不含连续的点
_KEY_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _component_ok(value: Any) -> bool:
    return isinstance(value, str) and bool(_KEY_COMPONENT.fullmatch(value)) and ".." not in value


def check_key_component(value: Any, what: str) -> str:
    """clip_id / camera_id 会直接拼进 stream_key 当目录名和文件名；不合规就拒绝（入湖前查，不在写文件后才发现）。"""
    if not _component_ok(value):
        raise ValueError(f"{what}={value!r} 不能用作 stream_key 路径段：只允许字母数字开头、"
                         f"由 [A-Za-z0-9_.-] 组成、不超过 128 字符、不含连续的点（不得含 / \\ 或 ..）")
    return value


def stream_key_for(clip_id: str, camera_id: str) -> str:
    return f"streams/{check_key_component(clip_id, 'clip_id')}/{check_key_component(camera_id, 'camera_id')}.bin"


def stream_file(stream_root: str | Path, stream_key: str) -> Path:
    """streams 表只存相对 stream_key（如 streams/<clip>/<camera>.bin），机器路径由运行参数 stream_root 提供。"""
    from pathlib import PurePosixPath
    key = PurePosixPath(stream_key)
    if (not key.parts or key.is_absolute() or "\\" in stream_key
            or not all(_component_ok(part) for part in key.parts)):
        raise ValueError(f"stream_key 必须是由合规路径段组成的相对路径（不含 .. / 绝对路径 / 反斜杠）：{stream_key!r}")
    return Path(stream_root) / key


# ---------------------------------------------------------------- H.265 Annex-B
IRAP_TYPES = range(16, 22)          # BLA_W_LP..CRA_NUT
IDR_TYPES = (19, 20)                # IDR_W_RADL / IDR_N_LP
CRA_NUT = 21
LEADING_TYPES = range(6, 10)        # RADL_N/RADL_R/RASL_N/RASL_R：开放 GOP / B 帧前导图像
TRAIL_TYPES = (0, 1)                # TRAIL_N / TRAIL_R
VPS, SPS, PPS = 32, 33, 34
SUFFIX_SEI = 40


def split_nals(data: bytes) -> list[tuple[int, int, int]]:
    """Annex-B → [(起点含起始码, 终点, nal_type)]；起始码 3 或 4 字节都认，字节守恒（首个起始码前不得有字节）。"""
    starts: list[int] = []
    i, n = 0, len(data)
    while True:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0:
            break
        starts.append(j)
        i = j + 3
    if not starts:
        return []
    out = []
    for k, s in enumerate(starts):
        b = s - 1 if s > 0 and data[s - 1] == 0 else s
        if k + 1 < len(starts):
            nxt = starts[k + 1]
            e = nxt - 1 if data[nxt - 1] == 0 else nxt
        else:
            e = n
        t = (data[s + 3] >> 1) & 0x3F if s + 3 < n else -1
        out.append((b, e, t))
    if out[0][0] != 0:
        raise ValueError(f"Annex-B 码流首个起始码前有 {out[0][0]} 字节非 NAL 数据")
    return out


def _first_slice_flag(data: bytes, b: int) -> int:
    """VCL NAL 的 first_slice_segment_in_pic_flag（NAL 头后第一个比特）。"""
    s = b + (3 if data[b:b + 3] == b"\x00\x00\x01" else 4)
    return data[s + 2] >> 7 if s + 2 < len(data) else 0


def split_access_units(data: bytes) -> list[bytes]:
    """按帧切分：VCL 且 first_slice=1 开新帧；前缀非 VCL（VPS/SPS/PPS/前缀 SEI 等）挂到下一帧，后缀 SEI 挂到当前帧。"""
    nals = split_nals(data)
    aus: list[tuple[int, int]] = []
    cur_b, seen_vcl = None, False
    for b, e, t in nals:
        starts_new = seen_vcl and ((t < 32 and _first_slice_flag(data, b) == 1) or (t >= 32 and t != SUFFIX_SEI))
        if starts_new:
            aus.append((cur_b, b))
            cur_b, seen_vcl = None, False
        if cur_b is None:
            cur_b = b
        seen_vcl |= t < 32
    if cur_b is not None:
        aus.append((cur_b, len(data)))
    out = [data[b:e] for b, e in aus]
    if sum(len(x) for x in out) != len(data):
        raise AssertionError("access unit 切分字节不守恒")
    return out


def nal_types(au: bytes) -> list[int]:
    return [t for _, _, t in split_nals(au)]


def describe_au(au: bytes) -> dict[str, Any]:
    """一帧的 NAL 判定：是否 IRAP/IDR、是否带全参数集、参数集指纹、是否出现开放 GOP / 前导图像。"""
    nals = split_nals(au)
    types = [t for _, _, t in nals]
    vcl = [t for t in types if 0 <= t < 32]
    has_ps = VPS in types and SPS in types and PPS in types
    ps_bytes = b"".join(au[b:e] for b, e, t in nals if t in (VPS, SPS, PPS))
    return {
        "nal_types": types,
        "n_vcl": len(vcl),
        "is_irap": bool(vcl) and all(t in IRAP_TYPES for t in vcl),
        "is_idr": bool(vcl) and all(t in IDR_TYPES for t in vcl),
        "has_cra": CRA_NUT in vcl,
        "has_leading": any(t in LEADING_TYPES for t in vcl),
        "has_param_sets": has_ps,
        "codec_config_sha": hashlib.sha256(ps_bytes).hexdigest() if has_ps else None,
    }


# ---------------------------------------------------------------- 公共缩放（两条路线与 oracle 共用）
# 用户给定的 NPU 输入：普通相机 1280×704，鱼眼 768×512。公开 nuScenes 六路都是普通相机（源 1600×900），不造鱼眼。
CAMERA_TENSOR_SIZE = {"pinhole": (1280, 704), "fisheye": (768, 512)}
RESIZE_INTERPOLATION = "BILINEAR"
# 与已交付材料的通用后处理同一公共路径（resize_rgb24 / Postprocessor）：全尺寸 RGB24 → libswscale BILINEAR → RGB24，
# 显式单线程；直接缩放到目标宽高（不裁剪、不保持宽高比）。不是自写插值算法。
RESIZE_RULE = ("libswscale BILINEAR，RGB24 → RGB24：av.VideoFrame.from_ndarray(rgb, 'rgb24').reformat("
               "width, height, format='rgb24', interpolation='BILINEAR', threads=1)；直接缩放到目标宽高")


def parse_tensor_size(spec: str) -> tuple[int, int]:
    """"1280x704" → (1280, 704)；宽高须为正整数。"""
    try:
        w, h = (int(x) for x in str(spec).lower().split("x"))
    except ValueError as exc:
        raise ValueError(f"张量尺寸须写成 <宽>x<高>，得到 {spec!r}") from exc
    if w < 1 or h < 1:
        raise ValueError(f"张量尺寸须为正数，得到 {spec!r}")
    return w, h


def resize_identity() -> dict[str, Any]:
    """公共缩放的实现身份：PyAV 与 libswscale 版本（两条路线的解释器须一致才可逐字节对照）。"""
    import av
    return {"rule": RESIZE_RULE, "interpolation": RESIZE_INTERPOLATION, "threads": 1, "pyav": av.__version__,
            "libswscale": ".".join(str(x) for x in av.library_versions.get("libswscale", ())),
            "libavutil": ".".join(str(x) for x in av.library_versions.get("libavutil", ()))}


# ---------------------------------------------------------------- 像素格式（视频处理设置）
# rgb24：既有主线（yuv420p 8-bit H.265 → RGB24，uint8 [.., H, W, 3]）。
# gray12le：灰度设置（12-bit 单色 H.265 → GRAY12LE，每像素一个小端 uint16，取值 0–4095，[.., H, W]，无通道轴）。
# 由构建段选定的 video_profile 决定，写进 bag 清单与入湖结果，下游各路线、oracle 与张量组装都从入湖结果取，不单独配置。
PIXEL_FORMATS: dict[str, dict[str, Any]] = {
    "rgb24": {"dtype": "uint8", "pixel_shape": (3,), "bytes_per_pixel": 3, "value_range": (0, 255),
              "layout_suffix": "height,width,channel", "color": "RGB24"},
    "gray12le": {"dtype": "<u2", "pixel_shape": (), "bytes_per_pixel": 2, "value_range": (0, 4095),
                 "layout_suffix": "height,width", "color": "GRAY12LE"},
}
DEFAULT_PIXEL_FORMAT = "rgb24"


def pixel_spec(pixel_format: str) -> dict[str, Any]:
    if pixel_format not in PIXEL_FORMATS:
        raise ValueError(f"不支持的像素格式 {pixel_format!r}（可选 {sorted(PIXEL_FORMATS)}）")
    return PIXEL_FORMATS[pixel_format]


def frame_pixels(frame: Any, pixel_format: str = DEFAULT_PIXEL_FORMAT) -> bytes:
    """PyAV 解码帧 → 紧排像素字节（libswscale 转换；源已是目标格式时 swscale 走拷贝路径）。"""
    import numpy as np
    spec = pixel_spec(pixel_format)
    return np.ascontiguousarray(frame.to_ndarray(format=pixel_format), dtype=spec["dtype"]).tobytes()


def pixel_array(buf: Any, height: int, width: int, pixel_format: str = DEFAULT_PIXEL_FORMAT) -> Any:
    """紧排像素字节 → 单帧视图：rgb24 为 uint8 [H, W, 3]，gray12le 为小端 uint16 [H, W]。"""
    import numpy as np
    spec = pixel_spec(pixel_format)
    return np.frombuffer(buf, dtype=spec["dtype"]).reshape(int(height), int(width), *spec["pixel_shape"])


def resize_rule(pixel_format: str = DEFAULT_PIXEL_FORMAT) -> str:
    if pixel_format == DEFAULT_PIXEL_FORMAT:
        return RESIZE_RULE
    pixel_spec(pixel_format)
    return (f"libswscale BILINEAR，{pixel_format.upper()} → {pixel_format.upper()}：av.VideoFrame.from_ndarray(pixels, "
            f"'{pixel_format}').reformat(width, height, format='{pixel_format}', interpolation='BILINEAR', threads=1)；"
            "直接缩放到目标宽高")


def _resize(reformat: Any, arr: Any, width: int, height: int, pixel_format: str) -> Any:
    import av
    import numpy as np
    spec = pixel_spec(pixel_format)
    a = np.ascontiguousarray(arr, dtype=spec["dtype"])
    if (a.shape[1], a.shape[0]) == (width, height):
        return a.copy()
    frame = av.VideoFrame.from_ndarray(a, format=pixel_format)
    out = reformat(frame, width=width, height=height, format=pixel_format, interpolation=RESIZE_INTERPOLATION,
                   threads=1)
    # 独立存储，下次调用不会覆盖
    return np.array(out.to_ndarray(), dtype=spec["dtype"], copy=True).reshape(height, width, *spec["pixel_shape"])


class SharedResizer:
    """复用 VideoReformatter 上下文的公共缩放（显式 threads=1）。不缓存任何帧或结果；每次返回独立存储的数组。"""

    def __init__(self, pixel_format: str = DEFAULT_PIXEL_FORMAT) -> None:
        self.pixel_format = pixel_format
        pixel_spec(pixel_format)
        self._reformatter = None

    def __call__(self, arr: Any, width: int, height: int) -> Any:
        import av
        if self._reformatter is None:
            self._reformatter = av.video.reformatter.VideoReformatter()
        return _resize(self._reformatter.reformat, arr, width, height, self.pixel_format)


def resize_pixels(arr: Any, width: int, height: int, pixel_format: str = DEFAULT_PIXEL_FORMAT) -> Any:
    """单帧 [H, W, ...] → [height, width, ...]，规则见 resize_rule（每次新建上下文；worker 内用 SharedResizer 复用）。"""
    return _resize(lambda frame, **kw: frame.reformat(**kw), arr, width, height, pixel_format)


def resize_rgb(arr: Any, width: int, height: int) -> Any:
    """uint8 [H, W, 3] → uint8 [height, width, 3]，规则见 RESIZE_RULE。"""
    return resize_pixels(arr, width, height, "rgb24")


# ---------------------------------------------------------------- 整机负载（计时轮内后台采样）
class MachineLoad:
    """一个计时轮的整机负载：/proc/stat 忙碌核秒（只计本进程可调度的 CPU；不绑核即整机）与 /proc/meminfo 已用内存峰值。

    Ray worker 不是 driver 的子进程，进程树求和会漏算，所以按 CPU 计数。后台线程按 interval_s 采样，只读 /proc，
    不改调度；忙碌 = 总 tick − idle − iowait。内部并行累计时间与本结果都不与墙钟相加。
    """

    def __init__(self, interval_s: float = 0.5) -> None:
        import os
        import threading
        self.interval = float(interval_s)
        self.cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        self.tick = os.sysconf("SC_CLK_TCK")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="machine-load", daemon=True)
        self._samples: list[tuple[float, int, float]] = []

    def _busy_ticks(self) -> int:
        want = None if self.cpus is None else {f"cpu{c}" for c in self.cpus}
        busy = 0
        with open("/proc/stat", encoding="ascii") as f:
            for line in f:
                if not line.startswith("cpu") or line.startswith("cpu "):
                    continue
                parts = line.split()
                if want is not None and parts[0] not in want:
                    continue
                vals = [int(x) for x in parts[1:]]
                busy += sum(vals[:8]) - vals[3] - vals[4]     # user..steal，去掉 idle / iowait
        return busy

    @staticmethod
    def _mem_used_gib() -> float:
        info = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0])
        return (info["MemTotal"] - info["MemAvailable"]) / 2 ** 20

    def _sample(self) -> None:
        import time
        self._samples.append((time.perf_counter(), self._busy_ticks(), self._mem_used_gib()))

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self) -> "MachineLoad":
        self._sample()
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5)
        self._sample()
        (t0, b0, m0), (t1, b1, _) = self._samples[0], self._samples[-1]
        wall = t1 - t0
        busy = (b1 - b0) / self.tick
        steps = [((bb - ba) / self.tick) / (tb - ta) for (ta, ba, _), (tb, bb, _) in zip(self._samples, self._samples[1:])
                 if tb > ta]
        n = len(self.cpus) if self.cpus is not None else None
        return {"wall_s": round(wall, 3), "busy_core_s": round(busy, 2),
                "avg_busy_cores": round(busy / wall, 2) if wall > 0 else None,
                "peak_busy_cores": round(max(steps), 2) if steps else None,
                "schedulable_cpus": n, "avg_utilization": round(busy / wall / n, 4) if wall > 0 and n else None,
                "mem_used_gib_start": round(m0, 2), "mem_used_gib_peak": round(max(m for _, _, m in self._samples), 2),
                "samples": len(self._samples), "interval_s": self.interval,
                "source": "/proc/stat（本进程可调度 CPU，忙碌 = 总 − idle − iowait）+ /proc/meminfo（MemTotal − MemAvailable）"}
