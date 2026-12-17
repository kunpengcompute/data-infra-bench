"""
P0 音频算子 stand-in 实现（Daft UDF 路径）。

DJ 音频算子全部基于 audio_ffmpeg_wrapped_mapper，通过 FFmpeg 处理音频文件。
stand-in 通过 subprocess 调用 ffmpeg 二进制，模拟相同的 I/O 特征。

本轮新增用途：
- 音频拼接 (concat)
- 音频格式标准化（转码/重采样）
- 音频片段切分（按时长）
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Callable

from ops import _ffmpeg_utils as _ff


def _find_ffmpeg() -> str:
    """稳健解析 ffmpeg（Ray worker PATH 被清空时仍能定位 conda 环境 ffmpeg）。

    实现收口于 `ops._ffmpeg_utils`（ffmpeg / ffprobe 同根因，见该模块 docstring）。
    保留本名是因为 `runner/two_layer_audio.py` 与单测 `import ops.audio_ops._find_ffmpeg`。
    """
    return _ff.find_ffmpeg()


def _find_ffprobe() -> str:
    """稳健解析 ffprobe（同 ffmpeg 根因，收口于 `ops._ffmpeg_utils`）。"""
    return _ff.find_ffprobe()


_PROCESS_MEDIA_RUN_ID = uuid.uuid4().hex


def _output_path(
    input_path: str,
    op_name: str,
    suffix: str | None = None,
    *,
    params: dict | None = None,
    invocation_id: str | None = None,
) -> str:
    """派生产物路径：定长哈希名 + 写入 .dj_derived/（不嵌套）。

    旧实现 `f"{base}__{op}{ext}"` 把后缀追加到输入 basename 且写回源目录，导致
    build_file_manifest_dataset 重扫时把派生 .flac 当新输入、后缀逐轮累加 → 文件名超
    255 上限 ffmpeg exit 220。改为：名字 = {op}__{sha1(input|op)[:16]}{ext}（长度恒定、
    永不随链增长），落在 <源目录>/.dj_derived/（manifest 扫描排除，不再被重扫为输入）。
    输入已在 .dj_derived 内时复用同目录，避免 .dj_derived/.dj_derived 嵌套。
    """
    ext = suffix or os.path.splitext(input_path)[1]
    # 正式 benchmark 使用 run 专属目录，进程退出时清理；独立调用则保留旧的源旁路径。
    derived_root = os.environ.get("VOLC_MEDIA_DERIVED_DIR")
    if derived_root:
        derived = os.path.join(derived_root, op_name)
    else:
        parent = os.path.dirname(input_path)
        derived = parent if os.path.basename(parent) == ".dj_derived" else os.path.join(parent, ".dj_derived")
    os.makedirs(derived, exist_ok=True)
    params_json = json.dumps(params or {}, sort_keys=True, separators=(",", ":"), default=str)
    run_id = os.environ.get("VOLC_MEDIA_RUN_ID", _PROCESS_MEDIA_RUN_ID)
    h = hashlib.sha1(
        f"{input_path}|{op_name}|{ext}|{params_json}|{run_id}|{invocation_id or ''}".encode()
    ).hexdigest()[:16]
    return os.path.join(derived, f"{op_name}__{h}{ext}")


_MEDIA_EXTS = (".aac", ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".mp4", ".mkv", ".mov")


def _resolve_media_input(path: str) -> str:
    """若 path 是目录（上游产出的分段目录），递归取首个媒体文件；否则原样返回。"""
    if path and os.path.isdir(path):
        for root, _dirs, files in os.walk(path):
            for name in sorted(files):
                if name.lower().endswith(_MEDIA_EXTS):
                    return os.path.join(root, name)
    return path


def _ffprobe_duration(path: str) -> float:
    path = _resolve_media_input(path)
    cmd = [
        _find_ffprobe(), "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True).stdout.strip()
    return float(out)


def _ffmpeg_audio_filter_expr(filter_name: str, filter_kwargs: dict | None) -> str:
    """把 DJ 的 ffmpeg-python filter(name, **kwargs) 参数转为 ffmpeg -af 表达式。"""
    if not filter_kwargs:
        return filter_name

    # 兼容旧 task 写法，但新 benchmark 应优先使用 DJ 官方形态：
    # {"filter_name": "atrim", "filter_kwargs": {"end": 1.0}}
    raw_af = filter_kwargs.get("af")
    if raw_af and len(filter_kwargs) == 1:
        return str(raw_af)

    parts = []
    for key, value in filter_kwargs.items():
        if key == "af":
            continue
        parts.append(f"{key}={value}")
    if not parts:
        return filter_name
    return f"{filter_name}=" + ":".join(parts)


def dj_audio_ffmpeg_wrapped(
    input_path: str,
    *,
    filter_name: str | None = None,
    filter_kwargs: dict | None = None,
    global_args: list[str] | None = None,
    overwrite_output: bool = True,
) -> str:
    """DJ ``audio_ffmpeg_wrapped_mapper`` 的可比 stand-in。

    对应 DJ 的 audio_ffmpeg_wrapped_mapper，支持：
    - 音频拼接：concat protocol
    - 格式标准化：转码 + 重采样
    - 片段切分：按时长切分

    参数：
        filter_name: FFmpeg audio filter 名称（如 "volume", "atempo"）
        filter_kwargs: filter 参数
        global_args: DJ 会把它置于输出文件之后；为避免两端静默不一致，此实现拒绝它。
    """
    input_path = _resolve_media_input(input_path)
    if global_args:
        raise ValueError(
            "audio_ffmpeg_wrapped_mapper 的 global_args 在 DJ 中位于输出文件之后，"
            "不会可靠生效；请用 filter_name/filter_kwargs（如 aformat）表达转换"
        )
    if filter_name is None:
        return input_path  # 与 DJ 的 filter_name=None 语义一致：严格 no-op。
    if filter_kwargs is None:
        # DJ 执行 ffmpeg.filter(name, **self.filter_kwargs)：filter_kwargs=None 会抛 TypeError，
        # 开着 skip_op_error 时整条样本被静默丢弃。这里同样拒绝，迫使任务显式写 filter_kwargs={}。
        raise ValueError(
            f"audio_ffmpeg_wrapped_mapper filter_name={filter_name!r} 需要显式 filter_kwargs（无参数滤镜写 {{}}）；"
            "DJ 在 filter_kwargs=None 时会报错并丢弃样本"
        )
    out = _output_path(
        input_path,
        f"audio_{filter_name}",
        params={"filter_name": filter_name, "filter_kwargs": filter_kwargs, "overwrite_output": overwrite_output},
        invocation_id=uuid.uuid4().hex,
    )
    if os.path.exists(out) and not overwrite_output:
        return out
    if os.path.exists(out):
        os.remove(out)

    ffmpeg = _find_ffmpeg()
    cmd = [ffmpeg, "-nostdin", "-v", "error"]

    if overwrite_output:
        cmd.append("-y")

    cmd += ["-i", input_path]

    if filter_name:
        cmd += ["-af", _ffmpeg_audio_filter_expr(filter_name, filter_kwargs)]
    cmd.append(out)
    # 不再 -v quiet：失败时把 ffmpeg 真实 stderr 带进异常（exit 码无信息量，曾掩盖文件名超限）。
    proc = subprocess.run(_ff.limit_threads(cmd), capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"stderr: {(proc.stderr or '').strip()[:600]}"
        )
    _assert_audio_output_valid(out, filter_name or "wrapped")
    return out


def _assert_audio_output_valid(out: str, step: str) -> None:
    """ffmpeg 退 0 不代表产物有效:去静音(silenceremove)整段静音 → 产物空/无有效帧,
    下游算子(如 atrim)打开即崩("Failed to find two consecutive MPEG audio frames"),
    整批 abort。此处在**产出该步**就 loud-fail、带文件名与原因,把退化产物挡在下游之前
    (设计口径:不把失败当成功、失败明确分流)。"""
    if not os.path.exists(out) or os.path.getsize(out) <= 0:
        raise RuntimeError(f"audio step {step!r} ffmpeg 退 0 但产物缺失/空: {out}")
    try:
        dur = _ffprobe_duration(out)   # 无有效音频帧 → ffprobe 报错或无 duration
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"audio step {step!r} 产物无效(ffmpeg 退 0 但 ffprobe 打不开,多半整段被去静音): {out} [{e}]") from e
    if not (dur > 0):
        raise RuntimeError(f"audio step {step!r} 产物时长为 0(无有效音频帧): {out}")


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------

MapperFn = Callable[[str], str]

AUDIO_MAPPER_REGISTRY: dict[str, MapperFn] = {
    "audio_ffmpeg_wrapped_mapper": dj_audio_ffmpeg_wrapped,
}


def dj_audio_duration_ok(
    input_path: str,
    *,
    min_duration: float = 0.0,
    max_duration: float = 3600.0,
) -> bool:
    """音频时长过滤 stand-in，对应 audio_duration_filter。"""
    try:
        dur = _ffprobe_duration(input_path)
    except Exception:
        return False
    return float(min_duration) <= dur <= float(max_duration)


def dj_audio_nmf_snr_ok(
    input_path: str,
    *,
    min_snr: float = -100.0,
    **_: object,
) -> bool:
    """轻量 SNR stand-in：用 astats 触发一次解码，默认不过度过滤。

    DJ 官方 audio_nmf_snr_filter 是质量模型/信号处理算子；这里用于 Daft 路径
    的 CPU 解码负载与可运行性验证。严格语义以后接官方 DJ 包装。
    """
    input_path = _resolve_media_input(input_path)
    cmd = [
        _find_ffmpeg(), "-nostdin", "-v", "error", "-i", input_path,
        "-af", "astats=metadata=1:reset=1", "-f", "null", "-",
    ]
    try:
        subprocess.run(_ff.limit_threads(cmd), check=True, capture_output=True, text=True, errors="replace")
    except Exception:
        return False
    return float(min_snr) <= 100.0


AUDIO_FILTER_REGISTRY: dict[str, Callable[[str], bool]] = {
    "audio_duration_filter": dj_audio_duration_ok,
    "audio_nmf_snr_filter": dj_audio_nmf_snr_ok,
}
