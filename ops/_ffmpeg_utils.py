"""ffmpeg / ffprobe 二进制的稳健解析（收口处）。

**根因**：Ray worker 内 PATH 常被清空。conda 环境的 ffmpeg / ffprobe 装在
`$CONDA_PREFIX/bin`（非 /usr/bin），裸 `which ffmpeg` 落空 → 退回裸名 →
`FileNotFoundError`。而 worker 跑的是**同一个** conda python（`sys.executable`），
其同级目录必有 ffmpeg / ffprobe，故优先按 `sys.executable` 兄弟路径解析，不依赖 PATH。

**为何单独成模块**：ffmpeg 与 ffprobe 是同一套 conda 包、同一根因。历史上只有
`audio_ops._find_ffmpeg` 打了这个补丁，`video_ops._find_ffmpeg` 与两处 `_ffprobe`
仍用裸字符串；ffprobe 尤其危险——它在 filter 路径里被 `except Exception: return False`
包裹，`FileNotFoundError` 会被**静默吞成"样本不通过"**（silent drop），比 mapper 的
loud fail 更隐蔽。统一收口于此，避免再出现"修了一处漏了另一处"。

解析顺序：显式 override env → 解释器同级 bin → PATH（`shutil.which`）→ 常见系统位置
→ 裸名兜底（交给 subprocess 抛 `FileNotFoundError`，而非静默走错路径）。
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def _find_tool(tool: str, override_env: str) -> str:
    candidates: list[str] = []
    override = os.environ.get(override_env)
    if override:
        candidates.append(override)
    # worker 跑的是同一个 conda python，其同级目录必有该工具——不依赖 PATH。
    candidates.append(str(Path(sys.executable).resolve().parent / tool))
    which = shutil.which(tool)
    if which:
        candidates.append(which)
    candidates += [f"/usr/bin/{tool}", f"/usr/local/bin/{tool}"]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return tool  # 兜底：让 subprocess loud fail（FileNotFoundError），而非静默错路径


def find_ffmpeg() -> str:
    """定位 ffmpeg（override env：`VOLC_FFMPEG`）。"""
    return _find_tool("ffmpeg", "VOLC_FFMPEG")


def find_ffprobe() -> str:
    """定位 ffprobe（override env：`VOLC_FFPROBE`）；与 ffmpeg 同根因、同解析逻辑。"""
    return _find_tool("ffprobe", "VOLC_FFPROBE")


THREADS_ENV = "VOLC_FFMPEG_THREADS"


def thread_limit() -> int | None:
    """ffmpeg 线程上限（env `VOLC_FFMPEG_THREADS`，正整数）；未设置时不限制，保持 ffmpeg 自身默认。

    统一入口在 controlled 线程策略下设为每个 worker 的 CPU 槽数（当前为 1），oob 不设置。
    """
    raw = os.environ.get(THREADS_ENV, "").strip()
    if not raw:
        return None
    value = int(raw)
    if value < 1:
        raise ValueError(f"{THREADS_ENV} must be a positive integer, got {raw!r}")
    return value


def limit_threads(cmd: list[str]) -> list[str]:
    """给一条 ffmpeg 命令加线程上限：解码与滤镜线程（最前）和编码线程（输出路径前）。

    只改线程数，不改滤镜、编码参数与输出；未设置上限时原样返回。最后一个参数须是输出路径。
    """
    n = thread_limit()
    if n is None or len(cmd) < 3:
        return list(cmd)
    n_s = str(n)
    return [cmd[0], "-threads", n_s, "-filter_threads", n_s, *cmd[1:-1], "-threads", n_s, cmd[-1]]
