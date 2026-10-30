"""
Data-Juicer 官方媒体算子的 Daft UDF 适配层。

阶段 T6 先接 image filters：Daft worker 中调用 DJ 官方底层媒体工具，
按 DJ 官方 filter 公式执行区间判断，避开 Executor 内部 sample/stats 协议。
"""
from __future__ import annotations

import os
import sys
from typing import Any, Callable

from paths import dj_source_root


def _ensure_data_juicer_importable() -> None:
    """pip 包优先（deploy/benchmark_env_pins.yml 钉 py-data-juicer 1.5.2），源码树仅兜底。

    源码树优先会让缺 pip DJ 的机器（ARM xdj）悄悄换成版本未知的 vendored 代码，
    与 pip 环境的机器跑的不是同一份实现 → 跨架构对比失效。同 runner/dj_native.py 口径。
    """
    try:
        import data_juicer  # noqa: F401
        return
    except ImportError:
        pass
    dj_root = dj_source_root()
    if dj_root is not None:
        if str(dj_root) not in sys.path:
            sys.path.insert(0, str(dj_root))
        return
    raise RuntimeError(
        "data-juicer 不可导入：未装 pip 包 py-data-juicer(pin=1.5.2)，也找不到源码树。"
        "候选见 paths.dj_source_root()。正解是按 deploy/benchmark_env_pins.yml 装 pip 包。"
    )


def _keep_in_range(value: float, min_value: float, max_value: float) -> bool:
    return min_value <= value <= max_value


def _dj_load_image_size(path: str) -> tuple[int, int]:
    _ensure_data_juicer_importable()
    from data_juicer.utils.mm_utils import load_image

    image = load_image(path)
    try:
        return int(image.width), int(image.height)
    finally:
        close = getattr(image, "close", None)
        if callable(close):
            close()


def _dj_file_size(path: str) -> int:
    _ensure_data_juicer_importable()
    from data_juicer.utils.mm_utils import get_file_size

    return int(get_file_size(path))


def _dj_size_to_bytes(size: str | int | float) -> int:
    _ensure_data_juicer_importable()
    from data_juicer.utils.mm_utils import size_to_bytes

    return int(size_to_bytes(size))


def _run_image_filter(path: str, dj_ops: str, fn: Callable[[], bool]) -> bool:
    try:
        return bool(fn())
    except Exception as ex:
        if os.environ.get("VOLC_OFFICIAL_MEDIA_DROP_ERRORS") == "1":
            return False
        raise RuntimeError(
            f"Data-Juicer official media op {dj_ops} failed for image path {path!r}: {ex}"
        ) from ex


def dj_official_image_shape_filter(
    path: str,
    *,
    min_width: int = 1,
    max_width: int = sys.maxsize,
    min_height: int = 1,
    max_height: int = sys.maxsize,
    **_: Any,
) -> bool:
    def _impl() -> bool:
        width, height = _dj_load_image_size(path)
        return _keep_in_range(width, int(min_width), int(max_width)) and _keep_in_range(
            height,
            int(min_height),
            int(max_height),
        )

    return _run_image_filter(path, "image_shape_filter", _impl)


def dj_official_image_aspect_ratio_filter(
    path: str,
    *,
    min_ratio: float = 0.333,
    max_ratio: float = 3.0,
    **_: Any,
) -> bool:
    def _impl() -> bool:
        width, height = _dj_load_image_size(path)
        ratio = float(width) / float(height) if height else 0.0
        return _keep_in_range(ratio, float(min_ratio), float(max_ratio))

    return _run_image_filter(path, "image_aspect_ratio_filter", _impl)


def dj_official_image_size_filter(
    path: str,
    *,
    min_size: str = "0",
    max_size: str = "1TB",
    **_: Any,
) -> bool:
    def _impl() -> bool:
        image_size = _dj_file_size(path)
        return _keep_in_range(image_size, _dj_size_to_bytes(min_size), _dj_size_to_bytes(max_size))

    return _run_image_filter(path, "image_size_filter", _impl)


OFFICIAL_MEDIA_FILTERS = {
    "image_shape_filter": dj_official_image_shape_filter,
    "image_aspect_ratio_filter": dj_official_image_aspect_ratio_filter,
    "image_size_filter": dj_official_image_size_filter,
}

OFFICIAL_MEDIA_MAPPERS: dict[str, Any] = {}
