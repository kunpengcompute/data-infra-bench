"""
CPU 图像算子 stand-in 实现（Daft UDF 路径）。

输入为本地图像文件路径，主要用于 spec 中 IMG-1/IMG-2 的 CPU-I/O 与
CPU-解析阶段。GPU 美学/图文相似度不在本模块实现。
"""
from __future__ import annotations

import os
from typing import Callable

# 「图读不到/解不出/文件缺」是**数据/配置错误,不是合法过滤** —— 必须 **raise（loud fail）**,
# 不能返回 False(设计裁定 2026-08-05 裁定)。只有成功读到、但不满足阈值,才返回 False。
# 否则坏输入被当"过滤掉","0 行成功"仍被误当正常结果。
class ImageUnreadableError(ValueError):
    """图像无法读取/解码(文件缺失/路径错/非图片)——数据错误,与"尺寸超范围"区分,必须 raise。"""


def _decode_binary_image(data, flags):
    import cv2
    import numpy as np

    if not len(data):
        raise ImageUnreadableError("cannot decode empty binary image")
    try:
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    except cv2.error as exc:
        raise ImageUnreadableError("cannot decode binary image") from exc


def _read_image(path: str):
    try:
        import cv2
    except ImportError as ex:  # cv2 缺 = 配置错误,不能对每张图静默返 False → loud fail
        raise RuntimeError("image 算子需要 opencv(cv2),benchmark 环境缺;这是配置错误,非合法过滤") from ex

    # cv2 自带线程池(不受 OMP/OPENBLAS env 控制)。bench 行级并行已由 Ray worker 提供,
    # cv2 内部多线程会嵌套超额订阅自旋 → 钉死单线程,per-core compute 口径才公平。
    cv2.setNumThreads(1)
    if isinstance(path, (bytes, bytearray, memoryview)):
        img = _decode_binary_image(path, cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        source = "<binary image>" if isinstance(path, (bytes, bytearray, memoryview)) else path
        raise ImageUnreadableError(f"cannot read/decode image: {source}")
    return img


def _shape(path: str) -> tuple[int, int]:
    img = _read_image(path)   # 读不到 → ImageUnreadableError 抛(不吞)
    h, w = img.shape[:2]
    return int(w), int(h)


def dj_image_shape_ok(
    path: str,
    *,
    min_width: int = 1,
    max_width: int = 100_000,
    min_height: int = 1,
    max_height: int = 100_000,
) -> bool:
    """尺寸过滤。**图读不到 → raise(loud fail)**;仅"读到但尺寸越界"才 return False。"""
    w, h = _shape(path)       # 读不到 → 抛;不静默丢
    return int(min_width) <= w <= int(max_width) and int(min_height) <= h <= int(max_height)


def dj_image_aspect_ratio_ok(
    path: str,
    *,
    min_ratio: float = 0.1,
    max_ratio: float = 10.0,
) -> bool:
    """宽高比过滤。**图读不到 → raise**;仅"读到但比例越界"才 return False。"""
    w, h = _shape(path)       # 读不到 → 抛
    if h <= 0:                # 成功解码的图 h 必 >0;此处仅防御
        raise ImageUnreadableError(f"decoded image has non-positive height: {path}")
    ratio = w / h
    return float(min_ratio) <= ratio <= float(max_ratio)


_SIZE_UNITS = {"": 1, "B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4,
               "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4}


def _size_to_bytes(v) -> int:
    """与 DJ size_to_bytes 语义一致：接受 int 或带单位字符串('1KB'/'20MB'/'1024')。

    daft_ray 与 datajuicer_native 两引擎用同一参数('1KB' 等)；DJ 内部走 size_to_bytes，
    本函数让 daft_ray 侧也能解析单位，避免 int('1KB') 崩。
    """
    if isinstance(v, (int, float)):
        return int(v)
    import re
    m = re.fullmatch(r"\s*([0-9.]+)\s*([A-Za-z]*)\s*", str(v))
    if not m:
        return int(float(str(v)))
    return int(float(m.group(1)) * _SIZE_UNITS.get(m.group(2).upper(), 1))


def dj_image_size_ok(
    path: str,
    *,
    min_size=1,
    max_size=100_000_000,
) -> bool:
    """文件字节数过滤。**文件缺/不可读 → raise(loud fail)**;仅"读到但字节越界"才 return False。"""
    if isinstance(path, (bytes, bytearray, memoryview)):
        size = len(path)
        return _size_to_bytes(min_size) <= size <= _size_to_bytes(max_size)
    if not path or not os.path.exists(path):
        raise ImageUnreadableError(f"image file not found: {path}")
    size = os.path.getsize(path)   # 其它 OSError(权限等)照抛,不吞
    return _size_to_bytes(min_size) <= size <= _size_to_bytes(max_size)


def image_dedup_key(path: str) -> str:
    """图像精确/近重复去重键 = 8x8 平均哈希(aHash，64bit)。无 imagehash 依赖，用 cv2。

    相同/近似图像 → 同 aHash → groupby 后保留一行。**读不到 → raise(loud fail)**:
    旧 `ERR:<path>` 回退会让坏输入各自成键、悄悄溜过 dedup 进入后续链路(设计裁定 2026-08-05 裁定)。
    """
    import cv2
    cv2.setNumThreads(1)
    if isinstance(path, (bytes, bytearray, memoryview)):
        img = _decode_binary_image(path, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ImageUnreadableError(f"cannot read/decode image for dedup: {path}")
    small = cv2.resize(img, (8, 8), interpolation=cv2.INTER_AREA)
    m = float(small.mean())
    return "".join("1" if v > m else "0" for v in small.flatten())


def dj_image_blur(path: str, *, threshold: float = 0.0) -> str:
    """触发图像解码和 Laplacian 方差计算，返回原路径供链式处理。"""
    import cv2

    img = _read_image(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _ = cv2.Laplacian(gray, cv2.CV_64F).var() >= float(threshold)
    return path


def image_quality_record(source, *, threshold: float = 0.0) -> dict:
    """Explicit metrics candidate; legacy blur mapper still returns the input unchanged."""
    import cv2

    img = _read_image(source)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {"width": int(img.shape[1]), "height": int(img.shape[0]),
            "blur_laplacian_variance": score, "blur_threshold": float(threshold),
            "blur_pass": score >= float(threshold)}


def dj_image_face_count_ok(
    path: str,
    *,
    min_count: int = 0,
    max_count: int = 1000,
) -> bool:
    """轻量人脸数量过滤。**图读不到 → raise(loud fail)**;缺 haarcascade 检测器时保守返回 True
    (检测器缺是环境配置,非输入图错,不因此丢图);仅"读到且检测出数量越界"才 return False。"""
    import cv2

    img = _read_image(path)   # 读不到 → ImageUnreadableError 抛(不吞)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if not os.path.exists(cascade_path):
        return True
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
    n = len(faces)
    return int(min_count) <= n <= int(max_count)


MapperFn = Callable[[str], str]
FilterFn = Callable[[str], bool]

IMAGE_MAPPER_REGISTRY: dict[str, MapperFn] = {
    "image_blur_mapper": dj_image_blur,
}

IMAGE_FILTER_REGISTRY: dict[str, FilterFn] = {
    "image_shape_filter": dj_image_shape_ok,
    "image_aspect_ratio_filter": dj_image_aspect_ratio_ok,
    "image_size_filter": dj_image_size_ok,
    "image_face_count_filter": dj_image_face_count_ok,
}
