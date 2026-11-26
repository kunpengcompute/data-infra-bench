"""CPU I/O 真实操作（非占位）。

download_file_mapper：本地路径存在则透传；http(s) URL 下载到本地目录后返回本地路径。
这是 CPU 真实操作，不属于 GPU/NPU Mock 范围，结果记录中 is_stub=false。
"""
from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path


def dj_download_file(path_or_url: str, *, output_dir: str | None = None, **_: object) -> str:
    """Materialize a URL or pass through an existing local file path."""
    if not path_or_url:
        return path_or_url
    if os.path.exists(path_or_url):
        return path_or_url
    out_root = Path(output_dir or os.environ.get("VOLC_DE_BENCH_DOWNLOAD_DIR", "/tmp/volc_bench_downloads"))
    out_root.mkdir(parents=True, exist_ok=True)
    name = Path(path_or_url.split("?", 1)[0]).name or "downloaded_file"
    dst = out_root / name
    if dst.exists():
        return str(dst)
    if path_or_url.startswith(("http://", "https://")):
        try:
            with urllib.request.urlopen(path_or_url, timeout=30) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
            return str(dst)
        except Exception:
            return path_or_url
    return path_or_url
