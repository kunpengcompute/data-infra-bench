"""一次 benchmark 的媒体派生产物命名空间与清理。"""
from __future__ import annotations

import atexit
import os
import shutil
import uuid
from pathlib import Path


def configure_media_derived_run(output_root: str | Path, *, run_id: str | None = None) -> Path:
    """隔离本轮 Daft 媒体中间文件，并在进程结束时清理（可显式保留）。"""
    ident = run_id or str(uuid.uuid4())
    run_dir = Path(output_root) / ".media_derived" / ident
    os.environ["VOLC_MEDIA_RUN_ID"] = ident
    os.environ["VOLC_MEDIA_DERIVED_DIR"] = str(run_dir)
    if os.environ.get("VOLC_KEEP_MEDIA_DERIVED") != "1":
        atexit.register(shutil.rmtree, run_dir, ignore_errors=True)
    return run_dir
