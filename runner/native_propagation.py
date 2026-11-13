"""去重连通分量传播的本地原生执行（默认关闭，仅VOLC_DEDUP_NATIVE_PROPAGATION=1显式开启）。

签名分桶之后，传播只涉及约 文档数×bands 行整数，Ray 上逐轮 join/groupby 的开销主要是调度、
序列化与对象存储。这里把同一个 propagate_min_labels 放进子进程，用 Daft 本地 native runner
（swordfish 多线程）执行，算法与结果不变，只是执行器不同。

子进程超时 VOLC_DEDUP_NATIVE_TIMEOUT_S（缺省 3600 秒），线程数 VOLC_DEDUP_NATIVE_THREADS（缺省 5）。

子进程用法：python -m runner.native_propagation BUCKETS.arrow LABELS.arrow OUT.arrow STATS.json ID_COL NUM_DOCS
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _write_ipc(table, path: str) -> None:
    import pyarrow as pa
    with pa.OSFile(path, "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)


def _read_ipc(path: str):
    import pyarrow as pa
    with pa.memory_map(path, "r") as source:
        return pa.ipc.open_file(source).read_all()


def _read_ipc_in_memory(path: str):
    """读进堆内存，不依赖文件映射：父进程读完就删临时目录。"""
    import pyarrow as pa
    with pa.OSFile(path, "rb") as source:
        return pa.ipc.open_file(source).read_all()


DEFAULT_TIMEOUT_S = 3600
_STDERR_TAIL_CHARS = 4000


def native_propagation_timeout_s() -> float:
    """子进程超时秒数：VOLC_DEDUP_NATIVE_TIMEOUT_S，缺省 3600；非数字、非有限值（nan/inf/溢出）或非正数直接报错，不静默放开。"""
    raw = os.environ.get("VOLC_DEDUP_NATIVE_TIMEOUT_S", "").strip()
    if not raw:
        return float(DEFAULT_TIMEOUT_S)
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"VOLC_DEDUP_NATIVE_TIMEOUT_S 须为正数秒，得到 {raw!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"VOLC_DEDUP_NATIVE_TIMEOUT_S 须为有限正数秒，得到 {raw!r}")
    return value


def native_propagation_threads() -> int:
    """子进程 native runner 线程数：VOLC_DEDUP_NATIVE_THREADS，缺省 5。"""
    raw = os.environ.get("VOLC_DEDUP_NATIVE_THREADS", "5").strip() or "5"
    value = int(raw)
    if value < 1:
        raise ValueError(f"VOLC_DEDUP_NATIVE_THREADS 须 >=1，得到 {raw!r}")
    return value


def _child_cmd(paths: dict[str, str], stats_path: str, id_col: str, num_docs: int) -> list[str]:
    return [sys.executable, "-m", "runner.native_propagation", paths["buckets"], paths["labels"],
            paths["out"], stats_path, id_col, str(num_docs)]


def _read_tail(path: Path) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - _STDERR_TAIL_CHARS))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def propagate_in_native_subprocess(buckets, labels, id_col: str, *, num_docs: int):
    """buckets / labels 为已物化的 Daft DataFrame；返回 (labels DataFrame, stats)。

    子进程超时或非零退出时抛 RuntimeError（带 stderr 末尾）；无论成功失败，临时目录都会删除。
    """
    import daft

    timeout_s = native_propagation_timeout_s()
    threads = native_propagation_threads()
    workdir = tempfile.mkdtemp(prefix="native_prop_", dir=os.environ.get("TMPDIR") or None)
    try:
        paths = {k: str(Path(workdir) / f"{k}.arrow") for k in ("buckets", "labels", "out")}
        stats_path = str(Path(workdir) / "stats.json")
        # 两张表在 driver 上整体物化成 Arrow 再写 IPC：规模化时的峰值内存与磁盘占用看下面两个字节数
        _write_ipc(buckets.to_arrow(), paths["buckets"])
        _write_ipc(labels.to_arrow(), paths["labels"])
        ipc_bytes = {k: Path(paths[k]).stat().st_size for k in ("buckets", "labels")}
        env = dict(os.environ)
        env["UDFJIT_MODE"] = "off"          # 子进程只做整数 join/groupby，不需要 udf-jit 钩子
        env.pop("RAY_ADDRESS", None)
        env["VOLC_DEDUP_NATIVE_THREADS"] = str(threads)
        stderr_path = Path(workdir) / "stderr.log"   # 落盘而非 PIPE：长跑时进度输出不占 driver 内存
        t0 = time.perf_counter()
        with open(stderr_path, "wb") as stderr_fh:
            try:
                proc = subprocess.run(_child_cmd(paths, stats_path, id_col, num_docs), env=env,
                                      cwd=str(Path(__file__).resolve().parent.parent),
                                      stderr=stderr_fh, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc = None
        wall = time.perf_counter() - t0
        if proc is None:
            raise RuntimeError(
                f"native propagation subprocess timed out after {timeout_s:g}s "
                f"(VOLC_DEDUP_NATIVE_TIMEOUT_S); stderr tail:\n{_read_tail(stderr_path)}")
        if proc.returncode != 0:
            raise RuntimeError(
                f"native propagation subprocess exited with code {proc.returncode}; "
                f"stderr tail:\n{_read_tail(stderr_path)}")
        out = daft.from_arrow(_read_ipc_in_memory(paths["out"]))
        stats = json.loads(Path(stats_path).read_text())
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    stats["propagation_backend"] = "native_subprocess"
    stats["native_subprocess_wall_s"] = wall
    stats["native_threads"] = threads
    stats["native_timeout_s"] = timeout_s
    stats["native_buckets_ipc_bytes"] = ipc_bytes["buckets"]
    stats["native_labels_ipc_bytes"] = ipc_bytes["labels"]
    return out, stats


def _main(argv: list[str]) -> None:
    import daft
    from runner.minhash_lsh import propagate_min_labels

    buckets_p, labels_p, out_p, stats_p, id_col, num_docs = argv
    daft.set_runner_native(num_threads=native_propagation_threads())
    buckets = daft.from_arrow(_read_ipc(buckets_p)).collect()
    labels = daft.from_arrow(_read_ipc(labels_p)).collect()
    t0 = time.perf_counter()
    result, stats = propagate_min_labels(buckets, labels, id_col, num_docs=int(num_docs))
    _write_ipc(result.to_arrow(), out_p)
    stats["native_propagation_s"] = time.perf_counter() - t0
    Path(stats_p).write_text(json.dumps(stats))


if __name__ == "__main__":
    _main(sys.argv[1:])
