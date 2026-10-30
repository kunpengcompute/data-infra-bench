"""
benchmark L1 元数据采集:env metadata + getrusage 资源下界。

角色:让每份 result JSON 自带"在什么机器/什么版本/什么命令下跑出来的",满足
跨架构 benchmark 可复现要求(git commit、机型、CPU 核数、内存、内核、OS、各库版本)。
进程内采集(零外部依赖,psutil 可选);**真实峰值 RSS / 全树 CPU 由外部进程树采样器负责**——
getrusage 只能看到 SELF+已 wait 的 CHILDREN,看不到 Ray worker / DJ fork / ffmpeg 独立进程,
故此处 rusage 仅作**下界**,字段名显式标注,不可当权威峰值。
"""
from __future__ import annotations

import os
import platform
import re
import resource
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]

# 逻辑库 -> 候选发行包名(importlib.metadata 查版本,不 import 重库、无副作用)。
_LIB_DISTS: dict[str, tuple[str, ...]] = {
    "daft": ("daft", "getdaft"),
    "ray": ("ray",),
    "lance": ("pylance", "lance"),
    "pyarrow": ("pyarrow",),
    "numpy": ("numpy",),
    "av": ("av", "PyAV"),
    "torch": ("torch",),
    "data_juicer": ("py-data-juicer", "data_juicer", "data-juicer"),
}


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(_REPO), *args],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def _data_juicer_from_source() -> tuple[str | None, str | None]:
    """从 vendored 源码树读 data_juicer 版本，返回 (version, provenance)。

    源码树没有经 pip 安装 → 没有 dist 元数据 → importlib.metadata 查不到（DJ=None，
    结果 JSON 的环境指纹会缺 DJ 版本）。这里**不 import DJ**（太重、有副作用），
    直接正则读 `<root>/data_juicer/__init__.py` 里的 __version__。
    """
    try:
        from paths import dj_source_root
    except Exception:
        return None, None
    root = dj_source_root()
    if root is None:
        return None, None
    init = root / "data_juicer" / "__init__.py"
    try:
        m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']',
                      init.read_text(encoding="utf-8"), re.M)
    except Exception:
        return None, str(root)
    return (m.group(1) if m else None), str(root)


def _lib_versions() -> dict[str, str | None]:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except Exception:
        return {}
    out: dict[str, str | None] = {}
    for logical, dists in _LIB_DISTS.items():
        v = None
        for d in dists:
            try:
                v = version(d)
                break
            except PackageNotFoundError:
                continue
            except Exception:
                continue
        out[logical] = v

    # DJ 两机来源不同（x86=pip 1.5.2 / ARM=源码树）。document_minhash_deduplicator 是
    # divergent 算子，跨架构合表前必须能看出来源差异 → provenance 也落进指纹。
    if out.get("data_juicer"):
        out["data_juicer_source"] = "pip"
    else:
        v, root = _data_juicer_from_source()
        out["data_juicer"] = v
        out["data_juicer_source"] = f"source_tree:{root}" if root else None
    return out


def _os_pretty() -> str | None:
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except Exception:
        pass
    return None


def _cpu_mem() -> dict[str, Any]:
    info: dict[str, Any] = {"cpu_logical": os.cpu_count()}
    try:
        import psutil  # 可选:更准的物理核/内存
        info["cpu_physical"] = psutil.cpu_count(logical=False)
        info["mem_total_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:
        # 退化:从 /proc 解析,无 psutil 也能填
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    info["mem_total_gb"] = round(int(line.split()[1]) / 1024**2, 1)
                    break
        except Exception:
            pass
        try:
            phys = {l.split(":")[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if l.startswith("physical id")}
            info["cpu_sockets"] = len(phys) or None
        except Exception:
            pass
    return info


def _conda_env_of(python_exe: str) -> str | None:
    """从解释器路径反推 conda env 名。

    不要用 $CONDA_DEFAULT_ENV：那是**启动 shell** 的 env，不是真正在跑的解释器。
    例如在 `(xdj)` shell 里用 xarch 的 python 运行，指纹会被错记成 `xdj`，环境声明因此失真。
    """
    m = re.search(r"/envs/([^/]+)/bin/", python_exe or "")
    if m:
        return m.group(1)
    return os.environ.get("CONDA_DEFAULT_ENV")


# 只认 ray 的真实可执行文件路径与 worker 进程名前缀，避免匹配到"命令行里含这些字样"的进程
_RAYLET_RE = re.compile(r"/ray/core/src/ray/raylet/raylet(\s|$)")
_GCS_RE = re.compile(r"/ray/core/src/ray/gcs/gcs_server(\s|$)")
_RAY_WORKER_RE = re.compile(r"(^|\s)ray::\S+")


def _foreign_ray() -> dict[str, Any]:
    """探测本机上**不属于本次 run** 的 Ray 进程。

    机器上残留的 Ray head（例如其他环境启动、长期未退出的集群）可能占着大量 CPU 和
    object store，并预起 idle worker。它不会让 `ray.init(address="local")` 报错，却会污染
    整机性能，而结果 JSON 对此一无所知。

    这类污染必须由结果自己声明，不能靠人事后想起来 `pgrep`。

    在 `run_task()` 之前采集，因此**任何** raylet 都是外来的——包括上一轮 run 没清干净的
    残留集群（`run_perf_rounds` 每轮 spawn 一个新的 `run_perf_suite` 进程）。

    ⚠️ 匹配必须精确到 ray 的真实可执行文件路径。用 `pgrep -f "raylet|gcs_server"` 会把
    **命令行里恰好含这个字符串的 shell / grep / 编辑器**也算进来（会自匹配而误报）。
    误报让结果 JSON 永远声称"机器上有别人的 Ray"，比不采还糟。
    """
    info: dict[str, Any] = {"RAY_ADDRESS": os.environ.get("RAY_ADDRESS")}
    try:
        out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=5)
        lines = [ln for ln in out.stdout.splitlines() if ln.strip()]
    except Exception:
        info["probe_ok"] = False
        return info

    skip = {os.getpid(), os.getppid()}
    raylets = gcs = workers = 0
    sessions: set[str] = set()
    for ln in lines:
        pid_s, _, cmd = ln.strip().partition(" ")
        try:
            if int(pid_s) in skip:
                continue
        except ValueError:
            continue
        hit = True
        if _RAYLET_RE.search(cmd):
            raylets += 1
        elif _GCS_RE.search(cmd):
            gcs += 1
        elif _RAY_WORKER_RE.search(cmd):
            workers += 1
        else:
            hit = False
        if hit:
            m = re.search(r"session_(\d{4}-\d{2}-\d{2}_[\d\-_]+)", cmd)
            if m:
                sessions.add(m.group(1))

    info["probe_ok"] = True
    info["raylet_count"] = raylets
    info["gcs_server_count"] = gcs
    info["worker_count"] = workers
    info["sessions"] = sorted(sessions)
    info["clean"] = not (raylets or gcs or workers or info["RAY_ADDRESS"])
    return info


def collect_env_metadata() -> dict[str, Any]:
    """采集可复现所需的全部 env 元数据。失败的子项填 None,不抛。"""
    meta: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "arch": platform.machine(),
        "kernel": platform.release(),
        "os": _os_pretty(),
        "python_version": platform.python_version(),
        "python_exe": sys.executable,
        "conda_env": _conda_env_of(sys.executable),
        "command": " ".join(sys.argv),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "lib_versions": _lib_versions(),
        # 跑前机器上已有的外来 Ray 进程：整机性能污染源，必须进指纹
        "foreign_ray": _foreign_ray(),
    }
    meta.update(_cpu_mem())
    return meta


def rusage_snapshot() -> dict[str, float]:
    """SELF+CHILDREN 的累计 user/sys CPU 与 maxrss(KB on Linux)。用于前后求差。"""
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "user_s": s.ru_utime + c.ru_utime,
        "sys_s": s.ru_stime + c.ru_stime,
        # maxrss:SELF 与 CHILDREN 各自的高水位(CHILDREN 是最大单个已 wait 子进程,非求和)
        "maxrss_self_kb": float(s.ru_maxrss),
        "maxrss_children_kb": float(c.ru_maxrss),
    }


def rusage_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, Any]:
    """run_task 前后求差,产出 getrusage **下界**(显式标注不含 Ray/fork 独立进程)。"""
    return {
        "source": "getrusage(SELF+CHILDREN)",
        "is_lower_bound": True,
        "note": "不含 Ray worker / DJ fork / ffmpeg 独立进程;真实峰值见外部进程树采样器 proc_sampler",
        "user_s": round(after["user_s"] - before["user_s"], 3),
        "sys_s": round(after["sys_s"] - before["sys_s"], 3),
        "maxrss_self_mb": round(after["maxrss_self_kb"] / 1024, 1),
        "maxrss_children_mb": round(after["maxrss_children_kb"] / 1024, 1),
    }


if __name__ == "__main__":
    import json
    print(json.dumps({"env": collect_env_metadata(), "rusage": rusage_snapshot()},
                     ensure_ascii=False, indent=2))
