"""向量检索验收的资源档位：按物理核绑核 + cgroup 内存硬上限（页缓存计入），v1 / v2 都支持。

档位定义见 configs/lance_vector_search.json 的 tiers。每个被测子进程（建索引 / 查询）单独放进一个
cgroup：cpuset 只含选定的物理核（每个物理核取一个线程），内存用 memory.max（v2）或
memory.limit_in_bytes（v1）硬限制，并禁止使用 swap；结束后读取峰值内存与 OOM 次数。

无 root 或系统没有可用的 cgroup 时直接报错；只有显式 allow_unlimited=True（开发冒烟）才不加限制运行，
结果中记 limit="none"，这类结果不得用于验收。

页缓存记账：文件页记在首次把它读进内存的 cgroup 上，已在缓存中的页被新组使用时不会重新记账。
因此每个受限步骤开始前，先对数据目录逐文件 posix_fadvise(DONTNEED) 清掉其页缓存（只影响本数据集的
文件，不清整机缓存），再用 fincore 核对残留并记录；预热在受限组内进行。残留超过阈值时标记
page_cache_isolated=false，该步骤结果不得用于 6 GiB 判定。

子进程加入 cgroup 用一个最小的 /bin/sh 启动器完成（把自身 PID 写入 cgroup.procs 后 exec 目标命令），
不使用 preexec_fn：后者与父进程中的线程（内存轮询线程）同时存在时可能在 exec 前死锁。
"""
from __future__ import annotations

import os
import re
import resource
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

CGROUP_ROOT = Path("/sys/fs/cgroup")
GROUP_PREFIX = "volc_vecbench"


def _parse_cpulist(text: str) -> list[int]:
    out: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _format_cpulist(cpus: Sequence[int]) -> str:
    return ",".join(str(c) for c in sorted(cpus))


@dataclass(frozen=True)
class PhysicalCore:
    cpu: int            # 该物理核选用的逻辑 CPU（同核线程中编号最小的）
    siblings: tuple[int, ...]
    node: int


def physical_cores(sys_root: Path = Path("/sys")) -> list[PhysicalCore]:
    """按 thread_siblings_list 识别物理核，每个物理核返回一项（含其 NUMA 节点）。"""
    cpu_dir = sys_root / "devices/system/cpu"
    node_of: dict[int, int] = {}
    for node in sorted((sys_root / "devices/system/node").glob("node[0-9]*")):
        for c in _parse_cpulist((node / "cpulist").read_text()):
            node_of[c] = int(node.name[4:])
    online = set(_parse_cpulist((cpu_dir / "online").read_text())) if (cpu_dir / "online").exists() else None
    cores: dict[tuple[int, ...], PhysicalCore] = {}
    for d in cpu_dir.glob("cpu[0-9]*"):
        cpu = int(d.name[3:])
        if online is not None and cpu not in online:
            continue
        sib_file = d / "topology/thread_siblings_list"
        sibs = tuple(_parse_cpulist(sib_file.read_text())) if sib_file.exists() else (cpu,)
        if sibs not in cores:
            first = min(sibs)
            cores[sibs] = PhysicalCore(cpu=first, siblings=sibs, node=node_of.get(first, 0))
    return sorted(cores.values(), key=lambda c: c.cpu)


def pick_cpus(n_cores: int, numa: str, cores: list[PhysicalCore] | None = None) -> tuple[list[int], list[int]]:
    """选 n_cores 个物理核：single = 全在一个 NUMA 节点；spread = 各节点均分。返回 (cpus, mems)。"""
    cores = physical_cores() if cores is None else cores
    if os.environ.get("VOLC_PRIMARY_EXECUTION"):
        allowed = os.sched_getaffinity(0)
        cores = [core for core in cores if core.cpu in allowed]
    by_node: dict[int, list[PhysicalCore]] = {}
    for c in cores:
        by_node.setdefault(c.node, []).append(c)
    if numa == "single":
        node, pool = max(by_node.items(), key=lambda kv: (len(kv[1]), -kv[0]))
        if len(pool) < n_cores:
            raise RuntimeError(f"单个 NUMA 节点最多 {len(pool)} 个物理核，档位要求 {n_cores}")
        return [c.cpu for c in pool[:n_cores]], [node]
    if numa == "spread":
        nodes = sorted(by_node)
        per, extra = divmod(n_cores, len(nodes))
        picked: list[int] = []
        for i, node in enumerate(nodes):
            want = per + (1 if i < extra else 0)
            if len(by_node[node]) < want:
                raise RuntimeError(f"NUMA 节点 {node} 只有 {len(by_node[node])} 个物理核，均分需要 {want}")
            picked += [c.cpu for c in by_node[node][:want]]
        return picked, nodes
    raise ValueError(f"未知 numa 模式 {numa!r}")


def cgroup_version() -> int | None:
    if (CGROUP_ROOT / "cgroup.controllers").exists():
        return 2
    if (CGROUP_ROOT / "memory").is_dir() and (CGROUP_ROOT / "cpuset").is_dir():
        return 1
    return None


def _write(path: Path, value: str) -> None:
    path.write_text(value)


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


@dataclass
class CgroupLimit:
    """一次被测运行的 cgroup。用法：with CgroupLimit(...) as cg: 由启动器把子进程写入 cg.procs_files()。"""

    name: str
    cpus: list[int]
    mems: list[int]
    memory_bytes: int
    version: int = field(default_factory=lambda: cgroup_version() or 0)
    _dirs: list[Path] = field(default_factory=list)
    _poll_peak: int = 0
    _stop: threading.Event = field(default_factory=threading.Event)

    def __enter__(self) -> "CgroupLimit":
        if os.geteuid() != 0:
            raise RuntimeError("设置 cgroup 需要 root")
        if self.version == 2:
            self._setup_v2()
        elif self.version == 1:
            self._setup_v1()
        else:
            raise RuntimeError("系统没有可用的 cgroup（v1 需要 memory 与 cpuset 控制器）")
        self._poller = threading.Thread(target=self._poll, daemon=True)
        self._poller.start()
        return self

    def _setup_v2(self) -> None:
        parent = CGROUP_ROOT / GROUP_PREFIX
        for ctl in ("+cpuset", "+memory"):
            try:
                _write(CGROUP_ROOT / "cgroup.subtree_control", ctl)
            except OSError:
                pass
        parent.mkdir(exist_ok=True)
        for ctl in ("+cpuset", "+memory"):
            _write(parent / "cgroup.subtree_control", ctl)
        d = parent / self.name
        d.mkdir()
        self._dirs = [d]
        _write(d / "cpuset.cpus", _format_cpulist(self.cpus))
        _write(d / "cpuset.mems", _format_cpulist(self.mems))
        _write(d / "memory.max", str(self.memory_bytes))
        if (d / "memory.swap.max").exists():
            _write(d / "memory.swap.max", "0")

    def _setup_v1(self) -> None:
        mem_parent = CGROUP_ROOT / "memory" / GROUP_PREFIX
        cs_root = CGROUP_ROOT / "cpuset"
        cs_parent = cs_root / GROUP_PREFIX
        mem_parent.mkdir(exist_ok=True)
        if not cs_parent.exists():
            cs_parent.mkdir()
        # v1 的 cpuset 子组须先有 cpus/mems 才能加进程；父组继承根组的全集
        for f in ("cpuset.cpus", "cpuset.mems"):
            if not (cs_parent / f).read_text().strip():
                _write(cs_parent / f, (cs_root / f).read_text().strip())
        md, cd = mem_parent / self.name, cs_parent / self.name
        md.mkdir()
        cd.mkdir()
        self._dirs = [md, cd]
        _write(cd / "cpuset.cpus", _format_cpulist(self.cpus))
        _write(cd / "cpuset.mems", _format_cpulist(self.mems))
        _write(md / "memory.limit_in_bytes", str(self.memory_bytes))
        if (md / "memory.memsw.limit_in_bytes").exists():
            _write(md / "memory.memsw.limit_in_bytes", str(self.memory_bytes))
        if (md / "memory.swappiness").exists():
            _write(md / "memory.swappiness", "0")

    def procs_files(self) -> list[str]:
        return [str(d / "cgroup.procs") for d in self._dirs]

    def _current(self) -> int | None:
        d = self._dirs[0]
        return _read_int(d / ("memory.current" if self.version == 2 else "memory.usage_in_bytes"))

    def _poll(self) -> None:
        while not self._stop.wait(0.2):
            cur = self._current()
            if cur is not None:
                self._poll_peak = max(self._poll_peak, cur)

    def stats(self) -> dict[str, Any]:
        d = self._dirs[0]
        if self.version == 2:
            peak = _read_int(d / "memory.peak")
            events = (d / "memory.events").read_text() if (d / "memory.events").exists() else ""
            m = re.search(r"^oom_kill (\d+)", events, re.M)
            oom = int(m.group(1)) if m else None
        else:
            peak = _read_int(d / "memory.max_usage_in_bytes")
            oc = (d / "memory.oom_control").read_text() if (d / "memory.oom_control").exists() else ""
            m = re.search(r"^oom_kill (\d+)", oc, re.M)
            oom = int(m.group(1)) if m else None
        return {"cgroup_version": self.version, "memory_limit_bytes": self.memory_bytes,
                "memory_peak_bytes": peak if peak is not None else self._poll_peak,
                "memory_peak_source": "kernel" if peak is not None else "poll_200ms",
                "oom_kill": oom, "cpus": self.cpus, "mems": self.mems}

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        for d in reversed(self._dirs):
            for _ in range(50):
                try:
                    d.rmdir()
                    break
                except OSError:
                    time.sleep(0.1)


# 启动器：把自身 PID 写入各 cgroup.procs，再 exec 目标命令（PID 不变，超时信号直接作用于目标进程）
_LAUNCHER = 'IFS=:; for f in $VB_CGROUP_PROCS; do echo $$ > "$f" || exit 97; done; unset IFS; exec "$@"'
PAGE_CACHE_RESIDUAL_LIMIT = 64 * 1024 ** 2    # 清理后残留超过 64 MiB 视为未隔离


def _files_under(paths: Sequence[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        out += [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else ([p] if p.is_file() else [])
    return out


def resident_bytes(paths: Sequence[Path]) -> int | None:
    """fincore 统计的页缓存驻留字节数；系统没有 fincore 时返回 None。"""
    files = [str(f) for f in _files_under(paths)]
    if not files:
        return 0
    total = 0
    try:
        for i in range(0, len(files), 256):
            r = subprocess.run(["fincore", "--bytes", "--noheadings", "--raw", "--output", "RES", *files[i:i + 256]],
                               capture_output=True, text=True, check=True)
            total += sum(int(x) for x in r.stdout.split())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None
    return total


def page_cache_storage_violations(paths: Sequence[Path]) -> list[str]:
    """Memory-backed files cannot be evicted and recharged like disk-backed cache."""
    errors = []
    for path in paths:
        try:
            fs = subprocess.run(["stat", "-f", "-c", "%T", "--", str(path)],
                                capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            errors.append(f"无法确认 {path} 的文件系统：{exc}")
            continue
        if fs in ("tmpfs", "ramfs"):
            errors.append(f"{path} 位于 {fs}，不能隔离文件页缓存；请重新准备到磁盘目录（如 /data/vecbench）")
    return errors


def evict_page_cache(paths: Sequence[Path]) -> dict[str, Any]:
    """逐文件 fsync + posix_fadvise(DONTNEED)，清掉这些文件的页缓存，返回清理前后的驻留字节数。"""
    storage_errors = page_cache_storage_violations(paths)
    before = resident_bytes(paths)
    for f in _files_under(paths):
        try:
            fd = os.open(f, os.O_RDONLY)
        except OSError:
            continue
        try:
            try:
                os.fsync(fd)
            except OSError:
                pass
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    after = resident_bytes(paths)
    return {"resident_before_bytes": before, "resident_after_bytes": after,
            "storage_errors": storage_errors,
            "isolated": False if storage_errors else (None if after is None else after <= PAGE_CACHE_RESIDUAL_LIMIT)}


def thread_env(n_cores: int) -> dict[str, str]:
    """Lance 计算与 IO 线程数设为档位核数（并记录）。"""
    return {"LANCE_CPU_THREADS": str(n_cores), "LANCE_IO_THREADS": str(n_cores),
            "OMP_NUM_THREADS": str(n_cores), "OPENBLAS_NUM_THREADS": str(n_cores)}


def run_limited(argv: Sequence[str], tier: dict[str, Any], *, env: dict[str, str] | None = None,
                timeout_s: float | None = None, allow_unlimited: bool = False,
                log_path: Path | None = None, evict_paths: Sequence[Path] = ()) -> dict[str, Any]:
    """在档位限制下运行 argv，返回退出码、墙钟、子进程 CPU 时间、峰值内存、OOM 与页缓存隔离情况。"""
    n = int(tier["physical_cores"])
    full_env = {**os.environ, **(env or {}), **thread_env(n)}
    cpus, mems = pick_cpus(n, tier.get("numa", "single"))
    limit: dict[str, Any] = {"physical_cores": n, "memory_gib": tier["memory_gib"], "cpus": cpus, "mems": mems}
    if evict_paths:
        limit["page_cache"] = evict_page_cache(evict_paths)
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    out = open(log_path, "ab") if log_path else subprocess.DEVNULL
    try:
        if allow_unlimited and (os.geteuid() != 0 or cgroup_version() is None):
            limit["limit"] = "none"
            proc = subprocess.run(list(argv), env=full_env, stdout=out, stderr=subprocess.STDOUT,
                                  timeout=timeout_s, check=False)
            stats: dict[str, Any] = {}
        else:
            name = f"{os.getpid()}_{int(time.time() * 1000)}"
            with CgroupLimit(name, cpus, mems, int(tier["memory_gib"] * 1024 ** 3)) as cg:
                launch = ["/bin/sh", "-c", _LAUNCHER, "vb-launch", *argv]
                try:
                    proc = subprocess.run(launch, env={**full_env, "VB_CGROUP_PROCS": ":".join(cg.procs_files())},
                                          stdout=out, stderr=subprocess.STDOUT, timeout=timeout_s, check=False)
                    timed_out = False
                except subprocess.TimeoutExpired:
                    proc, timed_out = None, True
                stats = cg.stats()
            limit["limit"] = "cgroup"
            if timed_out:
                return {"returncode": None, "status": "timeout", "wall_s": time.perf_counter() - t0,
                        **limit, **stats}
    finally:
        if log_path:
            out.close()
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    if proc.returncode == 97:
        raise RuntimeError("启动器未能把子进程加入 cgroup（cgroup.procs 写入失败）")
    status = "ok" if proc.returncode == 0 else ("oom" if stats.get("oom_kill") else "error")
    return {"returncode": proc.returncode, "status": status, "wall_s": time.perf_counter() - t0,
            "cpu_user_s": ru1.ru_utime - ru0.ru_utime, "cpu_sys_s": ru1.ru_stime - ru0.ru_stime,
            **limit, **stats}
