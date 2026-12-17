"""Per-process thread counts and busy cores of a launch's process tree (Linux /proc).

Ray concurrency, per-decoder threads and what each worker process actually uses are different numbers; this
sampler records the last two for every descendant of the launcher: peak OS threads, CPU seconds and busy cores
over its observed lifetime. It never changes scheduling. Interval-based, so processes shorter than one interval
can be missed; that limit is stated in the output.
"""
from __future__ import annotations

import os
import statistics
import threading
import time
from typing import Any

_TICK = os.sysconf("SC_CLK_TCK")


def _stat(pid: str) -> tuple[int, int, int] | None:
    """(ppid, utime+stime ticks, threads) from /proc/<pid>/stat."""
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            raw = f.read()
    except OSError:
        return None
    rest = raw[raw.rfind(")") + 2:].split()
    return int(rest[1]), int(rest[11]) + int(rest[12]), int(rest[17])


def _allowed(path: str) -> frozenset[int] | None:
    """Cpus_allowed_list of a process or thread (/proc/<pid>[/task/<tid>]/status)."""
    try:
        with open(f"{path}/status", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("Cpus_allowed_list:"):
                    cpus: set[int] = set()
                    for part in line.split(":", 1)[1].strip().split(","):
                        if part:
                            lo, _, hi = part.partition("-")
                            cpus.update(range(int(lo), int(hi or lo) + 1))
                    return frozenset(cpus)
    except (OSError, ValueError):
        return None
    return None


def _ranges(cpus: frozenset[int]) -> str:
    xs = sorted(cpus)
    if not xs:
        return ""
    out, start, prev = [], xs[0], xs[0]
    for x in xs[1:]:
        if x != prev + 1:
            out.append(f"{start}-{prev}" if start != prev else str(start))
            start = x
        prev = x
    out.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(out)


def _role(pid: str) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
    except OSError:
        return "?"
    if not argv:
        return "?"
    head = os.path.basename(argv[0])
    if head.startswith("ray::"):
        return head
    if "python" in head and len(argv) > 1:
        target = argv[2] if argv[1] == "-m" and len(argv) > 2 else os.path.basename(argv[1])
        return f"python:{target}"
    return head


class ProcessTreeSampler:
    def __init__(self, root_pid: int, interval_s: float = 2.0):
        self.root, self.interval = int(root_pid), float(interval_s)
        self.procs: dict[int, dict[str, Any]] = {}
        self.peak_processes = 0
        self.peak_threads = 0
        try:
            self.job_cpus: frozenset[int] | None = frozenset(os.sched_getaffinity(self.root))
        except OSError:
            self.job_cpus = None
        self.threads_checked = 0
        self.outside: list[dict[str, Any]] = []
        self.outside_threads = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="process-threads-sampler", daemon=True)

    def start(self) -> "ProcessTreeSampler":
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=10)
        self._sample(check_all=True)
        return self.summary()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def _check_affinity(self, pid: int, rec: dict[str, Any]) -> None:
        """Every thread of the process must be allowed only CPUs of the job's range (inheritance check)."""
        if self.job_cpus is None:
            return
        try:
            tids = os.listdir(f"/proc/{pid}/task")
        except OSError:
            return
        for tid in tids:
            allowed = _allowed(f"/proc/{pid}/task/{tid}")
            if allowed is None:
                continue
            self.threads_checked += 1
            rec.setdefault("allowed", set()).add(allowed)
            if not allowed <= self.job_cpus:
                self.outside_threads += 1
                if len(self.outside) < 20:
                    self.outside.append({"role": rec["role"], "pid": pid, "tid": int(tid),
                                         "allowed": _ranges(allowed)})

    def _sample(self, check_all: bool = False) -> None:
        now = time.time()
        stats = {}
        for name in os.listdir("/proc"):
            if name.isdigit():
                st = _stat(name)
                if st:
                    stats[int(name)] = st
        children: dict[int, list[int]] = {}
        for pid, (ppid, _, _) in stats.items():
            children.setdefault(ppid, []).append(pid)
        tree, stack = [], [self.root]
        while stack:
            pid = stack.pop()
            tree.append(pid)
            stack.extend(children.get(pid, []))
        threads_now = 0
        for pid in tree:
            if pid == self.root or pid not in stats:
                continue
            _, ticks, nthreads = stats[pid]
            rec = self.procs.get(pid)
            fresh = rec is None
            if rec is None:
                rec = self.procs[pid] = {"role": _role(str(pid)), "first_seen": now, "max_threads": 0}
            if fresh or check_all:
                self._check_affinity(pid, rec)
            rec.update(last_seen=now, cpu_s=ticks / _TICK)
            rec["max_threads"] = max(rec["max_threads"], nthreads)
            threads_now += nthreads
        self.peak_processes = max(self.peak_processes, len(tree) - 1)
        self.peak_threads = max(self.peak_threads, threads_now)

    def summary(self) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for rec in self.procs.values():
            groups.setdefault(rec["role"], []).append(rec)
        out = {}
        for role, recs in sorted(groups.items(), key=lambda kv: -sum(r.get("cpu_s", 0) for r in kv[1])):
            busy = [r["cpu_s"] / max(r["last_seen"] - r["first_seen"], self.interval) for r in recs]
            threads = [r["max_threads"] for r in recs]
            allowed = {a for r in recs for a in r.get("allowed", ())}
            out[role] = {"processes": len(recs), "cpu_s": round(sum(r["cpu_s"] for r in recs), 1),
                         "allowed_cpus": sorted(_ranges(a) for a in allowed)[:3],
                         "max_threads_per_process": {"max": max(threads), "median": statistics.median(threads)},
                         "busy_cores_per_process": {"max": round(max(busy), 2), "median": round(statistics.median(busy), 2)}}
        affinity = {"job_cpus": len(self.job_cpus) if self.job_cpus is not None else None,
                    "threads_checked": self.threads_checked, "threads_outside_job": self.outside_threads,
                    "outside_examples": self.outside,
                    "inherited": self.job_cpus is not None and self.threads_checked > 0 and self.outside_threads == 0}
        return {"interval_s": self.interval, "peak_processes": self.peak_processes, "peak_threads": self.peak_threads,
                "affinity": affinity, "by_role": out,
                "note": "OS threads and CPU time per descendant process; busy cores = CPU seconds / observed lifetime. "
                        "Processes living shorter than one interval may be missed. Ray concurrency and configured "
                        "decoder threads are recorded separately in launch.json. affinity: every thread of each "
                        "descendant process is checked against the job CPU range when the process is first seen "
                        "and again at the end."}
