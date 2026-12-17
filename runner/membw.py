#!/usr/bin/env python3
"""Memory bandwidth of the machine and of a running workload, and the per-core ratio (核宽比 = GB/s ÷ cores).

Two measurements, both on the same CPU set as the benchmark profile (cross_arch: 168 independent physical cores):

* capability(): what the machine can deliver. One worker per CPU, each pinned and first-touching its own arrays
  (so memory stays NUMA-local), runs read / write / copy kernels in lock-step; aggregate GB/s = bytes ÷ (last end −
  first start) of each repetition. Byte counting follows the STREAM convention: copy counts read + write.
* MemBwSampler: what a launch actually uses, from the memory-controller counters, sampled every second with
  ``perf stat -a -I``. Counters are host-wide: they include other work on the host (the idle background is recorded).

Counter units differ by platform and kernel (HiSilicon DDRC flux_rd/flux_wr, AMD UMC CAS commands, Intel IMC,
AMD DF data beats), so they are never assumed: capability() runs the read and write kernels under perf and derives
bytes-per-count from the known traffic, snapped to a power of two. Counters that are missing, not readable, or do not
calibrate are reported as unavailable and the workload is not sampled; the benchmark itself is never blocked.

    python -m runner.membw --profile cross_arch --out membw.json     # target machine, same cores as the baseline
    python -m runner.membw --cpus 16 --out membw.json                # smaller check: first 16 cores of the usual selection
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[1]
SYSFS_PMU = "/sys/bus/event_source/devices"
KERNELS = ("read", "write", "copy")
SNAP_TOLERANCE = 0.2
GB = 1e9


# ---------------------------------------------------------------- counter discovery

def _events_of(device: Path) -> set[str]:
    try:
        return {p.name for p in (device / "events").iterdir()}
    except OSError:
        return set()


def discover(sysfs: str = SYSFS_PMU, perf_names: Iterable[str] | None = None) -> dict[str, Any] | None:
    """Memory-controller read/write events of this host, first matching family wins; None when there are none."""
    root = Path(sysfs)
    devices = sorted(p for p in root.iterdir()) if root.is_dir() else []
    hisi = [d for d in devices if re.fullmatch(r"hisi_sccl\d+_ddrc\d+(_\d+)?", d.name)
            and {"flux_rd", "flux_wr"} <= _events_of(d)]
    if hisi:
        return {"family": "hisi_ddrc", "read": [f"{d.name}/flux_rd/" for d in hisi],
                "write": [f"{d.name}/flux_wr/" for d in hisi]}
    umc = [d for d in devices if re.fullmatch(r"amd_umc_\d+", d.name) and (d / "format" / "rdwrmask").exists()]
    if umc:                     # CAS commands: event 0x0a, rdwrmask 1 = read, 2 = write
        return {"family": "amd_umc", "read": [f"{d.name}/event=0x0a,rdwrmask=0x1/" for d in umc],
                "write": [f"{d.name}/event=0x0a,rdwrmask=0x2/" for d in umc]}
    imc = [d for d in devices if re.fullmatch(r"uncore_imc(_free_running)?_\d+", d.name)
           and {"cas_count_read", "cas_count_write"} <= _events_of(d)]
    if imc:
        return {"family": "intel_imc", "read": [f"{d.name}/cas_count_read/" for d in imc],
                "write": [f"{d.name}/cas_count_write/" for d in imc]}
    names = list(perf_names) if perf_names is not None else _perf_event_names()
    beats = sorted({n for n in names if re.fullmatch(r"(local|remote)_\w*(read|write)_data_beats_\w+", n)})
    if beats:                   # AMD data fabric (no UMC PMU in this kernel); names come from perf's event tables
        return {"family": "amd_df", "read": [n for n in beats if "_read_" in n],
                "write": [n for n in beats if "_write_" in n]}
    return None


def _perf_event_names() -> list[str]:
    try:
        out = subprocess.run(["perf", "list", "--raw-dump"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return out.split()


# ---------------------------------------------------------------- perf stat parsing

def parse_perf(text: str, interval: bool) -> list[tuple[float | None, str, float | None]]:
    """(timestamp or None, event, value or None) from `perf stat -x,` output; unsupported / uncounted -> None."""
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split(",")
        if interval:
            if len(fields) < 4:
                continue
            try:
                stamp = float(fields[0])
            except ValueError:
                continue
            value, event = fields[1], fields[3]
        else:
            if len(fields) < 3:
                continue
            stamp, value, event = None, fields[0], fields[2]
        try:
            number = float(value)
        except ValueError:
            number = None
        rows.append((stamp, event, number))
    return rows


def _event_key(event: str) -> str:
    return event.strip()


def totals(rows: Iterable[tuple[float | None, str, float | None]], events: Mapping[str, Iterable[str]]
           ) -> dict[str, float | None]:
    """Sum read and write counts; None for a direction when any of its events was not counted."""
    wanted = {kind: {_event_key(e) for e in evs} for kind, evs in events.items() if kind in ("read", "write")}
    out: dict[str, float | None] = {}
    for kind, names in wanted.items():
        values = [v for _, e, v in rows if _event_key(e) in names]
        out[kind] = None if not values or any(v is None for v in values) else sum(values)
    return out


def snap_unit(ratio: float | None, tolerance: float = SNAP_TOLERANCE) -> float | None:
    """Nearest power of two to the measured bytes-per-count, or None when it is not within tolerance."""
    if not ratio or ratio <= 0 or not math.isfinite(ratio):
        return None
    unit = 2.0 ** round(math.log2(ratio))
    return unit if abs(ratio / unit - 1) <= tolerance else None


class Perf:
    """`perf stat -a` over a window; with interval_ms set, one line per event per interval."""

    def __init__(self, events: Iterable[str], out_file: Path, interval_ms: int | None = None):
        self.out_file = Path(out_file)
        command = ["perf", "stat", "-a", "-x,", "-o", str(self.out_file)]
        if interval_ms:
            command += ["-I", str(interval_ms)]
        command += ["-e", ",".join(events)]
        self.command = command
        self.interval = bool(interval_ms)
        self.proc: subprocess.Popen | None = None
        self.started = None

    def start(self) -> "Perf":
        self.proc = subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, start_new_session=True)
        self.started = time.monotonic()
        return self

    def stop(self) -> tuple[list, str | None]:
        """Rows, and an error message when perf exited by itself (permission, unknown event, ...)."""
        assert self.proc is not None
        error = None
        if self.proc.poll() is not None:
            error = (self.proc.stderr.read() or b"").decode(errors="replace").strip()[-400:] or \
                f"perf exited with {self.proc.returncode}"
        else:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        try:
            text = self.out_file.read_text(errors="replace")
        except OSError:
            text = ""
        return parse_perf(text, self.interval), error


# ---------------------------------------------------------------- capability kernels

BLAS_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


def _worker(index: int, cpu: int, n: int, reps: int, nworkers: int, phase, rep_bar, times) -> None:
    os.sched_setaffinity(0, {cpu})
    for key in BLAS_ENV:        # one thread per worker: the read kernel is a BLAS dot
        os.environ[key] = "1"
    import numpy as np
    a = np.ones(n)
    b = np.empty(n)
    b.fill(0.0)                 # first touch from the pinned worker: pages land on its NUMA node
    phase.wait()                # ready
    for k, kernel in enumerate(KERNELS):
        phase.wait()            # go
        for r in range(reps):
            rep_bar.wait()
            t0 = time.monotonic()
            if kernel == "read":
                np.dot(a, a)    # one pass over a; the fastest single-core read among numpy reductions tried
            elif kernel == "write":
                b.fill(1.0)
            else:
                np.copyto(b, a)
            t1 = time.monotonic()
            slot = ((k * reps + r) * nworkers + index) * 2
            times[slot], times[slot + 1] = t0, t1
        phase.wait()            # done


def _kernel_bytes(kernel: str, n: int) -> dict[str, int]:
    return {"read": {"read": n * 8, "write": 0}, "write": {"read": 0, "write": n * 8},
            "copy": {"read": n * 8, "write": n * 8}}[kernel]


def run_kernels(cpus: list[int], array_mib: int, reps: int, events: Mapping[str, Any] | None,
                scratch: Path) -> dict[str, Any]:
    """Lock-step kernels on `cpus`, one pinned worker each; counters (if any) bracket each kernel."""
    ctx = mp.get_context("fork")
    n = array_mib * 1024 * 1024 // 8
    nworkers = len(cpus)
    phase = ctx.Barrier(nworkers + 1)
    rep_bar = ctx.Barrier(nworkers)
    times = ctx.RawArray("d", len(KERNELS) * reps * nworkers * 2)
    procs = [ctx.Process(target=_worker, args=(i, cpu, n, reps, nworkers, phase, rep_bar, times), daemon=True)
             for i, cpu in enumerate(cpus)]
    for p in procs:
        p.start()
    out: dict[str, Any] = {"workers": nworkers, "array_mib_per_worker": array_mib, "arrays_per_worker": 2, "reps": reps}
    try:
        phase.wait(timeout=600)
        for k, kernel in enumerate(KERNELS):
            perf = Perf([*events["read"], *events["write"]], scratch / f"perf_{nworkers}_{kernel}.txt").start() \
                if events else None
            if perf:
                time.sleep(0.3)
            t_window = time.monotonic()
            phase.wait(timeout=600)
            phase.wait(timeout=3600)
            t_window = time.monotonic() - t_window
            rows, perf_error = perf.stop() if perf else ([], None)
            per_rep = []
            for r in range(reps):
                base = (k * reps + r) * nworkers * 2
                starts = [times[base + 2 * i] for i in range(nworkers)]
                ends = [times[base + 2 * i + 1] for i in range(nworkers)]
                span = max(ends) - min(starts)
                moved = sum(_kernel_bytes(kernel, n).values()) * nworkers
                per_rep.append(moved / span / GB if span > 0 else None)
            valid = sorted(v for v in per_rep if v)
            entry = {"best_gbps": round(valid[-1], 2) if valid else None,
                     "median_gbps": round(valid[len(valid) // 2], 2) if valid else None,
                     "window_s": round(t_window + (0.3 if perf else 0), 3),
                     "expected_bytes": {d: v * nworkers * reps for d, v in _kernel_bytes(kernel, n).items()}}
            if events:
                entry["counts"] = totals(rows, events)
                if perf_error:
                    entry["perf_error"] = perf_error
            out[kernel] = entry
    finally:
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.kill()
    return out


def idle_counts(events: Mapping[str, Any], seconds: float, scratch: Path) -> dict[str, Any]:
    perf = Perf([*events["read"], *events["write"]], scratch / "perf_idle.txt").start()
    time.sleep(seconds)
    rows, error = perf.stop()
    out = {"seconds": seconds, "counts": totals(rows, events)}
    if error:
        out["perf_error"] = error
    return out


def calibrate(all_core: Mapping[str, Any], idle: Mapping[str, Any] | None) -> dict[str, Any]:
    """bytes-per-count for read (from the read kernel) and write (from the write kernel), idle background removed."""
    out: dict[str, Any] = {}
    for direction in ("read", "write"):
        kernel = all_core.get(direction) or {}
        count = (kernel.get("counts") or {}).get(direction)
        expected = (kernel.get("expected_bytes") or {}).get(direction)
        background = 0.0
        if idle and (idle.get("counts") or {}).get(direction) is not None and idle.get("seconds"):
            background = idle["counts"][direction] / idle["seconds"] * kernel.get("window_s", 0)
        net = count - background if count is not None else None
        ratio = expected / net if net and net > 0 and expected else None
        out[direction] = {"measured_bytes_per_count": round(ratio, 3) if ratio else None,
                          "unit_bytes": snap_unit(ratio)}
    out["ok"] = all(out[d]["unit_bytes"] for d in ("read", "write"))
    return out


def dimm_summary() -> dict[str, Any] | None:
    """Populated DIMMs from dmidecode (root). Peak = DIMMs × MT/s × data width, valid only with one DIMM per channel."""
    if not shutil.which("dmidecode"):
        return None
    try:
        text = subprocess.run(["dmidecode", "-t", "17"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    dimms = []
    for block in text.split("\n\n"):
        if "Memory Device" not in block:
            continue
        fields = dict(line.strip().split(": ", 1) for line in block.splitlines() if ": " in line)
        size = fields.get("Size", "")
        if not size or "No Module" in size or "Not Installed" in size:
            continue
        speed = re.match(r"(\d+)", fields.get("Configured Memory Speed", "") or fields.get("Speed", ""))
        width = re.match(r"(\d+)", fields.get("Data Width", ""))
        dimms.append({"size": size, "type": fields.get("Type"), "mts": int(speed.group(1)) if speed else None,
                      "data_width_bits": int(width.group(1)) if width else None})
    if not dimms:
        return None
    speeds = sorted({d["mts"] for d in dimms if d["mts"]})
    widths = sorted({d["data_width_bits"] for d in dimms if d["data_width_bits"]})
    peak = None
    if all(d["mts"] and d["data_width_bits"] for d in dimms):
        peak = round(sum(d["mts"] * 1e6 * d["data_width_bits"] / 8 for d in dimms) / GB, 1)
    return {"dimms": len(dimms), "types": sorted({str(d["type"]) for d in dimms}), "configured_mts": speeds,
            "data_width_bits": widths, "theoretical_peak_gbps_if_1dpc": peak,
            "note": "theoretical peak assumes one DIMM per channel (1DPC); with 2DPC the real peak is half"}


def capability(cpus: list[int], array_mib: int = 128, reps: int = 20, single_mib: int = 1024,
               single_reps: int = 5, idle_s: float = 5.0) -> dict[str, Any]:
    """Machine memory bandwidth on `cpus`, single-core bandwidth, and counter calibration for MemBwSampler."""
    events = discover() if shutil.which("perf") else None
    scratch = Path(tempfile.mkdtemp(prefix="membw_"))
    out: dict[str, Any] = {"cpus": len(cpus), "cpu_list": cpus, "kernels": list(KERNELS),
                           "convention": "copy counts read + write bytes (STREAM); write is a fill, read is dot(a, a) (one pass)",
                           "dimm": dimm_summary(), "counters": {"family": (events or {}).get("family"),
                                                                "events": events}}
    if not shutil.which("perf"):
        out["counters"]["unavailable"] = "perf not found"
    elif not events:
        out["counters"]["unavailable"] = "no memory-controller PMU found"
    try:
        idle = idle_counts(events, idle_s, scratch) if events else None
        if idle and idle.get("perf_error"):
            out["counters"]["unavailable"] = "perf failed: " + idle["perf_error"]
            events = None
            idle = None
        out["single_core"] = run_kernels(cpus[:1], single_mib, single_reps, None, scratch)
        out["all_cores"] = run_kernels(cpus, array_mib, reps, events, scratch)
        if events:
            cal = calibrate(out["all_cores"], idle)
            out["counters"]["calibration"] = cal
            if cal["ok"]:
                units = {d: cal[d]["unit_bytes"] for d in ("read", "write")}
                out["counters"]["idle_gbps"] = round(sum((idle["counts"][d] or 0) * units[d] for d in units)
                                                     / idle["seconds"] / GB, 2)
                copy = out["all_cores"]["copy"]
                if copy.get("counts") and all(copy["counts"].get(d) is not None for d in units):
                    out["all_cores"]["copy"]["dram_gbps_from_counters"] = round(
                        sum(copy["counts"][d] * units[d] for d in units) / copy["window_s"] / GB, 2)
            else:
                out["counters"]["unavailable"] = "counters did not calibrate against the known traffic"
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    cores = len(cpus)
    best = {k: (out["all_cores"].get(k) or {}).get("best_gbps") for k in KERNELS}
    out["gbps"] = best
    out["single_core_gbps"] = {k: (out["single_core"].get(k) or {}).get("best_gbps") for k in KERNELS}
    out["gbps_per_core"] = {k: round(v / cores, 3) if v else None for k, v in best.items()}
    out["headline"] = {"kernel": "copy", "gbps": best["copy"],
                       "gbps_per_core": out["gbps_per_core"]["copy"], "cores": cores}
    out["sampler"] = sampler_plan(out)
    return out


def sampler_plan(cap: Mapping[str, Any]) -> dict[str, Any] | None:
    """What MemBwSampler needs: events, calibrated units, and the machine's headline bandwidth for the headroom ratio."""
    counters = cap.get("counters") or {}
    cal = counters.get("calibration") or {}
    if not cal.get("ok") or not counters.get("events"):
        return None
    return {"family": counters["family"], "events": {d: counters["events"][d] for d in ("read", "write")},
            "unit_bytes": {d: cal[d]["unit_bytes"] for d in ("read", "write")},
            "idle_gbps": counters.get("idle_gbps"),
            # headroom compares counted DRAM traffic with the highest aggregate any kernel reached on this machine;
            # copy (the headline) is lower than write-only, so a write-heavy phase could otherwise exceed "capacity"
            "capability_gbps": max((v for v in (cap.get("gbps") or {}).values() if v), default=None)}


# ---------------------------------------------------------------- workload sampling

class MemBwSampler:
    """Host memory-controller traffic every second during a launch (perf stat -a -I 1000)."""

    def __init__(self, plan: Mapping[str, Any], out_file: Path, interval_ms: int = 1000):
        self.plan = plan
        self.perf = Perf([*plan["events"]["read"], *plan["events"]["write"]], out_file, interval_ms)

    def start(self) -> "MemBwSampler":
        self.perf.start()
        return self

    def stop(self) -> "MemBwSampler":
        self.rows, self.error = self.perf.stop()
        return self

    def summary(self, cores: int | None, bucket_s: float = 30.0) -> dict[str, Any]:
        return summarize_intervals(self.rows, self.plan, cores, self.error, bucket_s)


def summarize_intervals(rows: list, plan: Mapping[str, Any], cores: int | None, error: str | None = None,
                        bucket_s: float = 30.0) -> dict[str, Any]:
    names = {d: set(plan["events"][d]) for d in ("read", "write")}
    units = plan["unit_bytes"]
    by_stamp: dict[float, dict[str, float]] = {}
    broken = 0
    for stamp, event, value in rows:
        direction = next((d for d, evs in names.items() if event.strip() in evs), None)
        if direction is None or stamp is None:
            continue
        if value is None:
            broken += 1
            continue
        by_stamp.setdefault(stamp, {"read": 0.0, "write": 0.0})[direction] += value * units[direction]
    out: dict[str, Any] = {"family": plan.get("family"), "unit_bytes": units, "idle_gbps": plan.get("idle_gbps"),
                           "capability_gbps": plan.get("capability_gbps"), "cores": cores}
    if error:
        out["perf_error"] = error
    stamps = sorted(by_stamp)
    if not stamps:
        out["samples"] = 0
        return out
    series, previous = [], 0.0
    total = {"read": 0.0, "write": 0.0}
    for stamp in stamps:
        span = stamp - previous
        previous = stamp
        moved = by_stamp[stamp]
        total["read"] += moved["read"]
        total["write"] += moved["write"]
        if span > 0:
            series.append((stamp, (moved["read"] + moved["write"]) / span / GB))
    duration = stamps[-1]
    mean = (total["read"] + total["write"]) / duration / GB if duration > 0 else None
    rates = sorted(r for _, r in series)
    peak = rates[-1] if rates else None
    p95 = rates[min(len(rates) - 1, int(0.95 * len(rates)))] if rates else None
    timeline, start = [], 0.0
    while start < duration:
        window = [r for t, r in series if start < t <= start + bucket_s]
        if window:
            timeline.append({"t_s": start, "gbps": round(sum(window) / len(window), 2)})
        start += bucket_s
    out.update({"samples": len(series), "uncounted_samples": broken, "duration_s": round(duration, 1),
                "read_gb": round(total["read"] / GB, 1), "write_gb": round(total["write"] / GB, 1),
                "mean_gbps": round(mean, 2) if mean is not None else None,
                "p95_gbps": round(p95, 2) if p95 is not None else None,
                "peak_gbps": round(peak, 2) if peak is not None else None,
                "timeline": timeline,
                "note": "host-wide memory-controller traffic, includes other work on the host (see idle_gbps)"})
    if cores:
        out["mean_gbps_per_core"] = round(mean / cores, 3) if mean is not None else None
        out["peak_gbps_per_core"] = round(peak / cores, 3) if peak is not None else None
    if plan.get("capability_gbps") and peak:
        out["headroom_vs_peak"] = round(plan["capability_gbps"] / peak, 2)
        # The kernels ran on the same cores and counters, so a workload cannot truly exceed them: a peak above the
        # capability means the capability measurement was low.
        if peak > plan["capability_gbps"]:
            out["capability_below_peak"] = True
    return out


# ---------------------------------------------------------------- command line

def profile_cpus(profile: str) -> list[int]:
    sys.path.insert(0, str(ROOT))
    from runner.ray_profile import pinned_cpus, read_host, resolve_profile
    config = json.loads((ROOT / "configs/ray_profile.json").read_text())
    resolved = resolve_profile(read_host(), profile, config)
    cpus = pinned_cpus(resolved)
    if not cpus:
        raise ValueError(f"profile {profile} does not pin physical cores")
    return cpus


def count_cpus(count: int) -> list[int]:
    sys.path.insert(0, str(ROOT))
    from runner.ray_profile import read_topology, select_physical_cores
    return select_physical_cores(count, read_topology())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--profile", help="CPU set of this Ray profile (cross_arch for the baseline)")
    group.add_argument("--cpus", type=int, help="this many physical cores, chosen like the profiles do (dev checks)")
    ap.add_argument("--array-mib", type=int, default=128, help="per worker, two arrays (default 128)")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    cpus = profile_cpus(args.profile) if args.profile else count_cpus(args.cpus)
    result = capability(cpus, args.array_mib, args.reps)
    if args.profile:
        result["profile"] = args.profile
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: result.get(k) for k in ("headline", "gbps", "single_core_gbps")}, ensure_ascii=False))
    print("counters:", "ok" if result.get("sampler") else (result["counters"].get("unavailable") or "unavailable"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
