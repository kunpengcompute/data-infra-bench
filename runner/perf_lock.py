"""Performance lock contract evaluation.

This module is intentionally non-invasive: it records pass/warn/fail evidence in
result JSON, while the standalone scripts/ops/perf_lock_check.py can be used as the
hard preflight gate for official fair benchmark runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
from pathlib import Path
from typing import Any

try:
    from paths import resolve_data_path, resolve_sim_path
except Exception:  # pragma: no cover - defensive for script import contexts
    resolve_sim_path = None  # type: ignore[assignment]
    resolve_data_path = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = REPO_ROOT / "configs" / "perf_lock"
DEFAULT_PROFILE = "attribution"
SUSPICIOUS_IPC = 6.0


def _read_text(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return None


def _glob_count(pattern: str) -> int:
    try:
        return len(list(Path("/").glob(pattern.lstrip("/"))))
    except Exception:
        return 0


def _sha256(path: Path, max_bytes: int | None = None) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            remaining = max_bytes
            while True:
                if remaining is not None and remaining <= 0:
                    break
                chunk_size = 1024 * 1024 if remaining is None else min(1024 * 1024, remaining)
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
                if remaining is not None:
                    remaining -= len(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _resolve_path(p: str | None) -> Path | None:
    if not p:
        return None
    try:
        if resolve_sim_path is not None:
            return Path(resolve_sim_path(p))
    except Exception:
        pass
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def _resolve_data_file(p: str | None) -> Path | None:
    if not p:
        return None
    try:
        if resolve_data_path is not None:
            return Path(resolve_data_path(p))
    except Exception:
        pass
    return _resolve_path(p)


def load_profile(profile: str | None) -> dict[str, Any]:
    """Load a profile by name or JSON path."""
    name = profile or DEFAULT_PROFILE
    path = Path(name)
    if not path.suffix:
        path = PROFILE_DIR / f"{name}.json"
    elif not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    with path.open(encoding="utf-8") as f:
        doc = json.load(f)
    doc.setdefault("name", path.stem)
    doc["_path"] = str(path)
    return doc


def _governor() -> str:
    return _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") or "unknown"


def _turbo_state() -> str:
    candidates = [
        "/sys/devices/system/cpu/intel_pstate/no_turbo",
        "/sys/devices/system/cpu/cpufreq/boost",
        "/sys/devices/system/cpu/cpufreq/policy0/boost",
    ]
    vals = []
    for p in candidates:
        v = _read_text(p)
        if v is not None:
            vals.append(f"{Path(p).name}={v}")
    return ",".join(vals) if vals else "unknown"


def _swap_total_mb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("SwapTotal:"):
                return round(int(line.split()[1]) / 1024, 1)
    except Exception:
        pass
    return 0.0


def _thp_state() -> str:
    txt = _read_text("/sys/kernel/mm/transparent_hugepage/enabled")
    return txt or "unknown"


def _numa_nodes() -> int:
    return _glob_count("/sys/devices/system/node/node[0-9]*") or 1


def _ulimit_nofile() -> dict[str, int]:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    return {"soft": int(soft), "hard": int(hard)}


def _mem_total_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    except Exception:
        pass
    return None


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            low = line.lower()
            if low.startswith("model name") or low.startswith("cpu model"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def collect_lock_context(env_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collect low-cost OS/hardware/resource facts for the perf lock."""
    env = os.environ
    nofile = _ulimit_nofile()
    cpu_budget = env.get("PERF_LOCK_CPU_BUDGET")
    mem_gb = _mem_total_gb()
    logical = os.cpu_count() or 0
    budget_num = None
    try:
        budget_num = int(cpu_budget) if cpu_budget else None
    except ValueError:
        budget_num = None
    return {
        "arch": (env_meta or {}).get("arch") or platform.machine(),
        "hostname": (env_meta or {}).get("hostname") or platform.node(),
        "cpu_model": _cpu_model(),
        "cpu_logical": logical,
        "cpu_physical": (env_meta or {}).get("cpu_physical"),
        "mem_total_gb": (env_meta or {}).get("mem_total_gb") or mem_gb,
        "worker_mem_ratio_gb_per_cpu": (
            round(float(mem_gb) / budget_num, 3)
            if mem_gb and budget_num and budget_num > 0 else None
        ),
        "governor": _governor(),
        "turbo": _turbo_state(),
        "thp": _thp_state(),
        "page_size": os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else None,
        "swap_total_mb": _swap_total_mb(),
        "numa_nodes": _numa_nodes(),
        "numa_policy": env.get("PERF_LOCK_NUMA_POLICY"),
        "ray_lifecycle": env.get("PERF_LOCK_RAY_LIFECYCLE"),
        "cache_mode": env.get("PERF_LOCK_CACHE_MODE"),
        "virtualization": env.get("PERF_LOCK_VIRTUALIZATION"),
        "ulimit_nofile": nofile,
        "thread_env": {
            k: env.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "RAYON_NUM_THREADS",
                "TOKENIZERS_PARALLELISM",
            )
        },
    }


def input_fingerprint(
    task: dict[str, Any] | None,
    cluster_profile: dict[str, Any] | None = None,
    task_path: str | None = None,
) -> dict[str, Any]:
    """Build a lightweight input/workload fingerprint."""
    fp: dict[str, Any] = {}
    if task_path:
        p = _resolve_path(task_path)
        if p:
            fp["task_path"] = str(p)
            fp["task_json_sha256"] = _sha256(p)
    if not task:
        return fp
    inp = task.get("input") or {}
    cp = cluster_profile or {}
    fp.update({
        "task_id": task.get("task_id"),
        "input_kind": inp.get("kind"),
        "field": inp.get("field"),
        "rows_declared": inp.get("rows"),
        "bench_target_rows": cp.get("bench_target_rows") or cp.get("target_rows") or inp.get("target_rows"),
        "repeat_factor": cp.get("repeat_factor") or inp.get("repeat_factor"),
    })
    for key in ("manifest_path", "jsonl_mirror", "path"):
        raw = inp.get(key)
        if not raw:
            continue
        p = _resolve_data_file(str(raw))
        fp[key] = str(p) if p else raw
        if p and p.exists() and p.is_file():
            fp[f"{key}_sha256"] = _sha256(p)
            try:
                fp[f"{key}_bytes"] = p.stat().st_size
            except Exception:
                pass
    fp["pipeline_ops"] = [
        step.get("dj_ops") for step in (task.get("pipeline") or [])
        if isinstance(step, dict) and step.get("dj_ops")
    ]
    fp["pipeline_len"] = len(fp["pipeline_ops"])
    return fp


def _add(level: str, code: str, message: str, out: dict[str, list[dict[str, str]]]) -> None:
    out[level].append({"code": code, "message": message})


def _cluster_value(profile: dict[str, Any], key: str) -> Any:
    return profile.get(key)


def _check_cluster_profile(
    spec: dict[str, Any],
    cluster_profile: dict[str, Any],
    engine_id: str | None,
    out: dict[str, list[dict[str, str]]],
) -> None:
    for key, expected in (spec.get("required_cluster_profile") or {}).items():
        actual = _cluster_value(cluster_profile, key)
        if actual != expected:
            _add("violations", "cluster_profile_mismatch",
                 f"{key}={actual!r}, expected {expected!r}", out)

    if spec.get("require_ray_dj_cpu_budget_equal"):
        ray = cluster_profile.get("ray_num_cpus")
        dj = cluster_profile.get("dj_np")
        if engine_id == "daft_ray" and ray is None:
            _add("violations", "missing_ray_num_cpus", "fair_e2e requires ray_num_cpus", out)
        if engine_id and engine_id.startswith("datajuicer") and dj is None:
            _add("violations", "missing_dj_np", "fair_e2e requires dj_np", out)
        if ray is not None and dj is not None and ray != dj:
            _add("violations", "cpu_budget_mismatch",
                 f"ray_num_cpus={ray!r} != dj_np={dj!r}", out)

    if cluster_profile.get("open_tracer") is True and spec.get("name") == "fair_e2e":
        _add("violations", "dj_open_tracer_enabled", "open_tracer=true is forbidden for fair_e2e", out)


def _check_context(spec: dict[str, Any], ctx: dict[str, Any], out: dict[str, list[dict[str, str]]]) -> None:
    expected_threads = str(spec.get("expected_threads_per_proc", 1))
    thread_env = ctx.get("thread_env") or {}
    for key in spec.get("required_thread_env") or []:
        actual = thread_env.get(key)
        if actual != expected_threads:
            _add("violations", "thread_env_mismatch",
                 f"{key}={actual!r}, expected {expected_threads!r}", out)
    for key in spec.get("optional_thread_env") or []:
        actual = thread_env.get(key)
        if actual not in (None, expected_threads):
            _add("warnings", "optional_thread_env_mismatch",
                 f"{key}={actual!r}, expected {expected_threads!r} or unset", out)

    min_nofile = spec.get("min_ulimit_nofile")
    if min_nofile and (ctx.get("ulimit_nofile") or {}).get("soft", 0) < int(min_nofile):
        _add("violations", "ulimit_nofile_low",
             f"ulimit -n soft={(ctx.get('ulimit_nofile') or {}).get('soft')} < {min_nofile}", out)

    gov_spec = spec.get("governor") or {}
    required_gov = gov_spec.get("required")
    if required_gov and ctx.get("governor") == "unknown":
        _add("warnings", "governor_unknown", "CPU governor is not readable on this host", out)
    elif required_gov and ctx.get("governor") != required_gov:
        level = "violations" if gov_spec.get("level") == "fail" else "warnings"
        _add(level, "governor_not_locked",
             f"governor={ctx.get('governor')!r}, expected {required_gov!r}", out)
    if ctx.get("turbo") == "unknown":
        _add("warnings", "turbo_unknown", "turbo/boost state is not readable on this host", out)

    if (spec.get("swap") or {}).get("require_zero") and ctx.get("swap_total_mb", 0) > 0:
        level = "violations" if (spec.get("swap") or {}).get("level") == "fail" else "warnings"
        _add(level, "swap_enabled", f"swap_total_mb={ctx.get('swap_total_mb')}", out)
    elif ctx.get("swap_total_mb", 0) > 0:
        _add("warnings", "swap_present", f"swap_total_mb={ctx.get('swap_total_mb')}", out)

    numa_spec = spec.get("numa") or {}
    if numa_spec.get("require_policy_declared") and not ctx.get("numa_policy"):
        level = "violations" if numa_spec.get("level") == "fail" else "warnings"
        _add(level, "numa_policy_missing", "PERF_LOCK_NUMA_POLICY is not set", out)
    if ctx.get("numa_nodes", 1) > 1 and not ctx.get("numa_policy"):
        _add("warnings", "numa_unbound",
             f"numa_nodes={ctx.get('numa_nodes')} but no PERF_LOCK_NUMA_POLICY", out)

    if spec.get("ray_lifecycle_required") and not ctx.get("ray_lifecycle"):
        _add("violations", "ray_lifecycle_missing", "PERF_LOCK_RAY_LIFECYCLE is required", out)
    if spec.get("cache_mode_required") and not ctx.get("cache_mode"):
        _add("violations", "cache_mode_missing", "PERF_LOCK_CACHE_MODE is required", out)
    if not ctx.get("virtualization"):
        _add("warnings", "virtualization_unrecorded", "PERF_LOCK_VIRTUALIZATION is not set", out)


def _check_result(
    spec: dict[str, Any],
    result: dict[str, Any] | None,
    mode: str | None,
    out: dict[str, list[dict[str, str]]],
) -> None:
    if mode in set(spec.get("forbidden_modes") or []):
        _add("violations", "forbidden_instrumentation_mode",
             f"mode={mode!r} is forbidden for {spec.get('name')}", out)
    if not result:
        return
    metrics = result.get("metrics") or {}
    if result.get("status") != "ok":
        _add("violations", "run_status_not_ok", f"status={result.get('status')!r}", out)
    if spec.get("require_output_rows_positive"):
        out_rows = metrics.get("output_rows")
        if not isinstance(out_rows, (int, float)) or out_rows <= 0:
            _add("violations", "output_rows_not_positive", f"output_rows={out_rows!r}", out)


def evaluate_perf_lock(
    profile: str | None = None,
    *,
    cluster_profile: dict[str, Any] | None = None,
    task: dict[str, Any] | None = None,
    task_path: str | None = None,
    engine_id: str | None = None,
    mode: str | None = None,
    result: dict[str, Any] | None = None,
    env_meta: dict[str, Any] | None = None,
    lock_context: dict[str, Any] | None = None,
    env_only: bool = False,
) -> dict[str, Any]:
    """Return the perf_lock JSON block.

    env_only=True 只校验机器/环境层(线程锁、governor、swap、NUMA、ulimit 等),
    跳过 cluster_profile 与 result 校验。用于"本机是否具备公平主表资格"的纯 preflight,
    避免在没有跑批配置时误报 materialize_policy/timing_tier 缺失。
    """
    spec = load_profile(profile)
    cp = cluster_profile or {}
    ctx = lock_context or collect_lock_context(env_meta)
    budget = cp.get("ray_num_cpus") or cp.get("dj_np")
    if budget and ctx.get("worker_mem_ratio_gb_per_cpu") is None and ctx.get("mem_total_gb"):
        try:
            ctx["worker_mem_ratio_gb_per_cpu"] = round(float(ctx["mem_total_gb"]) / int(budget), 3)
        except Exception:
            pass
    issues: dict[str, list[dict[str, str]]] = {"violations": [], "warnings": []}
    if not env_only:
        _check_cluster_profile(spec, cp, engine_id, issues)
    _check_context(spec, ctx, issues)
    if not env_only:
        _check_result(spec, result, mode, issues)
    status = "fail" if issues["violations"] else ("warn" if issues["warnings"] else "pass")
    return {
        "profile": spec.get("name"),
        "profile_path": spec.get("_path"),
        "data_scale": spec.get("data_scale"),
        "status": status,
        "env_only": bool(env_only),
        "not_for_fair_e2e_total": bool(spec.get("not_for_fair_e2e_total")),
        "violations": issues["violations"],
        "warnings": issues["warnings"],
        "mode": mode or "timing",
        "cpu_budget": {
            "ray_num_cpus": cp.get("ray_num_cpus"),
            "dj_np": cp.get("dj_np"),
            "threads_per_proc": spec.get("expected_threads_per_proc"),
            "io_concurrency": (cp.get("concurrency_limits") or {}).get("io"),
        },
        "input_fingerprint": input_fingerprint(task, cp, task_path),
        "lock_context": ctx,
    }
