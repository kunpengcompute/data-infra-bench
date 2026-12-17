"""向量检索验收的执行：建索引 / 查询扫描 / 删索引（worker）与按版本、档位编排（orchestrate）。

worker 在被测版本的 Python 环境中运行，只依赖 lance、numpy、pyarrow 与本仓库的 truth 模块：
  python runner/vector_bench_run.py worker --op build|query|drop --spec spec.json --out result.json
编排器在每个 worker 外套资源档位（runner/vector_bench_resources.py），按 §3 的对比关系执行：
  IVF_RQ：V0 建 → V0 查 → 删；V1 建 → V1 查 → V2 查（复用 V1 的索引）→ 删
  IVF_PCA_RQ：V1 建 → V1 查 → V2 查 → 删
结果逐条追加到 results.jsonl，失败（不支持、OOM、超时、报错）同样落盘。
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

INDEX_NAME = "vec_idx"
VECTOR_COL = "vector"
RESULT_COLS = ["row_id", "doc_id", "lang", "article_id", "para_idx", "geometry"]


# ---------------------------------------------------------------------------
# worker：在被测版本环境内执行
# ---------------------------------------------------------------------------

def _thread_sve_vl() -> int | None:
    """本线程的 SVE 向量长度（字节）：prctl(PR_SVE_GET_VL = 51)，不支持 SVE 时返回 None。"""
    import ctypes

    try:
        r = ctypes.CDLL(None, use_errno=True).prctl(51, 0, 0, 0, 0)
    except (OSError, AttributeError):
        return None
    return (r & 0xFFFF) if r >= 0 else None


def native_lib_sha256() -> str | None:
    """已安装 lance 包内原生库的 sha256（不 import lance），用于核对与构建记录的 wheel 一致。"""
    import hashlib
    import importlib.util

    spec = importlib.util.find_spec("lance")
    if spec is None or not spec.submodule_search_locations:
        return None
    libs = sorted(p for d in spec.submodule_search_locations for p in Path(d).glob("lance*.so"))
    if not libs:
        return None
    h = hashlib.sha256()
    for p in libs:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def wheel_native_lib_sha256(wheel: str) -> str | None:
    """wheel 内 lance 原生库的 sha256，算法同 native_lib_sha256（按文件名排序，逐个哈希文件名与内容）。"""
    import hashlib
    import zipfile

    with zipfile.ZipFile(wheel) as z:
        names = sorted(n for n in z.namelist() if n.startswith("lance/") and n.count("/") == 1
                       and Path(n).name.startswith("lance") and n.endswith(".so"))
        if not names:
            return None
        h = hashlib.sha256()
        for n in names:
            h.update(Path(n).name.encode())
            h.update(z.read(n))
    return h.hexdigest()


def lance_env() -> dict[str, Any]:
    import lance
    from lance.dataset import LanceDataset, ScannerBuilder

    params = inspect.signature(LanceDataset.create_index).parameters
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "cpu part")):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    build_info = Path(sys.prefix) / "BUILD_INFO.json"
    sve = None
    if platform.machine() == "aarch64":
        feats = ""
        try:
            feats = next((l for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("Features")), "")
        except OSError:
            pass
        vl = Path("/proc/sys/abi/sve_default_vector_length")
        # SVE 距离表只在 HWCAP 有 sve 且向量长度为 32 字节时启用（feat/sve-dist-table 的 svcntb() == 32）。
        # 系统默认长度只作参考，门禁以本线程 prctl(PR_SVE_GET_VL) 的实际长度为准。
        sve = {"hwcap_sve": "sve" in feats.split(":", 1)[-1].split(),
               "default_vector_length_bytes": int(vl.read_text()) if vl.exists() else None,
               "thread_vector_length_bytes": _thread_sve_vl()}
    return {"lance_version": lance.__version__, "python": sys.executable, "machine": platform.machine(),
            "cpu": cpu, "sve": sve, "supports_pca": "pca" in params, "supports_progress": "progress_callback" in params,
            "supports_search_effort": "search_effort" in inspect.signature(ScannerBuilder.nearest).parameters,
            "native_lib_sha256": native_lib_sha256(),
            "build_info": json.loads(build_info.read_text()) if build_info.exists() else None,
            "threads_env": {k: os.environ.get(k) for k in ("LANCE_CPU_THREADS", "LANCE_IO_THREADS")}}


def _index_entry(ds: Any) -> dict[str, Any]:
    for entry in ds.list_indices():
        if entry.get("name") == INDEX_NAME:
            return entry
    raise RuntimeError(f"找不到索引 {INDEX_NAME}")


def _dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


FINGERPRINT_FULL_MAX_BYTES = 1 << 30      # 不超过该大小的索引文件做整文件 sha256
FINGERPRINT_PART_BYTES = 64 << 20         # 更大的文件只对首尾各这么多字节做 sha256，并标为部分指纹

# 已核对的 14.0.0-beta.15 源码：以下训练环节没有对外可控的种子，重建索引不能逐位复现
UNCONTROLLED_RANDOMNESS = [
    "IVF k-means：create_index 构造 KMeansParams 时不传 seed，取操作系统随机源（训练采样与初始化）",
    "RQ 随机旋转：直接取 rand::rng()",
]


def index_fingerprint(index_dir: Path) -> dict[str, Any]:
    """索引目录逐文件的大小与 sha256。用于区分各次构建的产物；UUID 不同本身不说明训练结果不同。"""
    import hashlib

    files = {}
    for f in sorted(x for x in index_dir.rglob("*") if x.is_file()):
        size = f.stat().st_size
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            if size <= FINGERPRINT_FULL_MAX_BYTES:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
                kind = "full"
            else:
                h.update(fh.read(FINGERPRINT_PART_BYTES))
                fh.seek(size - FINGERPRINT_PART_BYTES)
                h.update(fh.read(FINGERPRINT_PART_BYTES))
                kind = "head_tail"
        files[str(f.relative_to(index_dir))] = {"bytes": size, "sha256": h.hexdigest(), "kind": kind}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"files": files, "combined_sha256": combined,
            "complete": all(v["kind"] == "full" for v in files.values())}


def build_randomness(kwargs: dict[str, Any]) -> dict[str, Any]:
    """本次构建的随机性记录：可控种子取实际传入对象上的值；不可控环节如实列出。"""
    pca = kwargs.get("pca")
    seeds = None
    if pca is not None:
        seeds = {k: getattr(pca, k, None) for k in ("sampling_seed", "rotation_seed", "random_rotation", "sample_size")}
    return {"pca_seeds": seeds, "uncontrolled": UNCONTROLLED_RANDOMNESS, "bitwise_reproducible": False,
            "python_seed_covers_all": False}


def op_build(spec: dict[str, Any]) -> dict[str, Any]:
    import lance

    env = lance_env()
    idx = spec["index"]
    if idx.get("pca_dimension") and not env["supports_pca"]:
        return {"status": "unsupported", "reason": f"lance {env['lance_version']} 的 create_index 无 pca 参数", "env": env}
    ds = lance.dataset(spec["dataset"])
    kwargs: dict[str, Any] = {"num_partitions": idx["num_partitions"], "num_bits": idx["num_bits"],
                              "metric": idx.get("metric", "l2"), "replace": True, "name": INDEX_NAME}
    for opt in ("sample_rate", "max_iters"):
        if idx.get(opt) is not None:
            kwargs[opt] = idx[opt]
    if idx.get("pca_dimension"):
        from lance.indices import PcaParams

        kwargs["pca"] = PcaParams(dimension=int(idx["pca_dimension"]), **(idx.get("pca_params") or {}))
    events: list[dict[str, Any]] = []
    if env["supports_progress"]:
        def _cb(p: Any) -> None:
            events.append({k: getattr(p, k, None) for k in
                           ("event", "stage", "completed", "total", "unit", "elapsed_seconds")} | {"t": time.time()})
        kwargs["progress_callback"] = _cb
    t0 = time.perf_counter()
    ds.create_index(VECTOR_COL, "IVF_RQ", **kwargs)
    build_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    ds = lance.dataset(spec["dataset"])
    entry = _index_entry(ds)
    uuid = str(entry.get("uuid"))
    probe = np.load(spec["probe_query"])[0]
    ds.to_table(nearest={"column": VECTOR_COL, "q": probe, "k": 10, "nprobes": 1}, columns=["row_id", "_distance"])
    reopen_s = time.perf_counter() - t1
    index_dir = Path(spec["dataset"]) / "_indices" / uuid
    t2 = time.perf_counter()
    fingerprint = index_fingerprint(index_dir)          # 不计入构建时间
    return {"status": "ok", "build_s": build_s, "reopen_and_probe_s": reopen_s, "stages": stage_durations(events),
            "index_uuid": uuid, "index_bytes": _dir_bytes(index_dir),
            "index_fingerprint": fingerprint, "fingerprint_s": time.perf_counter() - t2,
            "randomness": build_randomness(kwargs),
            "index_entry": {k: str(v) for k, v in entry.items()}, "stage_events": events,
            "kwargs": {k: (_pca_dict(v) if k == "pca" else v) for k, v in kwargs.items() if k != "progress_callback"},
            "env": env}


def _pca_dict(pca: Any) -> dict[str, Any]:
    import dataclasses

    return dataclasses.asdict(pca) if dataclasses.is_dataclass(pca) else {"repr": str(pca)}


def stage_durations(events: list[dict[str, Any]]) -> dict[str, float]:
    """各构建阶段耗时：优先用版本自带的 elapsed_seconds，否则用 start/complete 回调的时间戳之差。"""
    start: dict[str, float] = {}
    out: dict[str, float] = {}
    for e in events:
        stage = str(e.get("stage"))
        if e.get("event") == "start":
            start[stage] = e["t"]
        elif e.get("event") == "complete":
            if e.get("elapsed_seconds") is not None:
                out[stage] = float(e["elapsed_seconds"])
            elif stage in start:
                out[stage] = e["t"] - start[stage]
    return out


def op_drop(spec: dict[str, Any]) -> dict[str, Any]:
    import datetime

    import lance

    ds = lance.dataset(spec["dataset"])
    had = any(e.get("name") == INDEX_NAME for e in ds.list_indices())
    if had:
        ds.drop_index(INDEX_NAME)
    # 构建失败时没有提交的索引，也要清掉其残留文件
    stats = lance.dataset(spec["dataset"]).cleanup_old_versions(
        older_than=datetime.timedelta(seconds=0), delete_unverified=True)
    return {"status": "ok", "dropped": had,
            "cleanup": {k: getattr(stats, k, None) for k in ("bytes_removed", "old_versions")}}


def _percentiles(vals: list[float], ps=(5, 50, 95, 99)) -> dict[str, float]:
    if not vals:
        return {}
    a = np.asarray(vals, dtype=np.float64)
    out = {f"p{p}": float(np.percentile(a, p)) for p in ps}
    out.update(mean=float(a.mean()), max=float(a.max()))
    return out


def _evict(dataset: str) -> dict[str, Any]:
    from runner.vector_bench_resources import evict_page_cache

    return evict_page_cache([Path(dataset)])


PROBE_MODES = ("fixed", "dynamic")
LATENCY_CHECK_MIN_QUERIES = 5      # 单遍内累计至少这么多条后，才按平均时延判断是否超上限


def probe_param(probe: dict[str, Any]) -> float:
    """测量点的扫描参数：固定模式为 nprobes，动态模式为 search_effort。"""
    return probe["nprobes"] if probe["mode"] == "fixed" else probe["search_effort"]


_COUNT_RE = None


def parse_partitions_searched(plan: str) -> tuple[float | None, bool]:
    """从 analyze_plan 文本取 ANNSubIndex 节点的 partitions_searched（多个 delta 求和）。

    返回 (值, 是否精确)。Lance 对 ≥1000 的计数用 "1.02 K" 形式显示，此时只能取近似值；
    计划中没有 ANNSubIndex 节点（未走向量索引）时返回 (None, False)。
    """
    import re

    global _COUNT_RE
    if _COUNT_RE is None:
        _COUNT_RE = re.compile(r"partitions_searched=([0-9.]+)(?: ?([KMB]))?")
    total, exact, seen = 0.0, True, False
    for line in plan.splitlines():
        if "ANNSubIndex" not in line:
            continue
        for num, unit in _COUNT_RE.findall(line):
            seen = True
            total += float(num) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[unit]
            exact = exact and not unit
    return (total if seen else None), (exact and seen)


class Searcher:
    """一次检索的参数组装。

    固定模式传 nprobes：Lance 把最少、最多探测分区数都设为该值，不做自适应，也不扩探。
    动态模式传 minimum_nprobes（不设 maximum_nprobes）与 search_effort：Lance 按查询到各分区中心的距离
    自选初始分区数（search_effort=0.5 即 Lance 默认），过滤后不足 k 条时逐条查询继续扩探。
    结果列显式包含 _distance（不显式给出时 Lance 每条查询都打弃用警告，日志写入会混进时延）。
    """

    def __init__(self, ds: Any, refine_factor: int | None, dynamic_min_nprobes: int = 1):
        self.ds, self.refine, self.dyn_min = ds, refine_factor, int(dynamic_min_nprobes)

    def kwargs(self, q: np.ndarray, k: int, probe: dict[str, Any], flt: str | None,
               columns: list[str]) -> dict[str, Any]:
        nearest: dict[str, Any] = {"column": VECTOR_COL, "q": q, "k": k}
        if probe["mode"] == "fixed":
            nearest["nprobes"] = int(probe["nprobes"])
        elif probe["mode"] == "dynamic":
            nearest.update(minimum_nprobes=self.dyn_min, search_effort=float(probe["search_effort"]))
        else:
            raise ValueError(f"未知探测模式 {probe['mode']}")
        if self.refine:
            nearest["refine_factor"] = self.refine
        cols = list(columns) + ([] if "_distance" in columns else ["_distance"])
        kw: dict[str, Any] = {"nearest": nearest, "columns": cols}
        if flt:
            kw.update(filter=flt, prefilter=True)
        return kw

    def run(self, q: np.ndarray, k: int, probe: dict[str, Any], flt: str | None, columns: list[str]) -> Any:
        return self.ds.to_table(**self.kwargs(q, k, probe, flt, columns))

    def partitions_searched(self, q: np.ndarray, k: int, probe: dict[str, Any], flt: str | None) -> tuple[float | None, bool]:
        return parse_partitions_searched(self.ds.scanner(**self.kwargs(q, k, probe, flt, ["row_id"])).analyze_plan())


def _over_cap(lat: list[float], cap_s: float | None, *, complete: bool = False) -> bool:
    """计时遍内的时延上限判断：累计满 LATENCY_CHECK_MIN_QUERIES 条后逐条判断；一遍测完时（含末条）无论条数都判断。"""
    if not cap_s or not lat or (len(lat) < LATENCY_CHECK_MIN_QUERIES and not complete):
        return False
    return float(np.mean(lat)) > cap_s


def latency_exceeded(point: dict[str, Any], cap_s: float | None = None) -> bool:
    """测量点是否超时延上限：被中止，或检索遍 / 端到端遍的平均时延超过上限（上限缺省取点内记录的值）。"""
    if point.get("aborted"):
        return True
    cap_s = point.get("latency_cap_s") if cap_s is None else cap_s
    if not cap_s:
        return False
    return any((point.get(key) or {}).get("mean", 0.0) > cap_s
               for key in ("search_latency_s", "end_to_end_latency_s"))


def short_is_failure(point: dict[str, Any]) -> bool:
    """结果不足是否算正确性失败：动态模式下 Lance 保证扩探，任何不足都是失败；
    固定模式只有已探测全部分区仍不足才是失败，部分分区下的不足是 ANN 覆盖不够，已体现在召回里。"""
    return point.get("probe_mode", "fixed") == "dynamic" or bool(point.get("all_partitions"))


def evaluate_point(searcher: Searcher, queries: np.ndarray, gt_ids: np.ndarray, cond: dict[str, Any],
                   k: int, probe: dict[str, Any], *, warmup: int, cold: bool, full: bool, dataset: str,
                   num_partitions: int, latency_cap_s: float | None = None) -> dict[str, Any]:
    """一个 (k, 条件, 探测参数) 测量点。

    检索遍：每条查询只返回 row_id 与 _distance，测检索时延与召回，并核对返回条数。
    统计遍（不计时）：逐条 analyze_plan，取 Lance 实际探测的分区数；取不到记为不可观测。
    full=True 时另做一遍端到端遍：返回业务列，测端到端时延并逐行核对过滤条件。各遍分别执行；
    cold=True 时每遍开始前清掉本数据集的页缓存，否则每遍开始前在受限组内预热 warmup 条。
    任一计时遍的累计平均时延超过 latency_cap_s 即记 aborted（检索遍 latency_cap、端到端遍 latency_cap_end_to_end），
    不再做后续各遍：满 LATENCY_CHECK_MIN_QUERIES 条后逐条判断，一遍测完时含末条再判断一次。
    """
    from runner.vector_bench_truth import recall_at_k, row_satisfies

    flt = cond["filter"]
    fixed = probe["mode"] == "fixed"

    def prepare_pass(cols: list[str]) -> dict[str, Any] | None:
        if cold:
            return _evict(dataset)
        for q in queries[:warmup]:
            searcher.run(q, k, probe, flt, cols)
        return None

    evicted = [prepare_pass(["row_id"])]
    search_s, recalls = [], []
    short = 0
    expect = min(k, cond["rows"])
    search_cpu = 0.0
    aborted = None
    unranked_q = unranked_rows = 0
    for qi, q in enumerate(queries):
        c0, t0 = time.process_time(), time.perf_counter()   # process_time 含 Lance 各线程的 CPU
        r = searcher.run(q, k, probe, flt, ["row_id"])
        search_s.append(time.perf_counter() - t0)
        search_cpu += time.process_time() - c0
        ids = r.column("row_id").to_pylist()
        recalls.append(recall_at_k(ids, gt_ids[qi], k))
        if len(ids) < expect:
            short += 1
        # 过滤命中不超过 k 行时，动态模式的 Lance 直接返回未搜到的命中行，_distance 为无穷大（不排序）
        if "_distance" in r.column_names:
            n_inf = int(np.isinf(r.column("_distance").to_numpy(zero_copy_only=False)).sum())
            unranked_rows += n_inf
            unranked_q += bool(n_inf)
        if _over_cap(search_s, latency_cap_s, complete=qi + 1 == len(queries)):
            aborted = "latency_cap"
            break
    done = len(search_s)
    out = {"k": k, "condition": cond["id"], "probe_mode": probe["mode"], "param": probe_param(probe),
           "nprobes": probe["nprobes"] if fixed else None,
           "search_effort": None if fixed else probe["search_effort"],
           "all_partitions": fixed and probe["nprobes"] >= num_partitions,
           "queries": len(queries), "queries_done": done, "aborted": aborted, "latency_cap_s": latency_cap_s,
           "cold": cold, "full": full,
           "recall_mean": float(np.mean(recalls)), "recall": _percentiles(recalls, (5, 50, 95)),
           "search_latency_s": _percentiles(search_s), "qps_single": done / sum(search_s),
           "search_cpu_s_per_query": search_cpu / max(done, 1), "queries_short_result": short,
           "queries_with_unranked_rows": unranked_q, "unranked_rows": unranked_rows, "_recalls": recalls}
    if aborted:
        if cold:
            out["page_cache_evictions"] = evicted
        return out
    parts, exact, no_index = [], True, 0
    for q in queries:
        v, ex = searcher.partitions_searched(q, k, probe, flt)
        if v is None:
            no_index += 1
        else:
            parts.append(v)
            exact = exact and ex
    out["partitions_searched"] = (_percentiles(parts, (50, 95)) | {"exact": exact, "observable_queries": len(parts)}
                                  if parts else None)
    out["queries_without_ann_index"] = no_index
    if full:
        evicted.append(prepare_pass(RESULT_COLS))
        e2e_s: list[float] = []
        bad_rows = e2e_short = 0
        for qi, q in enumerate(queries):
            t1 = time.perf_counter()
            tbl = searcher.run(q, k, probe, flt, RESULT_COLS)
            e2e_s.append(time.perf_counter() - t1)
            if tbl.num_rows < expect:
                e2e_short += 1
            if cond["spec"]:
                for lang, art, xy in zip(tbl.column("lang").to_pylist(), tbl.column("article_id").to_pylist(),
                                         tbl.column("geometry").to_pylist()):
                    if not row_satisfies(cond["spec"], lang, art, xy["x"], xy["y"]):
                        bad_rows += 1
            if _over_cap(e2e_s, latency_cap_s, complete=qi + 1 == len(queries)):
                out["aborted"] = "latency_cap_end_to_end"
                break
        out.update(end_to_end_latency_s=_percentiles(e2e_s), end_to_end_queries_done=len(e2e_s),
                   rows_violating_filter=bad_rows, end_to_end_queries_short_result=e2e_short)
    if cold:
        out["page_cache_evictions"] = evicted
    return out


def concurrent_qps(searcher: Searcher, queries: np.ndarray, k: int, probe: dict[str, Any], flt: str | None,
                   workers: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda q: searcher.run(q, k, probe, flt, ["row_id"]), queries))
    wall = time.perf_counter() - t0
    return {"concurrency": workers, "qps": len(queries) / wall, "wall_s": wall}


def point_reaches_target(point: dict[str, Any], target: float, latency_cap_s: float | None = None) -> bool:
    """测量点是否达标：先判时延（超上限即不达标），再判正确性（违反过滤、按模式算失败的结果不足），最后判召回。"""
    if latency_exceeded(point, latency_cap_s) or point.get("rows_violating_filter", 0):
        return False
    if short_is_failure(point) and (point.get("queries_short_result", 0)
                                    or point.get("end_to_end_queries_short_result", 0)):
        return False
    return point["recall_mean"] >= target


def probe_sweep(evaluate, grid: list[int], target: float, cap: int, latency_cap_s: float) -> dict[str, Any]:
    """固定模式：按网格扫描 nprobes，网格内每个点都测（保留完整召回曲线）；首次达标时在前一网格点与当前点之间
    二分找最小达标值；网格内未达标则按 2 倍继续，最多到全部分区。任一点（含二分补测点）超时延上限即停止，
    不再评估新的参数；补测点超限时保留已测的达标点。

    evaluate(n) 返回含 recall_mean 与 search_latency_s.mean 的记录（同一 n 只评估一次）。
    stop_reason 为未找到达标点的原因；curve_stop_reason 为曲线提前结束的原因（无则为 None）。
    """
    points: dict[int, dict[str, Any]] = {}

    def ev(n: int) -> dict[str, Any]:
        if n not in points:
            points[n] = evaluate(n)
        return points[n]

    def ok(n: int) -> bool:
        return point_reaches_target(ev(n), target, latency_cap_s)

    def bisect(lo: int, hi: int) -> tuple[int, bool]:
        """lo 未达标（或 0），hi 已测且达标。补测点超时延上限即停止补测、保留 hi，并返回停止信号。"""
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if latency_exceeded(ev(mid), latency_cap_s):
                return hi, True
            if ok(mid):
                hi = mid
            else:
                lo = mid
        return hi, False

    grid = sorted({min(n, cap) for n in grid})
    prev, found, stop = 0, None, None
    for n in grid:
        if latency_exceeded(ev(n), latency_cap_s):
            stop = "latency_cap"
            break
        if found is None:
            if ok(n):
                found, cut = bisect(prev, n)
                if cut:
                    stop = "latency_cap"
                    break
            else:
                prev = n
    n = grid[-1]
    while found is None and stop is None:
        if n >= cap:
            stop = "reached_num_partitions"
            break
        nxt = min(n * 2, cap)
        if latency_exceeded(ev(nxt), latency_cap_s):
            stop = "latency_cap"
        elif ok(nxt):
            found, cut = bisect(n, nxt)
            stop = "latency_cap" if cut else None
        n = nxt
    return {"points": [points[k] for k in sorted(points)], "min_param_for_target": found,
            "reached_target": found is not None, "stop_reason": None if found is not None else stop,
            "curve_stop_reason": "latency_cap" if stop == "latency_cap" else None}


def effort_sweep(evaluate, grid: list[float], target: float, latency_cap_s: float) -> dict[str, Any]:
    """动态模式：按 search_effort 网格从小到大逐点评估（保留完整召回曲线），取首个达标点；超时延上限即停止。

    search_effort 越大初始探测分区越多（Lance 保证单调），网格之间不做二分。
    """
    points: list[dict[str, Any]] = []
    found, stop = None, None
    for e in sorted(set(float(x) for x in grid)):
        r = evaluate(e)
        points.append(r)
        if latency_exceeded(r, latency_cap_s):
            stop = "latency_cap"
            break
        if found is None and point_reaches_target(r, target, latency_cap_s):
            found = e
    return {"points": points, "min_param_for_target": found, "reached_target": found is not None,
            "stop_reason": None if found is not None else (stop or "grid_exhausted"), "curve_stop_reason": stop}


def _fallback_param(points: list[dict[str, Any]]) -> Any:
    """未达标时最终测量用的参数：未超时延上限的点里召回最高者（并列取参数较小者）；全部超限则取最小参数。"""
    ok = [p for p in points if not latency_exceeded(p)]
    if not ok:
        return min(p["param"] for p in points)
    return max(ok, key=lambda p: (p["recall_mean"], -p["param"]))["param"]


def op_query(spec: dict[str, Any]) -> dict[str, Any]:
    """对每个 (探测模式, k, 条件)：用冻结的分层扫描子集扫描探测参数找达标点，再在该点用全部查询测一次。

    扫描子集取 queries_sweep_order.npy 的前 sweep_queries 个（按语言分层交错，任意前缀都与全集语言分布一致）。
    最终测量只做一次，不在框架层整批放大参数重测；全量达标只证明"该参数在全量查询上达标"（已验证达标点），
    不证明它是全量查询的最小参数。
    """
    import lance

    env = lance_env()
    ds = lance.dataset(spec["dataset"])
    _index_entry(ds)
    modes = list(spec.get("probe_modes") or ["fixed"])
    if "dynamic" in modes and not env["supports_search_effort"]:
        return {"status": "unsupported", "env": env,
                "reason": f"lance {env['lance_version']} 的 nearest 无 search_effort 参数，不能测动态模式"}
    queries = np.load(spec["queries"])
    order = np.load(spec["sweep_order"])
    if sorted(order.tolist()) != list(range(len(queries))):
        raise RuntimeError("queries_sweep_order.npy 不是查询集的一个排列")
    n_sweep = min(int(spec.get("sweep_queries") or len(queries)), len(queries))
    sweep_idx = order[:n_sweep]
    conds = json.loads(Path(spec["conditions"]).read_text())["conditions"]
    searcher = Searcher(ds, spec.get("refine_factor"), spec.get("dynamic_minimum_nprobes", 1))
    target = float(spec["recall_target"])
    cap_s = float(spec["latency_cap_s"])
    nparts = int(spec["num_partitions"])

    def finish(r: dict[str, Any]) -> dict[str, Any]:
        r["recall_below_target_frac"] = float(np.mean(np.asarray(r.pop("_recalls")) < target))
        return r

    def probe_of(mode: str, v: Any) -> dict[str, Any]:
        return {"mode": "fixed", "nprobes": int(v)} if mode == "fixed" else {"mode": "dynamic", "search_effort": float(v)}

    sweeps = []
    for mode in modes:
        for k in spec["k"]:
            for cond in conds:
                gt = np.load(Path(spec["truth_dir"]) / f"{cond['id']}.npz")["ids"]
                if gt.shape[0] != len(queries) or gt.shape[1] < k:
                    raise RuntimeError(f"{cond['id']} 真值形状 {gt.shape} 与查询数 {len(queries)} / k={k} 不符")

                def evaluate(v: Any, _k=k, _c=cond, _gt=gt, _m=mode) -> dict[str, Any]:
                    return finish(evaluate_point(searcher, queries[sweep_idx], _gt[sweep_idx], _c, _k, probe_of(_m, v),
                                                 warmup=spec["warmup"], cold=spec["cold"], full=False,
                                                 dataset=spec["dataset"], num_partitions=nparts, latency_cap_s=cap_s))

                if mode == "fixed":
                    sw = probe_sweep(evaluate, spec["nprobes_grid"], target, nparts, cap_s)
                else:
                    sw = effort_sweep(evaluate, spec["search_effort_grid"], target, cap_s)
                chosen = sw["min_param_for_target"]
                if chosen is None:
                    chosen = _fallback_param(sw["points"])
                probe = probe_of(mode, chosen)
                final = finish(evaluate_point(searcher, queries, gt, cond, k, probe, warmup=spec["warmup"],
                                              cold=spec["cold"], full=True, dataset=spec["dataset"],
                                              num_partitions=nparts, latency_cap_s=cap_s))
                final["concurrent"] = (None if latency_exceeded(final)
                                       else concurrent_qps(searcher, queries, k, probe, cond["filter"], spec["concurrency"]))
                sw["final_reached_target"] = point_reaches_target(final, target, cap_s)
                sweeps.append({"probe_mode": mode, "param_name": "nprobes" if mode == "fixed" else "search_effort",
                               "k": k, "condition": cond["id"], "sweep_queries": n_sweep, **sw, "final": final})
    return {"status": "ok", "env": env, "num_partitions": nparts, "sweeps": sweeps}


def worker_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=["build", "query", "drop", "env"], required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text())
    try:
        res = {"build": op_build, "query": op_query, "drop": op_drop, "env": lambda s: {"status": "ok", **lance_env()}}[a.op](spec)
    except Exception as exc:  # 失败同样落盘
        import traceback

        res = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, default=str) + "\n")
    return 0 if res.get("status") in ("ok", "unsupported") else 1


# ---------------------------------------------------------------------------
# 编排：在编排器所在环境运行
# ---------------------------------------------------------------------------

def index_configs(matrix: dict[str, Any], num_partitions: int) -> list[dict[str, Any]]:
    out = []
    for pca in [None] + list(matrix["pca_dimensions"]):
        for b in matrix["num_bits"]:
            out.append({"index_type": "IVF_RQ", "num_bits": b, "num_partitions": num_partitions,
                        "metric": matrix["metric"], "pca_dimension": pca, **(matrix.get("index_extra") or {})})
    return out


def config_id(c: dict[str, Any]) -> str:
    return f"IVF_RQ_b{c['num_bits']}" + (f"_pca{c['pca_dimension']}" if c["pca_dimension"] else "")


def plan_steps(builds_on_machine: list[str], builds_cfg: dict[str, Any], pythons: dict[str, str],
               cfg: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """该索引配置的 (建索引版本, 查询版本列表)。不在本机或未给 Python 的版本跳过。"""
    need = "PCA" if cfg["pca_dimension"] else "IVF_RQ"
    steps = []
    for b in builds_on_machine:
        bc = builds_cfg.get(b, {"features": ["IVF_RQ", "PCA"]})
        if b not in pythons or bc.get("query_only_reuses") or need not in bc["features"]:
            continue
        readers = [b] + [r for r in builds_on_machine if r in pythons
                         and builds_cfg.get(r, {}).get("query_only_reuses") == b]
        steps.append((b, readers))
    return steps


def step_failures(rec: dict[str, Any], *, dev_mode: bool) -> list[str]:
    """按报告同一判定（judge_target）列出一条结果记录的失败：步骤失败、资源未生效、缓存隔离未确认、
    正确性不通过。召回未达 90% 是结果，不是失败。开发模式下"开发模式 / 无资源限制"不计为失败。"""
    from runner.vector_bench_report import execution_reasons, judge_target

    st, rs = rec["result"].get("status"), rec["resource"].get("status")
    tag = f"{rec['config']}/{rec['op']}/{rec['build']}/{rec['tier']}/构建{rec.get('build_repeat_id', 0)}"
    if st not in ("ok", "unsupported") or rs != "ok":
        return [f"{tag}: 步骤 {st} / 资源 {rs}"]
    if rec["op"] == "query" and st == "unsupported":    # 查询步骤不得静默缺测某种探测模式
        return [f"{tag}: 查询不支持：{rec['result'].get('reason')}"]
    out = []
    waived = {"开发模式", "无资源限制"} if dev_mode else set()
    if rec["op"] != "query" and st == "ok":
        bad = [x for x in execution_reasons({**rec, "dev_mode": dev_mode}) if x not in waived]
        return [f"{tag}: {'、'.join(bad)}"] if bad else []
    if rec["op"] == "query":
        for sw in rec["result"]["sweeps"]:
            j = judge_target({**rec, "dev_mode": dev_mode}, sw)
            bad = [x for x in j["exec_reasons"] if x not in waived] + j["correct_reasons"]
            if bad:
                out.append(f"{tag} k={sw['k']} {sw['condition']}: {'、'.join(bad)}")
    return out


def orchestrate(*, work_dir: Path, task: dict[str, Any], cfg: dict[str, Any], machine: str,
                pythons: dict[str, str], tiers: list[str], build_tier: str, allow_unlimited: bool,
                cold: bool, out_dir: Path, only_configs: list[str] | None = None) -> Path:
    from runner.vector_bench_resources import run_limited

    out_dir.mkdir(parents=True, exist_ok=True)
    results = out_dir / "results.jsonl"
    logs = out_dir / "logs"
    logs.mkdir(exist_ok=True)
    matrix = {**cfg["matrix"], **(task.get("matrix") or {})}
    builds_cfg = cfg["builds"]
    machine_builds = task.get("machine_builds", {}).get(machine) or cfg["machines"][machine]["builds"]
    script = str(Path(__file__).resolve())
    common = {"dataset": str(work_dir / "dataset.lance")}
    seq = 0
    # 建索引与检索两步取自注册表（worker 子命令名），与任务声明核对；被测 Lance 版本由 --python 标签选择
    from runner.op_ledger import OperatorLedger, write_operator_receipt
    ledger = OperatorLedger(task.get("pipeline"), runner="vector_bench", task_id=task.get("task_id"))
    build_op = ledger.resolve("lance_vector_index_build", "vector_worker")
    query_op = ledger.resolve("lance_vector_search", "vector_worker")
    (out_dir / "operator_execution.json").write_text(json.dumps(ledger.report(), ensure_ascii=False, indent=1) + "\n")
    write_operator_receipt(ledger.report(), "vector")

    def run_worker(op: str, build: str, tier_name: str, spec: dict[str, Any]) -> dict[str, Any]:
        nonlocal seq
        seq += 1
        tag = f"{seq:04d}_{op}_{build}_{tier_name}"
        spec_f, out_f = out_dir / f"{tag}.spec.json", out_dir / f"{tag}.out.json"
        spec_f.write_text(json.dumps(spec, ensure_ascii=False))
        # 每个受限步骤前清掉本数据集的页缓存，使其读到的页都记在本组上（见 vector_bench_resources 说明）
        res = run_limited([pythons[build], script, "worker", "--op", op, "--spec", str(spec_f), "--out", str(out_f)],
                          cfg["tiers"][tier_name], timeout_s=spec.get("timeout_s"), allow_unlimited=allow_unlimited,
                          log_path=logs / f"{tag}.log", evict_paths=[work_dir / "dataset.lance"])
        body = json.loads(out_f.read_text()) if out_f.exists() else {"status": res["status"]}
        bc = builds_cfg.get(build, {})
        base = builds_cfg[bc["base_build"]]["commit"] if bc.get("base_build") else bc.get("commit")
        return {"op": op, "build": build, "build_commit": base, "build_cherry_picks": bc.get("cherry_pick") or [],
                "registered_build": build in builds_cfg, "tier": tier_name, "machine": machine,
                "resource": res, "result": body}

    failures: list[str] = []

    def emit(rec: dict[str, Any]) -> None:
        """先落盘原始记录再判定；判定本身出错也记为失败，不中断后续步骤与索引清理。"""
        rec["dev_mode"] = allow_unlimited
        with open(results, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        try:
            failures.extend(step_failures(rec, dev_mode=allow_unlimited))
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{rec.get('config')}/{rec.get('op')}/{rec.get('build')}/{rec.get('tier')}: "
                            f"结果判定出错 {type(exc).__name__}: {exc}")

    query_base = {**common, "queries": str(work_dir / "queries.npy"), "sweep_order": str(work_dir / "queries_sweep_order.npy"),
                  "conditions": str(work_dir / "conditions.json"),
                  "truth_dir": str(work_dir / "truth"), "k": matrix["k"], "nprobes_grid": matrix["nprobes_grid"],
                  "probe_modes": matrix["probe_modes"], "search_effort_grid": matrix["search_effort_grid"],
                  "dynamic_minimum_nprobes": matrix["dynamic_minimum_nprobes"],
                  "recall_target": matrix["recall_target"], "refine_factor": matrix.get("refine_factor"),
                  "warmup": task.get("warmup_queries", 10), "cold": cold, "num_partitions": task["num_partitions"],
                  "latency_cap_s": task.get("latency_cap_s", 10.0), "max_queries": task.get("max_queries"),
                  "sweep_queries": task.get("sweep_queries"),
                  "timeout_s": task.get("query_timeout_s")}
    repeats = int(task.get("build_repeats", 1))
    if repeats < 1:
        raise RuntimeError(f"build_repeats={repeats} 须 ≥ 1")
    plan = []
    for icfg in index_configs(matrix, task["num_partitions"]):
        cid = config_id(icfg)
        if only_configs and cid not in only_configs:
            continue
        for builder, readers in plan_steps(machine_builds, builds_cfg, pythons, icfg):
            plan.append({"config": cid, "builder": builder, "readers": readers, "tiers": tiers})
    if only_configs:
        unknown = sorted(set(only_configs) - {p["config"] for p in plan})
        if unknown:
            raise RuntimeError(f"--configs 中这些配置不在本机计划内：{unknown}")
    if not plan:
        raise RuntimeError("执行计划为空（给出的版本在本机无法建索引，如只给了查询专用的 V2）")
    used = {p["builder"] for p in plan} | {r for p in plan for r in p["readers"]}
    unused = sorted(set(pythons) - used)
    if unused:
        raise RuntimeError(f"这些版本不会被执行：{unused}（V2 只复用 V1 的索引查询，须同时给出 V1；"
                           f"或该版本不在 {machine} 的版本列表中）")
    (out_dir / "plan.json").write_text(json.dumps({"machine": machine, "builds": sorted(used), "tiers": tiers,
                                                    "build_tier": build_tier, "build_repeats": repeats, "steps": plan},
                                                   ensure_ascii=False, indent=1) + "\n")
    for icfg in index_configs(matrix, task["num_partitions"]):
        cid = config_id(icfg)
        if only_configs and cid not in only_configs:
            continue
        steps = plan_steps(machine_builds, builds_cfg, pythons, icfg)
        for rep_id in range(repeats):
            # 各次构建相互独立；奇数次反转建索引版本与读索引版本的顺序，平衡时间漂移
            order = steps if rep_id % 2 == 0 else list(reversed(steps))
            for builder, readers in order:
                tagr = {"config": cid, "index": icfg, "build_repeat_id": rep_id, "build_repeats_planned": repeats}
                b = run_worker(build_op, builder, build_tier,
                               {**common, "index": icfg, "probe_query": str(work_dir / "queries.npy"),
                                "timeout_s": task.get("build_timeout_s")})
                emit({**tagr, **b})
                if b["result"].get("status") == "unsupported":
                    continue
                if b["result"].get("status") != "ok":
                    emit({**tagr, **run_worker("drop", builder, build_tier, common)})
                    continue
                uuid = b["result"].get("index_uuid")
                for pos, reader in enumerate(readers if rep_id % 2 == 0 else list(reversed(readers))):
                    for tier in tiers:
                        q = run_worker(query_op, reader, tier,
                                       {**query_base, "concurrency": cfg["tiers"][tier]["physical_cores"]})
                        emit({**tagr, "index_built_by": builder, "index_uuid": uuid, "reader_position": pos, **q})
                d = run_worker("drop", builder, build_tier, common)
                emit({**tagr, **d})
    (out_dir / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=1) + "\n")
    return results, failures


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        sys.exit(worker_main(sys.argv[2:]))
    print("用法：python runner/vector_bench_run.py worker --op ... ；编排见 scripts/pipelines/run_lance_vector_bench.py",
          file=sys.stderr)
    sys.exit(2)
