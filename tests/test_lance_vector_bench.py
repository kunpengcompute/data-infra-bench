"""Lance 向量检索验收框架的单元测试（docs/ops/EXTENDED_PIPELINES.md）。

依赖 lance 的用例在未安装时跳过；cgroup 用例需要 root 与可用的 cgroup（v1 或 v2）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runner import vector_bench_data as vd  # noqa: E402
from runner import vector_bench_resources as vr  # noqa: E402
from runner import vector_bench_run as vrun  # noqa: E402
from runner import vector_bench_truth as vt  # noqa: E402

CFG = json.loads((ROOT / "configs" / "lance_vector_search.json").read_text())
# Synthetic variant identities exercise reuse and patch checks independently of the public V0 profile.
CFG["builds"]["V1"] = {**CFG["builds"]["V0"], "features": ["IVF_RQ", "PCA"], "commit": "a" * 40}
CFG["builds"]["V2"] = {**CFG["builds"]["V1"], "features": ["IVF_RQ", "PCA", "SVE_DIST_TABLE"],
                       "base_build": "V1", "query_only_reuses": "V1", "cherry_pick": ["b" * 40]}
CFG["machines"]["kunpeng950"]["builds"] = ["V0", "V1", "V2"]
CFG["machines"]["epyc9654"]["builds"] = ["V0", "V1"]



# ---------------------------------------------------------------------------
# 资源：物理核选择
# ---------------------------------------------------------------------------

def _fake_sys(tmp: Path, nodes: int, cores_per_node: int, smt: int) -> Path:
    """伪造 /sys：每个物理核 smt 个线程，线程编号按 Linux 常见布局（同核线程相隔 总核数）。"""
    total = nodes * cores_per_node
    cpu_root = tmp / "devices/system/cpu"
    node_cpus: dict[int, list[int]] = {}
    for core in range(total):
        sibs = [core + t * total for t in range(smt)]
        for c in sibs:
            d = cpu_root / f"cpu{c}" / "topology"
            d.mkdir(parents=True)
            (d / "thread_siblings_list").write_text(",".join(map(str, sibs)) + "\n")
            node_cpus.setdefault(core // cores_per_node, []).append(c)
    (cpu_root / "online").write_text(f"0-{total * smt - 1}\n")
    for n, cpus in node_cpus.items():
        nd = tmp / f"devices/system/node/node{n}"
        nd.mkdir(parents=True)
        (nd / "cpulist").write_text(",".join(map(str, sorted(cpus))) + "\n")
    return tmp


def test_pick_cpus_one_thread_per_physical_core(tmp_path):
    cores = vr.physical_cores(_fake_sys(tmp_path, nodes=2, cores_per_node=8, smt=2))
    assert len(cores) == 16 and all(len(c.siblings) == 2 for c in cores)
    cpus, mems = vr.pick_cpus(6, "single", cores)
    assert cpus == [0, 1, 2, 3, 4, 5] and mems == [0]          # 不选同核第二线程（16–31）
    cpus, mems = vr.pick_cpus(6, "spread", cores)
    assert sorted(cpus) == [0, 1, 2, 8, 9, 10] and mems == [0, 1]
    with pytest.raises(RuntimeError, match="单个 NUMA"):
        vr.pick_cpus(9, "single", cores)
    with pytest.raises(RuntimeError, match="均分"):
        vr.pick_cpus(18, "spread", cores)


def test_thread_env_matches_core_count():
    env = vr.thread_env(12)
    assert env["LANCE_CPU_THREADS"] == env["LANCE_IO_THREADS"] == "12"


def test_tier_config_is_consistent():
    t = CFG["tiers"]
    assert (t["R1"]["physical_cores"], t["R1"]["memory_gib"]) == (12, 6)
    assert (t["R2"]["physical_cores"], t["R2"]["memory_gib"], t["R2"]["numa"]) == (168, 1344, "spread")
    ray = json.loads((ROOT / "configs" / "ray_profile.json").read_text())["profiles"]["cross_arch"]
    assert (ray["ray_cpus"], ray["total_gb"]) == (t["R2"]["physical_cores"], t["R2"]["memory_gib"])


# ---------------------------------------------------------------------------
# 选取计划与查询留出
# ---------------------------------------------------------------------------

AVAIL = {"a": [("a/0.parquet", 50), ("a/1.parquet", 50)], "b": [("b/0.parquet", 30)], "c": [("c/0.parquet", 40)]}


def test_prefix_plan_takes_languages_in_order():
    segs = vd.selection_plan(AVAIL, ["a", "b", "c"], 120, "prefix")
    assert [(s.lang, s.file, s.count) for s in segs] == [("a", "a/0.parquet", 50), ("a", "a/1.parquet", 50),
                                                         ("b", "b/0.parquet", 20)]
    with pytest.raises(ValueError, match="不足"):
        vd.selection_plan(AVAIL, ["a", "b", "c"], 500, "prefix")


def test_stratified_plan_is_proportional_and_exact():
    segs = vd.selection_plan(AVAIL, ["a", "b", "c"], 85, "stratified")
    per = {}
    for s in segs:
        per[s.lang] = per.get(s.lang, 0) + s.count
    assert sum(per.values()) == 85 and per == {"a": 50, "b": 15, "c": 20}


def test_query_positions_stratified_deterministic_and_disjoint():
    segs = vd.selection_plan(AVAIL, ["a", "b", "c"], 140, "prefix")
    q1 = vd.query_positions(segs, 14, seed=7)
    assert np.array_equal(q1, vd.query_positions(segs, 14, seed=7))
    assert len(set(q1.tolist())) == 14 and q1.min() >= 0 and q1.max() < 140
    # 语言 a 占 100/140，应分到 10 条
    assert int((q1 < 100).sum()) == 10


# ---------------------------------------------------------------------------
# 空间点
# ---------------------------------------------------------------------------

def test_geo_points_deterministic_independent_of_batching():
    ids = np.arange(10_000)
    x, y = vd.geo_points(ids, CFG["geo"])
    xa, ya = vd.geo_points(ids[:3333], CFG["geo"])
    xb, yb = vd.geo_points(ids[3333:], CFG["geo"])
    assert np.array_equal(x, np.concatenate([xa, xb])) and np.array_equal(y, np.concatenate([ya, yb]))
    assert (np.abs(x) <= 180).all() and (np.abs(y) <= 90).all()
    # 多中心聚集：权重最大的中心附近 ±3σ 内应有可观比例的点
    c = vd.geo_centers(CFG["geo"])
    i = int(np.argmax(c["weight"]))
    near = (np.abs(x - c["x"][i]) < 3 * c["sigma"][i]) & (np.abs(y - c["y"][i]) < 3 * c["sigma"][i])
    assert near.mean() > 0.5 * c["weight"][i]


# ---------------------------------------------------------------------------
# 条件：Lance 与 numpy 精确掩码逐行一致（含矩形边界上的点）
# ---------------------------------------------------------------------------

def _tiny_dataset(tmp: Path, n: int = 400, dim: int = 16, seed: int = 0):
    lance = pytest.importorskip("lance")
    import pyarrow as pa

    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(0, 10, n), 1)            # 0.1 网格：大量点正好落在矩形边上
    y = np.round(rng.uniform(0, 10, n), 1)
    langs = np.array(["en", "de", "fr", "ru"])[rng.integers(0, 4, n)]
    art = rng.integers(0, 1000, n)
    vec = rng.standard_normal((n, dim)).astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    geom = pa.StructArray.from_arrays([pa.array(x), pa.array(y)], names=["x", "y"])
    tbl = pa.Table.from_arrays(
        [pa.array(np.arange(n)), pa.array(langs), pa.array(art), geom,
         pa.FixedSizeListArray.from_arrays(pa.array(vec.ravel()), dim)],
        schema=pa.schema([pa.field("row_id", pa.int64()), pa.field("lang", pa.string()),
                          pa.field("article_id", pa.int64()),
                          pa.field("geometry", geom.type, metadata=vd.GEO_FIELD_METADATA),
                          pa.field("vector", pa.list_(pa.float32(), dim))]))
    uri = str(tmp / "t.lance")
    lance.write_dataset(tbl, uri)
    return uri, vec


SPECS = [{"lang_in": ["de"]}, {"lang_in": ["en", "fr"]}, {"lang_in": ["ru"], "article_lt": 500},
         {"rect": [2.0, 3.0, 5.0, 7.0]}, {"rect": [2.0, 3.0, 5.0, 7.0], "lang_in": ["en"], "article_lt": 300},
         {"rect": [0.0, 0.0, 10.0, 10.0]}]


@pytest.mark.parametrize("with_index", [False, True])
def test_filter_sql_and_numpy_mask_select_same_rows(tmp_path, with_index):
    uri, _ = _tiny_dataset(tmp_path)
    import lance

    ds = lance.dataset(uri)
    if with_index:
        vd.build_filter_indexes(uri)
        ds = lance.dataset(uri)
    attrs = vt.load_attributes(uri)
    on_edge = 0
    for spec in SPECS:
        want = np.nonzero(vt.spec_mask(spec, attrs))[0]
        got = np.sort(ds.to_table(filter=vt.spec_sql(spec), columns=["row_id"])["row_id"].to_numpy())
        assert np.array_equal(got, want), spec
        if spec.get("rect"):
            x0, y0, x1, y1 = spec["rect"]
            on_edge += int(((attrs["x"] == x0) | (attrs["x"] == x1) | (attrs["y"] == y0) | (attrs["y"] == y1)).sum())
    assert on_edge > 0          # 确实覆盖了边界上的点


def test_row_satisfies_matches_mask(tmp_path):
    uri, _ = _tiny_dataset(tmp_path)
    attrs = vt.load_attributes(uri)
    for spec in SPECS:
        m = vt.spec_mask(spec, attrs)
        row = [vt.row_satisfies(spec, attrs["lang_dict"][attrs["lang_code"][i]], int(attrs["article_id"][i]),
                                float(attrs["x"][i]), float(attrs["y"][i])) for i in range(len(m))]
        assert np.array_equal(np.asarray(row), m), spec


def test_build_conditions_hit_targets_on_real_like_data(tmp_path):
    uri, _ = _tiny_dataset(tmp_path, n=4000)
    attrs = vt.load_attributes(uri)
    geo = {**CFG["geo"], "lon_range": [0.0, 10.0], "lat_range": [0.0, 10.0]}
    conds = vt.build_conditions(attrs, ["vector", "vector_scalar", "gis_vector", "gis_vector_scalar"], [0.1, 0.01], geo)
    assert [c["id"] for c in conds][:3] == ["vector", "vector_scalar@0.1", "vector_scalar@0.01"]
    for c in conds:
        if c["target_selectivity"]:
            assert c["rows"] > 0
            assert abs(c["selectivity"] - c["target_selectivity"]) <= 0.35 * c["target_selectivity"], c


# ---------------------------------------------------------------------------
# 真值与召回
# ---------------------------------------------------------------------------

def test_exact_topk_matches_naive_with_ties(tmp_path):
    uri, vec = _tiny_dataset(tmp_path, n=600)
    import lance
    import pyarrow as pa

    # 追加与 row 5 完全相同的向量，检验同距离按 row_id 排序
    ds = lance.dataset(uri)
    t = ds.to_table()
    dup = t.slice(5, 1).set_column(0, "row_id", pa.array([600]))
    lance.write_dataset(dup, uri, mode="append")
    attrs = vt.load_attributes(uri)
    queries = np.vstack([vec[5], vec[:7]]).astype(np.float32)
    masks = {"all": np.ones(601, bool), "de": vt.spec_mask({"lang_in": ["de"]}, attrs)}
    state = vt.exact_topk(uri, queries, masks, k=50, block_rows=97)
    X = np.vstack([vec, vec[5:6]]).astype(np.float64)
    for name, m in masks.items():
        idx = np.nonzero(m)[0]
        for qi, q in enumerate(queries.astype(np.float64)):
            d = ((X[idx] - q) ** 2).sum(1)
            want = idx[np.lexsort((idx, d))][:50]
            assert np.array_equal(state[name]["ids"][qi][: len(want)], want), (name, qi)
    assert state["all"]["ids"][0][:2].tolist() == [5, 600]


def test_recall_uses_subset_size_when_smaller_than_k():
    gt = np.array([3, 1, 2, -1, -1])
    assert vt.recall_at_k([3, 1, 2], gt, 5) == 1.0
    assert vt.recall_at_k([3, 9, 8], gt, 5) == pytest.approx(1 / 3)
    assert vt.recall_at_k([1, 2, 3, 4], np.array([1, 2, 3, 4]), 2) == 1.0


# ---------------------------------------------------------------------------
# nprobes 扫描
# ---------------------------------------------------------------------------

def _fake_eval(curve):
    calls = []

    def ev(n):
        calls.append(n)
        return {"nprobes": n, "param": n, "probe_mode": "fixed", "recall_mean": curve(n),
                "search_latency_s": {"mean": n * 0.001}}
    return ev, calls


def test_probe_sweep_finds_minimal_nprobes_between_grid_points():
    ev, calls = _fake_eval(lambda n: min(1.0, 0.5 + n * 0.01))     # 首次 ≥0.9 在 n=40
    r = vrun.probe_sweep(ev, [1, 2, 4, 8, 16, 32, 64], 0.9, cap=256, latency_cap_s=10)
    assert r["min_param_for_target"] == 40 and r["reached_target"]
    assert len(calls) == len(set(calls)) and {1, 2, 4, 8, 16, 32, 64} <= set(calls)


def test_probe_sweep_doubles_beyond_grid_and_reports_stop_reason():
    ev, _ = _fake_eval(lambda n: 0.9 if n >= 300 else 0.5)
    r = vrun.probe_sweep(ev, [1, 2, 4, 8, 16, 32, 64, 128, 256], 0.9, cap=1024, latency_cap_s=10)
    assert r["min_param_for_target"] == 300
    ev, _ = _fake_eval(lambda n: 0.5)
    r = vrun.probe_sweep(ev, [1, 2, 4], 0.9, cap=16, latency_cap_s=10)
    assert (r["reached_target"], r["stop_reason"]) == (False, "reached_num_partitions")
    ev, _ = _fake_eval(lambda n: 0.5)
    r = vrun.probe_sweep(ev, [1, 2, 4], 0.9, cap=10_000, latency_cap_s=0.003)
    assert r["stop_reason"] == "latency_cap"


def test_probe_sweep_stops_inside_grid_at_latency_cap():
    ev, calls = _fake_eval(lambda n: 0.5)
    r = vrun.probe_sweep(ev, [1, 2, 4, 8, 16, 32], 0.9, cap=64, latency_cap_s=0.005)
    assert r["stop_reason"] == "latency_cap" and max(calls) == 8      # 8 ms 超上限后不再评估更大的 nprobes
    ev, calls = _fake_eval(lambda n: 0.5)
    aborted = lambda n: {**ev(n), "aborted": "latency_cap"} if n >= 4 else ev(n)
    r = vrun.probe_sweep(aborted, [1, 2, 4, 8], 0.9, cap=64, latency_cap_s=10)
    assert r["stop_reason"] == "latency_cap" and max(calls) == 4


def test_probe_sweep_target_reached_at_first_point_keeps_full_curve():
    ev, calls = _fake_eval(lambda n: 0.95)
    r = vrun.probe_sweep(ev, [1, 2, 4, 8, 16], 0.9, cap=16, latency_cap_s=10)
    assert r["min_param_for_target"] == 1 and r["curve_stop_reason"] is None
    assert [p["param"] for p in r["points"]] == [1, 2, 4, 8, 16] and len(calls) == 5    # 达标后仍测完网格


def test_probe_sweep_curve_stops_at_latency_cap_after_target():
    ev, calls = _fake_eval(lambda n: 0.95 if n >= 2 else 0.5)
    r = vrun.probe_sweep(ev, [1, 2, 4, 8, 16], 0.9, cap=16, latency_cap_s=0.005)
    assert r["min_param_for_target"] == 2 and r["stop_reason"] is None
    assert r["curve_stop_reason"] == "latency_cap" and max(calls) == 8


def test_probe_sweep_checks_latency_before_recall_including_bisection():
    ev, _ = _fake_eval(lambda n: 0.95)
    r = vrun.probe_sweep(ev, [1, 2], 0.9, cap=16, latency_cap_s=0.0005)        # 1 ms 已超上限，召回再高也不达标
    assert not r["reached_target"] and r["stop_reason"] == "latency_cap"



def test_probe_sweep_bisection_latency_stop_halts_further_exploration():
    # 复核复现：网格 [4, 8, 16]，nprobes≥5 达标，仅 6 超时延上限。旧实现调用 [4, 8, 6, 7, 16] 且不记停止原因
    ev, calls = _fake_eval(lambda n: 0.95 if n >= 5 else 0.5)
    slow_mid = lambda n: {**ev(n), "search_latency_s": {"mean": 1.0}} if n == 6 else ev(n)
    r = vrun.probe_sweep(slow_mid, [4, 8, 16], 0.9, cap=16, latency_cap_s=0.1)
    assert calls == [4, 8, 6]
    assert r["min_param_for_target"] == 8 and r["stop_reason"] is None and r["curve_stop_reason"] == "latency_cap"
    # 网格外按 2 倍扩探后的二分同样停止
    ev, calls = _fake_eval(lambda n: 0.95 if n >= 20 else 0.5)
    slow = lambda n: {**ev(n), "search_latency_s": {"mean": 1.0}} if n == 24 else ev(n)
    r = vrun.probe_sweep(slow, [4, 8, 16], 0.9, cap=64, latency_cap_s=0.1)
    assert calls == [4, 8, 16, 32, 24] and r["min_param_for_target"] == 32
    assert r["curve_stop_reason"] == "latency_cap"


def test_fixed_short_results_count_only_at_all_partitions():
    part = {"probe_mode": "fixed", "recall_mean": 0.95, "queries_short_result": 3, "all_partitions": False}
    assert vrun.point_reaches_target(part, 0.9)                      # 覆盖不足已扣在召回里
    assert not vrun.point_reaches_target({**part, "all_partitions": True}, 0.9)
    assert not vrun.point_reaches_target({**part, "probe_mode": "dynamic"}, 0.9)
    assert not vrun.point_reaches_target({**part, "queries_short_result": 0, "rows_violating_filter": 1}, 0.9)
    assert not vrun.point_reaches_target({**part, "queries_short_result": 0, "aborted": "latency_cap"}, 0.9)


def test_point_over_latency_cap_never_reaches_target():
    p = {"probe_mode": "fixed", "recall_mean": 1.0, "queries_short_result": 0, "latency_cap_s": 0.1,
         "search_latency_s": {"mean": 0.05}, "end_to_end_latency_s": {"mean": 0.05}}
    assert vrun.point_reaches_target(p, 0.9)
    assert not vrun.point_reaches_target({**p, "search_latency_s": {"mean": 0.1675}}, 0.9)     # 点内记录的上限
    assert not vrun.point_reaches_target({**p, "end_to_end_latency_s": {"mean": 0.2}}, 0.9)
    assert not vrun.point_reaches_target({**p, "latency_cap_s": None}, 0.9, latency_cap_s=0.01)  # 显式上限


def test_effort_sweep_takes_first_reaching_grid_point_and_stops():
    calls = []

    def ev(e):
        calls.append(e)
        return {"probe_mode": "dynamic", "param": e, "search_effort": e, "recall_mean": 0.6 + e * 0.5,
                "queries_short_result": 0, "search_latency_s": {"mean": 0.001}}

    r = vrun.effort_sweep(ev, [0.0, 0.25, 0.5, 0.75, 1.0], 0.9, latency_cap_s=10)
    assert r["min_param_for_target"] == 0.75 and calls == [0.0, 0.25, 0.5, 0.75, 1.0]    # 达标后仍测完网格
    assert r["curve_stop_reason"] is None
    r = vrun.effort_sweep(lambda e: {**ev(e), "recall_mean": 1.0, "search_latency_s": {"mean": 1.0}},
                          [0.0, 0.5], 0.9, latency_cap_s=0.1)
    assert not r["reached_target"] and r["stop_reason"] == "latency_cap"           # 先判时延再判召回
    calls.clear()
    r = vrun.effort_sweep(lambda e: {**ev(e), "queries_short_result": 1}, [0.0, 0.5, 1.0], 0.9, latency_cap_s=10)
    assert not r["reached_target"] and r["stop_reason"] == "grid_exhausted"      # 动态模式短结果不得达标
    r = vrun.effort_sweep(lambda e: {**ev(e), "recall_mean": 0.5, "search_latency_s": {"mean": e}},
                          [0.0, 0.25, 0.5, 1.0], 0.9, latency_cap_s=0.3)
    assert r["stop_reason"] == "latency_cap" and [p["param"] for p in r["points"]] == [0.0, 0.25, 0.5]


def test_fallback_param_skips_aborted_points():
    pts = [{"param": 1, "recall_mean": 0.5}, {"param": 2, "recall_mean": 0.8},
           {"param": 4, "recall_mean": 0.8}, {"param": 8, "recall_mean": 0.99, "aborted": "latency_cap"},
           {"param": 16, "recall_mean": 0.99, "latency_cap_s": 0.1, "search_latency_s": {"mean": 0.5}}]
    assert vrun._fallback_param(pts) == 2
    assert vrun._fallback_param([{"param": 4, "recall_mean": 0.1, "aborted": "x"},
                                 {"param": 2, "recall_mean": 0.1, "aborted": "x"}]) == 2


@pytest.mark.parametrize("plan,expect", [
    ("ANNSubIndex: name=v, metrics=[output_rows=24, index_comparisons=12.00 K, partitions_searched=16, parts_loaded=1]",
     (16.0, True)),
    ("ANNSubIndex: a, metrics=[partitions_searched=3]\nANNSubIndex: b, metrics=[partitions_searched=5]", (8.0, True)),
    ("ANNSubIndex: metrics=[partitions_searched=1.02 K]", (1020.0, False)),
    ("ANNIvfPartition: metrics=[partitions_ranked=16]\nLanceRead: metrics=[rows_scanned=24]", (None, False)),
])
def test_parse_partitions_searched(plan, expect):
    assert vrun.parse_partitions_searched(plan) == expect


def test_searcher_maps_probe_modes_to_lance_parameters():
    seen = []

    class DS:
        def to_table(self, **kw):
            seen.append(kw)

    s = vrun.Searcher(DS(), None, dynamic_min_nprobes=1)
    s.run(np.zeros(2), 24, {"mode": "fixed", "nprobes": 7}, None, ["row_id"])
    s.run(np.zeros(2), 24, {"mode": "dynamic", "search_effort": 0.25}, "lang = 'x'", ["row_id", "lang"])
    fixed, dyn = seen
    assert fixed["nearest"]["nprobes"] == 7 and "minimum_nprobes" not in fixed["nearest"]
    assert "nprobes" not in dyn["nearest"] and "maximum_nprobes" not in dyn["nearest"]
    assert (dyn["nearest"]["minimum_nprobes"], dyn["nearest"]["search_effort"]) == (1, 0.25)
    assert fixed["columns"] == ["row_id", "_distance"] and dyn["columns"] == ["row_id", "lang", "_distance"]
    assert dyn["prefilter"] is True and "filter" not in fixed


class _FakeSearcher:
    def __init__(self, n_search, n_e2e, parts="ANNSubIndex: metrics=[partitions_searched=2]", delay=0.0,
                 search_delays=None, e2e_delays=None):
        self.n_search, self.n_e2e, self.plan, self.delay = n_search, n_e2e, parts, delay
        self.delays = {True: list(search_delays or []), False: list(e2e_delays or [])}

    def run(self, q, k, probe, flt, columns):
        import pyarrow as pa

        search = columns == ["row_id"]
        time.sleep(self.delays[search].pop(0) if self.delays[search] else self.delay)
        n = self.n_search if search else self.n_e2e
        return pa.table({"row_id": list(range(n)), "lang": ["x"] * n, "article_id": [0] * n,
                         "geometry": [{"x": 0.0, "y": 0.0}] * n, "_distance": [0.5] + [float("inf")] * (n - 1)})

    def partitions_searched(self, q, k, probe, flt):
        return vrun.parse_partitions_searched(self.plan)


def _ev_point(searcher, n_queries=1, probe=None, cap=None, nparts=16):
    return vrun.evaluate_point(searcher, np.zeros((n_queries, 2)), np.tile(np.array([[0, 1]]), (n_queries, 1)),
                               {"id": "vector", "rows": 2, "spec": {}, "filter": None}, 2,
                               probe or {"mode": "dynamic", "search_effort": 0.5}, warmup=0, cold=False, full=True,
                               dataset="unused", num_partitions=nparts, latency_cap_s=cap)


def test_evaluate_point_checks_end_to_end_result_count():
    result = _ev_point(_FakeSearcher(2, 1))
    assert result["queries_short_result"] == 0 and result["end_to_end_queries_short_result"] == 1
    assert result["partitions_searched"]["p50"] == 2 and result["partitions_searched"]["exact"]
    assert (result["queries_with_unranked_rows"], result["unranked_rows"]) == (1, 1)
    assert not vrun.point_reaches_target(result, 0.9)


def test_evaluate_point_marks_unobservable_partitions():
    result = _ev_point(_FakeSearcher(2, 2, parts="LanceRead: metrics=[rows_scanned=2]"))
    assert result["partitions_searched"] is None and result["queries_without_ann_index"] == 1


def test_evaluate_point_aborts_at_latency_cap():
    result = _ev_point(_FakeSearcher(2, 2, delay=0.002), n_queries=20, cap=0.001)
    assert result["aborted"] == "latency_cap"
    assert result["queries_done"] == vrun.LATENCY_CHECK_MIN_QUERIES
    assert "end_to_end_latency_s" not in result and "partitions_searched" not in result
    assert not vrun.point_reaches_target(result, 0.0)


def test_evaluate_point_checks_latency_on_last_query():
    # 前 5 条 1 ms、末条 0.4 s，上限 0.05 s：平均约 0.068 s，测完后必须判为超限，不跑端到端遍、不得达标
    result = _ev_point(_FakeSearcher(2, 2, search_delays=[0.001] * 5 + [0.4]), n_queries=6, cap=0.05)
    assert result["aborted"] == "latency_cap" and result["queries_done"] == 6
    assert result["search_latency_s"]["mean"] > 0.05 and "end_to_end_latency_s" not in result
    assert not vrun.point_reaches_target(result, 0.0)
    # 不足 5 条的整遍同样在测完时判断
    result = _ev_point(_FakeSearcher(2, 2, search_delays=[0.1, 0.1]), n_queries=2, cap=0.05)
    assert result["aborted"] == "latency_cap"


def test_evaluate_point_checks_end_to_end_latency_including_last_query():
    result = _ev_point(_FakeSearcher(2, 2, e2e_delays=[0.001] * 5 + [0.4]), n_queries=6, cap=0.05)
    assert result["aborted"] == "latency_cap_end_to_end" and result["end_to_end_queries_done"] == 6
    assert not vrun.point_reaches_target(result, 0.0)


def test_evaluate_point_records_all_partitions_for_fixed_mode():
    assert _ev_point(_FakeSearcher(2, 2), probe={"mode": "fixed", "nprobes": 16})["all_partitions"]
    assert not _ev_point(_FakeSearcher(2, 2), probe={"mode": "fixed", "nprobes": 8})["all_partitions"]
    assert not _ev_point(_FakeSearcher(2, 2))["all_partitions"]


@pytest.mark.parametrize("op", ["build", "drop"])
@pytest.mark.parametrize("isolated", [True, False, None])
@pytest.mark.parametrize("dev", [False, True])
def test_non_query_steps_enforce_cache_gate(op, isolated, dev):
    rec = {"config": "IVF_RQ_b1", "op": op, "build": "V1", "tier": "S",
           "result": {"status": "ok"},
           "resource": {"status": "ok", "limit": "cgroup", "page_cache": {"isolated": isolated}}}
    assert bool(vrun.step_failures(rec, dev_mode=dev)) == (isolated is not True)


def test_report_rejects_short_end_to_end_results():
    from runner.vector_bench_report import judge_target

    for kw, failing in (({"mode": "dynamic"}, True), ({"all_partitions": True}, True), ({}, False)):
        rec = _query_record(**kw)
        sw = rec["result"]["sweeps"][0]
        sw["final"]["end_to_end_queries_short_result"] = 1
        verdict = judge_target(rec, sw)
        assert verdict["correct"] is not failing and verdict["reached"] is not failing


# ---------------------------------------------------------------------------
# 版本编排
# ---------------------------------------------------------------------------

def test_plan_steps_follow_comparison_design():
    b = CFG["builds"]
    py = {"V0": "p0", "V1": "p1", "V2": "p2"}
    rq = {"pca_dimension": None}
    pca = {"pca_dimension": 256}
    m950, m9654 = CFG["machines"]["kunpeng950"]["builds"], CFG["machines"]["epyc9654"]["builds"]
    assert vrun.plan_steps(m950, b, py, rq) == [("V0", ["V0"]), ("V1", ["V1", "V2"])]
    assert vrun.plan_steps(m950, b, py, pca) == [("V1", ["V1", "V2"])]
    assert vrun.plan_steps(m9654, b, py, rq) == [("V0", ["V0"]), ("V1", ["V1"])]
    assert vrun.plan_steps(m950, b, {"V0": "p0"}, pca) == []


def test_index_configs_cover_matrix():
    cfgs = vrun.index_configs(CFG["matrix"], 16384)
    ids = [vrun.config_id(c) for c in cfgs]
    assert len(ids) == 5 + 5 * 4 and len(set(ids)) == len(ids)
    assert "IVF_RQ_b1" in ids and "IVF_RQ_b5_pca256" in ids


def _full_sha(s: str) -> bool:
    return len(s) == 40 and all(ch in "0123456789abcdef" for ch in s)


def test_builds_pin_full_commits():
    for label, b in CFG["builds"].items():
        if b.get("base_build"):
            assert b["base_build"] in CFG["builds"] and b["cherry_pick"], label
            assert all(_full_sha(p) for p in b["cherry_pick"]), label
        else:
            assert _full_sha(b["commit"]), label
    v2 = CFG["builds"]["V2"]
    assert (v2["base_build"], v2["query_only_reuses"]) == ("V1", "V1")


# ---------------------------------------------------------------------------
# cgroup（需要 root）
# ---------------------------------------------------------------------------

needs_cgroup = pytest.mark.skipif(os.geteuid() != 0 or vr.cgroup_version() is None,
                                  reason="需要 root 与可用的 cgroup")
_ALLOC = "import sys; b = bytearray(int(sys.argv[1]) * 2**20); b[::4096] = b'x' * len(b[::4096]); print(len(b))"


@needs_cgroup
def test_run_limited_records_peak_memory():
    tier = {"physical_cores": 2, "memory_gib": 1, "numa": "single"}
    r = vr.run_limited([sys.executable, "-c", _ALLOC, "200"], tier)
    assert r["status"] == "ok" and r["limit"] == "cgroup" and len(r["cpus"]) == 2
    assert r["memory_peak_bytes"] >= 200 * 2**20


@needs_cgroup
def test_run_limited_detects_oom():
    tier = {"physical_cores": 1, "memory_gib": 0.125, "numa": "single"}
    r = vr.run_limited([sys.executable, "-c", _ALLOC, "512"], tier)
    assert r["status"] == "oom" and r["oom_kill"] and r["returncode"] != 0


@needs_cgroup
def test_run_limited_pins_cpus():
    tier = {"physical_cores": 2, "memory_gib": 1, "numa": "single"}
    out = Path("/tmp") / f"vb_aff_{os.getpid()}.txt"
    code = f"import os; open({str(out)!r}, 'w').write(','.join(map(str, sorted(os.sched_getaffinity(0)))))"
    r = vr.run_limited([sys.executable, "-c", code], tier)
    try:
        assert r["status"] == "ok"
        assert [int(c) for c in out.read_text().split(",")] == sorted(r["cpus"])
    finally:
        out.unlink(missing_ok=True)


def test_run_limited_refuses_without_cgroup_unless_allowed(monkeypatch):
    monkeypatch.setattr(vr.os, "geteuid", lambda: 1000)
    tier = {"physical_cores": 1, "memory_gib": 1, "numa": "single"}
    with pytest.raises(RuntimeError, match="root"):
        vr.run_limited([sys.executable, "-c", "pass"], tier)
    r = vr.run_limited([sys.executable, "-c", "pass"], tier, allow_unlimited=True)
    assert r["status"] == "ok" and r["limit"] == "none"


def test_build_script_dry_run(tmp_path, monkeypatch):
    variants = tmp_path / "variants.json"
    variants.write_text(json.dumps(CFG))
    monkeypatch.setenv("VECTOR_BUILD_CONFIG", str(variants))
    r = subprocess.run(["bash", str(ROOT / "scripts/env/build_lance_variant.sh"), "V1", str(tmp_path / "venv"),
                        "--dry-run"], capture_output=True, text=True, env={**os.environ, "SRC_ROOT": str(tmp_path)})
    assert r.returncode == 0, r.stderr
    assert CFG["builds"]["V1"]["commit"] in r.stdout and "maturin build --release" in r.stdout
    r2 = subprocess.run(["bash", str(ROOT / "scripts/env/build_lance_variant.sh"), "V2", str(tmp_path / "venv2"),
                         "--dry-run"], capture_output=True, text=True, env={**os.environ, "SRC_ROOT": str(tmp_path)})
    assert r2.returncode == 0, r2.stderr
    assert CFG["builds"]["V1"]["commit"] in r2.stdout                     # 基线取 V1 的提交
    assert f"cherry-pick {CFG['builds']['V2']['cherry_pick'][0]}" in r2.stdout
    bad = subprocess.run(["bash", str(ROOT / "scripts/env/build_lance_variant.sh"), "VX", str(tmp_path / "v"),
                          "--dry-run"], capture_output=True, text=True)
    assert bad.returncode != 0


# ---------------------------------------------------------------------------
# 代码 评审（2026-11-11）补充用例
# ---------------------------------------------------------------------------

def _dataset_from_vectors(tmp: Path, vec: np.ndarray) -> str:
    lance = pytest.importorskip("lance")
    import pyarrow as pa

    n, dim = vec.shape
    tbl = pa.table({"row_id": pa.array(np.arange(n)),
                    "vector": pa.FixedSizeListArray.from_arrays(pa.array(vec.astype(np.float32).ravel()), dim)})
    uri = str(tmp / "v.lance")
    lance.write_dataset(tbl, uri, max_rows_per_file=1 << 20)
    return uri


@pytest.mark.parametrize("block_rows", [7, 64, 1000])
@pytest.mark.parametrize("k", [1, 5])
def test_exact_topk_keeps_all_ties_beyond_any_candidate_cap(tmp_path, block_rows, k):
    """200 条完全相同的向量：前 k 名必须是 row_id 最小的 k 条（旧实现固定保留 k+64 个候选会返回 101 等）。"""
    rng = np.random.default_rng(1)
    base = rng.standard_normal(32)
    base /= np.linalg.norm(base)
    vec = np.vstack([np.tile(base, (200, 1)), rng.standard_normal((300, 32))])
    uri = _dataset_from_vectors(tmp_path, vec)
    st = vt.exact_topk(uri, base[None, :].astype(np.float32), {"all": np.ones(500, bool)}, k=k, block_rows=block_rows)
    assert st["all"]["ids"][0].tolist() == list(range(k))


@pytest.mark.parametrize("block_rows", [50, 600])
def test_exact_topk_matches_naive_when_block_exceeds_k(tmp_path, block_rows):
    rng = np.random.default_rng(2)
    vec = rng.standard_normal((600, 48))
    vec[300:340] = vec[0]                      # 混入同距离
    uri = _dataset_from_vectors(tmp_path, vec)
    q = np.vstack([vec[0], rng.standard_normal((5, 48))]).astype(np.float32)
    st = vt.exact_topk(uri, q, {"all": np.ones(600, bool)}, k=10, block_rows=block_rows)
    X = vec.astype(np.float32).astype(np.float64)
    for qi, qq in enumerate(q.astype(np.float64)):
        d = ((X - qq) ** 2).sum(1)
        assert st["all"]["ids"][qi].tolist() == np.lexsort((np.arange(600), d))[:10].tolist()


def test_float32_error_bound_covers_observed_error():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2000, 1024)).astype(np.float32) * 3
    q = rng.standard_normal((4, 1024)).astype(np.float32) * 3
    d32 = (x * x).sum(1)[None, :] - 2 * (q @ x.T) + (q * q).sum(1)[:, None]
    d64 = ((x.astype(np.float64)[None, :, :] - q.astype(np.float64)[:, None, :]) ** 2).sum(-1)
    bound = vt.float32_l2_error_bound(1024, float((x.astype(np.float64) ** 2).sum(1).max()),
                                      (q.astype(np.float64) ** 2).sum(1))
    assert (np.abs(d32 - d64) <= bound[:, None]).all()


def test_sweep_order_prefixes_are_language_stratified():
    langs = ["en"] * 207 + ["de"] * 104 + ["fr"] * 89 + ["ro"] * 7
    order = vd.sweep_order(langs, seed=5)
    assert sorted(order.tolist()) == list(range(len(langs)))
    assert np.array_equal(order, vd.sweep_order(langs, seed=5))
    for n in (20, 100, 200):
        pre = [langs[i] for i in order[:n]]
        for l, cnt in (("en", 207), ("de", 104), ("fr", 89)):
            assert abs(pre.count(l) - n * cnt / len(langs)) <= 1.0, (n, l)
    assert set(langs[i] for i in order[:100]) == {"en", "de", "fr", "ro"}


@pytest.mark.skipif(vr.resident_bytes([Path(__file__)]) is None, reason="需要 fincore")
def test_evict_page_cache_drops_resident_pages(tmp_path):
    if vr.page_cache_storage_violations([tmp_path]):
        pytest.skip("真实缓存回收测试需要磁盘目录；pytest --basetemp 指向磁盘")
    f = tmp_path / "blob.bin"
    f.write_bytes(os.urandom(80 * 1024 * 1024))
    f.read_bytes()
    r = vr.evict_page_cache([tmp_path])
    assert r["resident_before_bytes"] > vr.PAGE_CACHE_RESIDUAL_LIMIT
    assert r["resident_after_bytes"] <= vr.PAGE_CACHE_RESIDUAL_LIMIT and r["isolated"] is True


def test_tmpfs_is_never_reported_as_cache_isolated(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setattr(vr.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "tmpfs\n", ""))
    monkeypatch.setattr(vr, "resident_bytes", lambda paths: 0)
    errors = vr.page_cache_storage_violations([tmp_path])
    assert errors and "tmpfs" in errors[0]
    assert vr.evict_page_cache([tmp_path])["isolated"] is False


def test_strict_run_rejects_tmpfs_before_reading_truth(tmp_path, monkeypatch):
    import argparse
    from scripts.pipelines import run_lance_vector_bench as cli

    monkeypatch.setattr(vr, "page_cache_storage_violations", lambda paths: ["tmpfs: use disk"])
    args = argparse.Namespace(python=["V0=unused"], machine="kunpeng950", work_dir=str(tmp_path), dev=False)
    with pytest.raises(SystemExit, match="tmpfs"):
        cli.cmd_run(args, CFG, {"num_partitions": 16})


def _good_env(cfg, label):
    bc = cfg["builds"][label]
    commit = cfg["builds"][bc["base_build"]]["commit"] if bc.get("base_build") else bc["commit"]
    return {"machine": "aarch64", "lance_version": "14.0.0b15", "supports_pca": "PCA" in bc["features"],
            "native_lib_sha256": "abc",
            "sve": {"hwcap_sve": True, "thread_vector_length_bytes": 32},
            "build_info": {"commit": commit, "cherry_picks": bc.get("cherry_pick") or [],
                           "installed_native_lib_sha256": "abc", "sve_dist_table_built": True}}


def test_build_gate_rejects_missing_or_mismatched_records():
    from scripts.pipelines.run_lance_vector_bench import build_gate_violations as gate

    for label in ("V0", "V1", "V2"):
        assert gate(CFG, label, _good_env(CFG, label), "aarch64") == [], label
    e = _good_env(CFG, "V1")
    e["build_info"] = None
    assert any("BUILD_INFO" in x for x in gate(CFG, "V1", e, "aarch64"))
    e = _good_env(CFG, "V1")
    e["native_lib_sha256"] = "zzz"
    assert any("原生库" in x for x in gate(CFG, "V1", e, "aarch64"))
    e = _good_env(CFG, "V2")
    e["sve"] = {"hwcap_sve": False, "thread_vector_length_bytes": None}
    assert any("SVE 向量长度" in x for x in gate(CFG, "V2", e, "aarch64"))
    e = _good_env(CFG, "V2")
    e["build_info"]["cherry_picks"] = []
    assert any("cherry-pick" in x for x in gate(CFG, "V2", e, "aarch64"))
    assert any("架构" in x for x in gate(CFG, "V0", _good_env(CFG, "V0"), "x86_64"))
    assert gate(CFG, "DEV", {}, None)


def _work_dir_with_truth(tmp: Path) -> Path:
    from runner.vector_bench_data import sha256_file

    wd = tmp / "w"
    (wd / "truth").mkdir(parents=True)
    np.save(wd / "queries.npy", np.zeros((3, 4), np.float32))
    np.save(wd / "queries_sweep_order.npy", np.arange(3))
    (wd / "conditions.json").write_text(json.dumps({"conditions": [{"id": "vector", "rows": 10}]}))
    (wd / "manifest.json").write_text(json.dumps({"queries_sweep_order_sha256": sha256_file(wd / "queries_sweep_order.npy")}))
    np.savez(wd / "truth" / "vector.npz", ids=np.zeros((3, 5), np.int64))
    meta = {"k_max": 5, "queries": 3, "manifest_sha256": sha256_file(wd / "manifest.json"),
            "conditions_sha256": sha256_file(wd / "conditions.json"), "queries_sha256": sha256_file(wd / "queries.npy"),
            "files": {"vector": {"file": "vector.npz", "sha256": sha256_file(wd / "truth" / "vector.npz"),
                                 "subset_rows": 10}}}
    (wd / "truth" / "meta.json").write_text(json.dumps(meta))
    return wd


def test_truth_binding_detects_stale_or_tampered_truth(tmp_path):
    from scripts.pipelines.run_lance_vector_bench import truth_binding_violations as check

    wd = _work_dir_with_truth(tmp_path)
    assert check(wd, 5, check_data=False) == []
    assert any("k_max" in x for x in check(wd, 24, check_data=False))
    assert any("data_fingerprint" in x for x in check(wd, 5))       # 清单没有冻结数据指纹
    (wd / "conditions.json").write_text(json.dumps({"conditions": [{"id": "vector", "rows": 11}]}))
    assert any("conditions.json" in x for x in check(wd, 5, check_data=False))
    wd = _work_dir_with_truth(tmp_path / "b")
    np.savez(wd / "truth" / "vector.npz", ids=np.ones((3, 5), np.int64))
    assert any("被修改" in x for x in check(wd, 5, check_data=False))
    wd = _work_dir_with_truth(tmp_path / "c")
    np.save(wd / "queries.npy", np.zeros((4, 4), np.float32))
    assert check(wd, 5, check_data=False)


def test_data_fingerprint_detects_replaced_files_but_not_index_builds(tmp_path):
    import lance

    uri, _ = _tiny_dataset(tmp_path, n=3000)
    frozen = vd.data_fingerprint(uri)
    assert vd.data_fingerprint_violations(uri, frozen) == []
    vd.build_filter_indexes(uri)                                     # 建索引只加版本与索引文件
    ds = lance.dataset(uri)
    ds.create_index("vector", "IVF_FLAT", num_partitions=4)
    assert vd.data_fingerprint_violations(uri, frozen) == []
    victim = Path(uri) / "data" / frozen["fragments"][0]["files"][0]["path"]
    raw = bytearray(victim.read_bytes())
    raw[len(raw) // 2] ^= 0xFF                                       # 同大小替换
    victim.write_bytes(bytes(raw))
    assert any("片段" in x for x in vd.data_fingerprint_violations(uri, frozen))
    assert vd.data_fingerprint_violations(uri, None)


def _query_record(*, resource_status="ok", isolated=True, violations=0, short=0, recall=0.95, limit="cgroup",
                  dev=False, mode="fixed", all_partitions=False, aborted=None):
    final = {"probe_mode": mode, "param": 8 if mode == "fixed" else 0.5, "all_partitions": all_partitions,
             "aborted": aborted, "partitions_searched": {"p50": 8.0, "p95": 9.0, "exact": True},
             "nprobes": 8, "queries": 10, "recall_mean": recall, "recall": {"p5": recall},
             "recall_below_target_frac": 0.0, "search_latency_s": {"p50": 0.001, "p99": 0.002},
             "end_to_end_latency_s": {"p50": 0.002}, "concurrent": {"qps": 100.0},
             "rows_violating_filter": violations, "queries_short_result": short}
    sweep = {"k": 24, "condition": "vector", "points": [{"nprobes": 8, "recall_mean": recall, "queries": 5,
             "recall_below_target_frac": 0.0, "search_latency_s": {"p50": 0.001}, "qps_single": 1.0,
             "queries_short_result": 0}], "min_param_for_target": 8 if recall >= 0.9 else None,
             "reached_target": recall >= 0.9, "final_reached_target": recall >= 0.9, "stop_reason": None,
             "sweep_queries": 5, "probe_mode": mode, "final": final}
    return {"config": "IVF_RQ_b1", "op": "query", "build": "V1", "tier": "R1", "index_built_by": "V1",
            "index": {"num_bits": 1, "pca_dimension": None},
            "resource": {"status": resource_status, "limit": limit, "page_cache": {"isolated": isolated}},
            "result": {"status": "ok", "sweeps": [sweep]}, "dev_mode": dev}


@pytest.mark.parametrize("kw,exec_ok,correct", [
    ({}, True, True),
    ({"resource_status": "timeout"}, False, True),
    ({"isolated": False}, False, True),
    ({"isolated": None}, False, True),             # fincore 不可用：隔离未确认，不得达标
    ({"limit": "none"}, False, True),
    ({"dev": True}, False, True),
    ({"violations": 3}, True, False),
    ({"short": 1}, True, True),                    # 固定模式部分分区：覆盖不足，只记录
    ({"short": 1, "all_partitions": True}, True, False),
    ({"short": 1, "mode": "dynamic"}, True, False),
])
def test_report_separates_execution_correctness_and_recall(kw, exec_ok, correct):
    from runner.vector_bench_report import render, summarize

    t = summarize([_query_record(**kw)])["targets"][0]
    assert (t["exec_ok"], t["correct"], t["reached"]) == (exec_ok, correct, exec_ok and correct)
    md = render(summarize([_query_record(**kw)]))
    assert ("| 已验证达标 |" in md) == (exec_ok and correct)
    assert ("，动态 nprobes（search_effort）" in md) == (kw.get("mode") == "dynamic")


def test_report_accepts_by_full_set_even_if_sweep_subset_missed():
    from runner.vector_bench_report import render, summarize

    rec = _query_record()
    rec["result"]["sweeps"][0].update(reached_target=False, min_param_for_target=None, stop_reason="grid_exhausted")
    s = summarize([rec])
    assert s["targets"][0]["reached"]                       # 子集只用于选参数，不否决全量达标
    assert "已验证达标（扫描子集未达）" in render(s)


def test_report_final_over_latency_cap_is_not_reached():
    from runner.vector_bench_report import render, summarize

    rec = _query_record()
    f = rec["result"]["sweeps"][0]["final"]
    f.update(latency_cap_s=0.1, search_latency_s={**f["search_latency_s"], "mean": 0.1675})
    s = summarize([rec])
    assert s["targets"][0]["correct"] and not s["targets"][0]["reached"]
    assert "未达（最终测量 latency_cap）" in render(s)


def test_report_aborted_final_is_not_reached_nor_incorrect():
    from runner.vector_bench_report import render, summarize

    s = summarize([_query_record(aborted="latency_cap")])
    t = s["targets"][0]
    assert t["correct"] and not t["reached"]
    assert "未达（最终测量 latency_cap）" in render(s)


@pytest.mark.parametrize("kw,dev,n_fail", [
    ({}, False, 0), ({"violations": 3}, False, 1), ({"isolated": False}, False, 1), ({"isolated": None}, False, 1),
    ({"limit": "none", "dev": True}, True, 0), ({"limit": "none", "dev": True, "violations": 2}, True, 1),
    ({"recall": 0.5}, False, 0),                   # 召回未达是结果，不是失败
])
def test_step_failures_share_report_judgement(kw, dev, n_fail):
    assert len(vrun.step_failures(_query_record(**kw), dev_mode=dev)) == n_fail


def test_unsupported_query_is_a_failure_not_a_crash():
    from runner.vector_bench_report import summarize

    rec = {**_query_record(), "result": {"status": "unsupported", "reason": "无 search_effort"}}
    fails = vrun.step_failures(rec, dev_mode=True)
    assert len(fails) == 1 and "search_effort" in fails[0]
    s = summarize([rec])
    assert len(s["failures"]) == 1 and not s["targets"]


def test_orchestrate_keeps_records_and_cleans_up_after_unsupported_query(tmp_path, monkeypatch):
    def fake_run_limited(argv, tier, **kw):
        op, out = argv[argv.index("--op") + 1], Path(argv[argv.index("--out") + 1])
        body = {"build": {"status": "ok", "build_s": 1.0, "index_bytes": 1},
                "query": {"status": "unsupported", "reason": "无 search_effort"}, "drop": {"status": "ok"}}[op]
        out.write_text(json.dumps(body))
        return {"status": "ok", "limit": "cgroup", "page_cache": {"isolated": True}}

    monkeypatch.setattr(vr, "run_limited", fake_run_limited)
    task = {"num_partitions": 4, "matrix": {"num_bits": [1], "pca_dimensions": []}}
    out = tmp_path / "out"
    _, failures = vrun.orchestrate(work_dir=tmp_path, task=task, cfg=CFG, machine="kunpeng950", pythons={"V0": "p0"},
                                   tiers=["R1"], build_tier="R1", allow_unlimited=True, cold=False, out_dir=out)
    ops = [json.loads(line)["op"] for line in (out / "results.jsonl").read_text().splitlines()]
    assert ops == ["build", "query", "drop"]                # 查询记录落盘，索引照常清理
    assert any("查询不支持" in f for f in failures)
    assert json.loads((out / "failures.json").read_text()) == failures

    # 判定本身出错也不得丢记录、跳过清理
    monkeypatch.setattr(vrun, "step_failures", lambda rec, dev_mode: (_ for _ in ()).throw(KeyError("sweeps")))
    out2 = tmp_path / "out2"
    _, failures = vrun.orchestrate(work_dir=tmp_path, task=task, cfg=CFG, machine="kunpeng950", pythons={"V0": "p0"},
                                   tiers=["R1"], build_tier="R1", allow_unlimited=True, cold=False, out_dir=out2)
    assert [json.loads(x)["op"] for x in (out2 / "results.jsonl").read_text().splitlines()] == ["build", "query", "drop"]
    assert len(failures) == 3 and all("结果判定出错" in f for f in failures)


@pytest.mark.parametrize("dev", [False, True])
def test_run_rejects_env_without_search_effort_before_building(tmp_path, monkeypatch, dev):
    import argparse
    from scripts.pipelines import run_lance_vector_bench as cli

    monkeypatch.setattr(vr, "page_cache_storage_violations", lambda paths: [])
    monkeypatch.setattr(cli, "truth_binding_violations", lambda *a, **k: [])
    monkeypatch.setattr(cli, "_probe_envs", lambda pythons: {"V0": {**_good_env(CFG, "V0"), "lance_version": "8.0.1",
                                                                     "supports_search_effort": False}})
    monkeypatch.setattr(vrun, "orchestrate", lambda **kw: pytest.fail("不得进入建索引"))
    args = argparse.Namespace(python=["V0=unused"], machine="kunpeng950", work_dir=str(tmp_path), dev=dev,
                              out=str(tmp_path / "out"))
    with pytest.raises(SystemExit, match="search_effort"):
        cli.cmd_run(args, CFG, {"num_partitions": 16})


def _fake_limited(log):
    def run(argv, tier, **kw):
        op, out = argv[argv.index("--op") + 1], Path(argv[argv.index("--out") + 1])
        log.append((op, argv[0]))
        body = {"status": "ok"}
        if op == "build":
            body.update(build_s=1.0, index_bytes=1, index_uuid=f"u{len(log)}",
                        index_fingerprint={"combined_sha256": f"f{len(log)}"})
        if op == "query":
            body.update(sweeps=[])
        out.write_text(json.dumps(body))
        return {"status": "ok", "limit": "cgroup", "page_cache": {"isolated": True}}
    return run


def test_orchestrate_repeats_builds_and_alternates_order(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(vr, "run_limited", _fake_limited(log))
    task = {"num_partitions": 4, "build_repeats": 2, "matrix": {"num_bits": [1], "pca_dimensions": []}}
    out = tmp_path / "out"
    vrun.orchestrate(work_dir=tmp_path, task=task, cfg=CFG, machine="kunpeng950",
                     pythons={"V0": "p0", "V1": "p1", "V2": "p2"}, tiers=["R1"], build_tier="R1",
                     allow_unlimited=True, cold=False, out_dir=out)
    recs = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    seq = [(r["build_repeat_id"], r["op"], r["build"]) for r in recs]
    assert seq == [(0, "build", "V0"), (0, "query", "V0"), (0, "drop", "V0"),
                   (0, "build", "V1"), (0, "query", "V1"), (0, "query", "V2"), (0, "drop", "V1"),
                   (1, "build", "V1"), (1, "query", "V2"), (1, "query", "V1"), (1, "drop", "V1"),
                   (1, "build", "V0"), (1, "query", "V0"), (1, "drop", "V0")]
    assert all(r["build_repeats_planned"] == 2 for r in recs)
    for rep_id in (0, 1):                                    # V2 与 V1 读同一次构建的同一索引
        q = [r for r in recs if r["op"] == "query" and r["build_repeat_id"] == rep_id and r["index_built_by"] == "V1"]
        b = [r for r in recs if r["op"] == "build" and r["build_repeat_id"] == rep_id and r["build"] == "V1"][0]
        assert {r["index_uuid"] for r in q} == {b["result"]["index_uuid"]}
    assert json.loads((out / "plan.json").read_text())["build_repeats"] == 2


def test_index_fingerprint_full_and_partial(tmp_path, monkeypatch):
    d = tmp_path / "idx"
    d.mkdir()
    (d / "small.idx").write_bytes(b"a" * 10)
    (d / "big.idx").write_bytes(b"b" * 100)
    monkeypatch.setattr(vrun, "FINGERPRINT_FULL_MAX_BYTES", 50)
    monkeypatch.setattr(vrun, "FINGERPRINT_PART_BYTES", 8)
    fp = vrun.index_fingerprint(d)
    assert fp["files"]["small.idx"]["kind"] == "full" and fp["files"]["big.idx"]["kind"] == "head_tail"
    assert not fp["complete"]
    (d / "big.idx").write_bytes(b"b" * 50 + b"c" + b"b" * 49)          # 中间改动：部分指纹看不出
    assert vrun.index_fingerprint(d)["combined_sha256"] == fp["combined_sha256"]
    (d / "small.idx").write_bytes(b"a" * 9 + b"z")
    assert vrun.index_fingerprint(d)["combined_sha256"] != fp["combined_sha256"]


def test_build_randomness_records_seeds_and_uncontrolled_stages():
    class Pca:
        sampling_seed, rotation_seed, random_rotation, sample_size = 42, 5, False, 65536

    r = vrun.build_randomness({"pca": Pca()})
    assert r["pca_seeds"] == {"sampling_seed": 42, "rotation_seed": 5, "random_rotation": False, "sample_size": 65536}
    assert r["bitwise_reproducible"] is False and r["python_seed_covers_all"] is False
    assert any("k-means" in x for x in r["uncontrolled"]) and any("RQ" in x for x in r["uncontrolled"])
    assert vrun.build_randomness({})["pca_seeds"] is None


def test_repeat_groups_are_conservative_and_never_pick_best():
    from runner.vector_bench_report import render, repeat_verdict, summarize

    assert repeat_verdict(3, 3, 3) == "稳定达标"
    assert repeat_verdict(3, 3, 2) == "不稳定" and repeat_verdict(3, 3, 0) == "未达"
    assert repeat_verdict(3, 2, 2).startswith("缺 1 次")
    recs = []
    for rep_id, recall in enumerate((0.95, 0.85, 0.92)):
        r = _query_record(recall=recall)
        r.update(build_repeat_id=rep_id, build_repeats_planned=3)
        recs.append(r)
    s = summarize(recs)
    g = s["repeat_groups"][0]
    assert (g["planned"], g["completed"], g["accepted"], g["verdict"]) == (3, 3, 2, "不稳定")
    assert (g["recall"]["median"], g["recall"]["min"], g["recall"]["max"]) == (0.92, 0.85, 0.95)
    md = render(s)
    assert "构建重复汇总" in md and "| 不稳定 |" in md
    s = summarize(recs[:2])                                  # 第 3 次缺测：不得判稳定
    assert s["repeat_groups"][0]["verdict"].startswith("缺 1 次")


def test_orchestrate_rejects_empty_or_partial_plans(tmp_path):
    task = {"num_partitions": 4, "matrix": {"num_bits": [1], "pca_dimensions": [256]}}
    kw = dict(work_dir=tmp_path, task=task, cfg=CFG, machine="kunpeng950", tiers=["R1"], build_tier="R1",
              allow_unlimited=True, cold=False, out_dir=tmp_path / "out")
    with pytest.raises(RuntimeError, match="计划为空"):
        vrun.orchestrate(pythons={"V2": "p2"}, **kw)
    with pytest.raises(RuntimeError, match="不会被执行"):
        vrun.orchestrate(pythons={"V0": "p0", "V2": "p2"}, **kw)
    with pytest.raises(RuntimeError, match="不会被执行"):
        vrun.orchestrate(pythons={"V0": "p0", "V2": "p2"}, **{**kw, "machine": "epyc9654"})
    with pytest.raises(RuntimeError, match="不在本机计划内"):
        vrun.orchestrate(pythons={"V0": "p0"}, only_configs=["IVF_RQ_b1_pca256"], **kw)


def test_pilot_declares_the_formal_operators_and_tiers():
    """Pilot 曾缺算子声明（统一入口判"声明≠执行"，跑完仍记失败），档位也停在 R1+R2 / R1 建索引。"""
    import json
    from pathlib import Path
    tasks = Path(__file__).resolve().parents[1] / "tasks"
    pilot = json.loads((tasks / "pipeline_lance_vector_search_pilot.json").read_text(encoding="utf-8"))
    formal = json.loads((tasks / "pipeline_lance_vector_search_v1.json").read_text(encoding="utf-8"))
    assert pilot["pipeline"] == formal["pipeline"]
    assert (pilot["tiers"], pilot["build_tier"]) == (formal["tiers"], formal["build_tier"]) == (["R1"], "B")
