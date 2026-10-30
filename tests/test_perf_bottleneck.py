"""相6:逐算子聚合(run_perf_rounds.agg_op_timings) + CPU/RSS 摘要(perf_sample.summarize)。纯函数 dev 真跑。"""
from __future__ import annotations

from runner import run_perf_rounds as rounds
from scripts.profiling import perf_sample as sample


def test_agg_op_timings_median_and_share():
    r1 = [{"dj_ops": "clean_html_mapper", "elapsed_s": 1.0, "order": 0},
          {"dj_ops": "document_minhash_deduplicator", "elapsed_s": 9.0, "order": 1}]
    r2 = [{"dj_ops": "clean_html_mapper", "elapsed_s": 1.2, "order": 0},
          {"dj_ops": "document_minhash_deduplicator", "elapsed_s": 8.8, "order": 1}]
    r3 = [{"dj_ops": "clean_html_mapper", "elapsed_s": 1.1, "order": 0},
          {"dj_ops": "document_minhash_deduplicator", "elapsed_s": 9.2, "order": 1}]
    agg = rounds.agg_op_timings([r1, r2, r3])
    assert [a["dj_ops"] for a in agg] == ["clean_html_mapper", "document_minhash_deduplicator"]
    assert agg[0]["median_s"] == 1.1 and agg[1]["median_s"] == 9.0
    # minhash 占大头
    assert agg[1]["share"] > 0.8
    assert abs(sum(a["share"] for a in agg) - 1.0) < 0.01


def test_agg_op_timings_empty():
    assert rounds.agg_op_timings([]) == []


def test_summarize_cpu_bound():
    # 4 线程锁;平均跑满 ~3.8 核 → CPU-bound
    s = sample.summarize([{"cpu_pct": 380, "rss_mb": 1000}, {"cpu_pct": 400, "rss_mb": 1100}], threads=4)
    assert s["cpu_bound"] is True
    assert s["cores_busy_mean"] >= 3.0
    assert s["rss_mb_peak"] == 1100


def test_summarize_not_cpu_bound():
    # 只跑满 ~1 核(GIL/单线程) → 非 CPU-bound
    s = sample.summarize([{"cpu_pct": 100, "rss_mb": 500}, {"cpu_pct": 110, "rss_mb": 520}], threads=4)
    assert s["cpu_bound"] is False
    assert s["cores_busy_mean"] < 1.5


def test_summarize_empty():
    assert sample.summarize([], threads=4)["cpu_bound"] is False
