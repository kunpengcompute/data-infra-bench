"""文本 MinHash-LSH 近似去重：参数口径、新 pipeline 声明、Daft 原生五步语义。

端到端用例需真 daft，.venv 自动 skip。
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest

from runner.minhash_lsh import MinHashLSHParams

ROOT = Path(__file__).parents[1]
NEW_TASK = ROOT / "tasks" / "pipeline_text_fineweb_minhash_lsh.json"
TXT1_TASK = ROOT / "tasks" / "pipeline_text_fineweb_full_min.json"


def _ops(path: Path) -> list[str]:
    return [s["dj_ops"] for s in json.loads(path.read_text(encoding="utf-8"))["pipeline"]]


def _words(prefix: str, n: int = 200) -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


def test_dj_params_map_to_native_params():
    p = MinHashLSHParams.from_dj_params({"tokenization": "space", "window_size": 5, "lowercase": True,
                                         "num_permutations": 64, "num_bands": 8, "num_rows_per_band": 8})
    assert p.as_dict() == {"num_hashes": 64, "bands": 8, "rows_per_band": 8, "ngram_size": 5, "seed": 1}


@pytest.mark.parametrize("params, match", [
    ({"num_permutations": 64, "num_bands": 8, "num_rows_per_band": 4}, "must equal"),
    ({"num_permutations": 60, "num_bands": 8}, "divisible"),
    ({"tokenization": "character"}, "tokenization"),
    ({"lowercase": False}, "lowercase"),
    ({"ignore_pattern": r"\d"}, "ignore_pattern"),
    ({"num_permutation": 64}, "unsupported"),
])
def test_unsupported_or_inconsistent_params_fail_loudly(params, match):
    with pytest.raises(ValueError, match=match):
        MinHashLSHParams.from_dj_params(params)


def test_new_pipeline_only_swaps_dedup_and_adds_lance_sink():
    new, txt1 = _ops(NEW_TASK), _ops(TXT1_TASK)
    assert "document_deduplicator" in txt1, "TXT-1 itself must keep exact dedup"
    expected = [("document_minhash_deduplicator" if op == "document_deduplicator" else op) for op in txt1]
    assert new == expected + ["write_lance"]
    task = json.loads(NEW_TASK.read_text(encoding="utf-8"))
    # 冻结近重复 fixture + 冻结源文档 ID；清洗走 DJ 官方算子，与 DJ 侧同一套
    assert task["input"]["fixture_id"] == "text_neardup_s0"
    assert task["input"]["id_field"] == "source_doc_id"
    assert task["engine_overrides"]["official_text_ops"] is True
    step = next(s for s in task["pipeline"] if s["dj_ops"] == "document_minhash_deduplicator")
    p = MinHashLSHParams.from_dj_params(step["params"])
    assert (p.num_hashes, p.bands, p.rows_per_band) == (64, 8, 8)


def _run_dedup(texts, params):
    """返回 (保留的文本，按输入顺序), 物理计划文本。"""
    daft = pytest.importorskip("daft")
    from runner.pipeline_builder import _apply_deduplicator

    df = daft.from_pydict({"text": texts, "source_doc_id": list(range(len(texts)))})
    step = {"dj_ops": "document_minhash_deduplicator", "params": params}
    out, field = _apply_deduplicator(df, "text", step, id_field="source_doc_id")
    plan = io.StringIO()
    out.explain(show_all=True, file=plan)
    kept = set(out.to_pydict()[field])
    return [t for t in texts if t in kept], plan.getvalue().lower()


PARAMS = {"window_size": 5, "num_permutations": 64, "num_bands": 8, "num_rows_per_band": 8}


def _dj_space_tokens(text: str) -> list[str]:
    """DJ split_on_whitespace(text.lower())：只按空格切、丢空词（参照实现，不依赖 DJ）。"""
    return [w for w in re.split(" ", text.lower()) if w]


def test_tokenization_matches_dj_space_rule():
    daft = pytest.importorskip("daft")
    from daft import col

    from runner.minhash_lsh import dj_space_tokens_text

    texts = ["A  b   C d e", "  lead and trail  ", "line one\nline two  x y", "tab\there  too", "", "   "]
    got = daft.from_pydict({"t": texts}).with_column("n", dj_space_tokens_text(col("t"))).to_pydict()["n"]
    assert [g.split(" ") if g else [] for g in got] == [_dj_space_tokens(t) for t in texts]


def test_keeps_first_occurrence_of_exact_case_space_and_near_duplicates():
    base = _words("alpha")
    near = list(base)
    near[100] = "changed"            # Jaccard over 5-word shingles ~0.95 -> collides in some band
    alpha = " ".join(base)
    texts = [
        " ".join(near),                                       # first occurrence of the cluster
        alpha,                                                # near duplicate
        alpha,                                                # exact duplicate
        "  " + alpha.upper().replace(" ", "   ") + " ",       # differs only by case / spaces
        " ".join(_words("beta")),                             # unrelated
    ]
    kept, plan = _run_dedup(texts, PARAMS)
    assert kept == [texts[0], texts[4]]
    assert not any(m in plan for m in ("python udf", "pyudf", "actorpoolproject")), "native path must be zero-UDF"


def test_texts_shorter_than_window_are_dropped_like_dj():
    kept, _ = _run_dedup(["a b c d", "one two three four five six", "solo"], PARAMS)
    assert kept == ["one two three four five six"]


def _chain(n: int, reverse: bool = False):
    """n 个文档首尾相连成一条链：第 i 个与第 i+1 个同桶。reverse=True 时最小 ID 在链的远端。"""
    daft = pytest.importorskip("daft")
    from daft import col

    from runner.minhash_lsh import REP_COL

    order = list(range(n))[::-1] if reverse else list(range(n))
    ids, bidx, bkey = [], [], []
    for pos in range(n - 1):
        for doc in (order[pos], order[pos + 1]):
            ids.append(doc); bidx.append(pos % 8); bkey.append(pos)
    buckets = daft.from_pydict({"id": ids, "band_idx": bidx, "band_hash": bkey})
    labels = daft.from_pydict({"id": list(range(n))}).with_column(REP_COL, col("id"))
    return buckets, labels


def test_propagation_merges_chains_into_one_component():
    """A~B（桶1）、B~C（桶2）、A≁C：并查集口径只留 A；D 独立保留。"""
    daft = pytest.importorskip("daft")
    from daft import col

    from runner.minhash_lsh import REP_COL, propagate_min_labels

    buckets = daft.from_pydict({
        "id": [1, 2, 2, 3, 4, 1, 3, 4],
        "band_idx": [0, 0, 1, 1, 0, 1, 0, 1],
        "band_hash": [10, 10, 20, 20, 40, 11, 30, 41],
    })
    labels = daft.from_pydict({"id": [1, 2, 3, 4]}).with_column(REP_COL, col("id"))
    got, diag = propagate_min_labels(buckets, labels, "id", num_docs=4)
    assert got.sort("id").to_pydict() == {"id": [1, 2, 3, 4], REP_COL: [1, 1, 1, 4]}
    assert diag["propagation_changed_per_round"][-1] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_chain_longer_than_64_hops_converges_in_log_rounds(reverse):
    from runner.minhash_lsh import REP_COL, propagate_min_labels

    n = 300
    buckets, labels = _chain(n, reverse=reverse)
    got, diag = propagate_min_labels(buckets, labels, "id", num_docs=n)
    assert set(got.to_pydict()[REP_COL]) == {0}
    # 无指针跳跃时要 ~n 轮；对数收敛应远小于链长
    assert diag["propagation_rounds"] <= 2 * n.bit_length() + 2, diag


def test_propagation_guard_reports_instead_of_returning_partial_labels(monkeypatch):
    import runner.minhash_lsh as m

    buckets, labels = _chain(100)
    monkeypatch.setattr(m, "max_propagation_rounds", lambda num_docs: 2)
    with pytest.raises(RuntimeError, match="did not converge in 2 rounds"):
        m.propagate_min_labels(buckets, labels, "id", num_docs=100)


@pytest.mark.parametrize("policy", ["end", "per_op"])
def test_eager_barrier_time_is_counted_in_elapsed(policy, tmp_path):
    """原生 MinHash-LSH 在构建计划时就物化：这段 wall time 必须进 elapsed_s 和算子计时。"""
    pytest.importorskip("daft")
    from runner.pipeline_builder import run_daft_text_pipeline

    lance = pytest.importorskip("lance")
    pa = pytest.importorskip("pyarrow")
    texts = [" ".join(_words(p, 60)) for p in ("a", "b", "c")] * 2 + ["x y"]
    uri = str(tmp_path / "docs.lance")
    lance.write_dataset(pa.table({"text": texts, "source_doc_id": list(range(len(texts)))}), uri)
    pipeline = [{"dj_ops": "document_minhash_deduplicator", "category": "deduplicator", "params": PARAMS}]
    resolved = {"kind": "lance", "lance_path": uri, "field": "text", "id_field": "source_doc_id",
                "rows": len(texts), "dataset_uri": uri}
    res = run_daft_text_pipeline(resolved, pipeline,
                                 cluster_profile={"use_ray": False, "materialize_policy": policy})
    (barrier,) = res["eager_barriers"]
    parts = ("upstream_materialize_s", "minhash_signature_s", "lsh_buckets_s", "component_propagation_s")
    # _public_eager_stats 把 5 个秒数各自四舍五入到 6 位：4 段之和与总数最多差 2.5e-6
    assert barrier["eager_total_s"] >= sum(barrier[k] for k in parts) - 3e-6 > 0
    assert barrier["rows_in"] == 7 and barrier["rows_too_short_dropped"] == 1
    assert res["output_rows"] == 3
    op = next(o for o in res["operator_timings"] if o["dj_ops"] == "document_minhash_deduplicator")
    tol = 1e-6  # 指标里的分段秒数四舍五入到 6 位
    assert op["elapsed_s"] >= barrier["eager_total_s"] - tol
    assert res["elapsed_s"] >= barrier["eager_total_s"] - tol
    tb = res["timing_breakdown"]
    assert abs(tb["check"]["delta_s"]) < 1e-3, tb


def test_native_path_refuses_runtime_generated_ids():
    """没有冻结源文档 ID 就不能声称“保留源输入第一条”：显式报错，不退回运行期 ID。"""
    daft = pytest.importorskip("daft")
    from runner.pipeline_builder import _apply_deduplicator

    with pytest.raises(ValueError, match="frozen source document ID"):
        _apply_deduplicator(daft.from_pydict({"text": ["a b c d e f"]}), "text",
                            {"dj_ops": "document_minhash_deduplicator", "params": PARAMS})


def test_step_without_params_keeps_legacy_implementation(monkeypatch):
    """text_corpus_minhash_dedup 不带参数：必须仍走原单 band 实现，结果不漂移。"""
    pytest.importorskip("daft")
    import runner.pipeline_builder as pb

    called = []
    monkeypatch.setattr(pb, "_apply_native_minhash_lsh", lambda *a, **k: called.append(1))
    import daft
    pb._apply_deduplicator(daft.from_pydict({"text": ["a b c"]}), "text",
                           {"dj_ops": "document_minhash_deduplicator"})
    assert called == []
