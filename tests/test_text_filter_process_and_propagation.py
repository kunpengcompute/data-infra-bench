"""PR 7 的回归保护：模型 filter 子进程执行、执行记录、原生传播子进程的结果一致与失败路径。

覆盖 代码 2026-11-09 审核的 P0：
- 默认开关（两个模型 filter 走 use_process，其余 filter 行式）、空串全部关闭；
- 子进程 filter 真正在别的进程里执行；
- 结果里记录每个 filter 的执行方式和实现来源，运行期用了桩的结果 golden 拒绝；
- 原生传播与当前 runner 传播逐 ID 一致；子进程失败、超时都报错且清理临时文件；
- Ray 在模块外已初始化时，worker 子进程 import 不到产线代码要报错，不再静默跳过。

需要 daft 的用例在无 daft 环境自动 skip；纯逻辑用例不依赖 daft。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODEL_FILTERS = {"language_id_score_filter", "perplexity_filter"}
_IMAGE_CPU_OPS = {"download_file_mapper", "image_shape_filter", "image_aspect_ratio_filter", "image_size_filter", "image_blur_mapper",
                  "image_deduplicator", "image_clip_vectorize_mapper"}


# ─────────────────────────── 默认开关 ───────────────────────────

def test_default_process_ops_are_model_filters_and_image_cpu_steps(monkeypatch):
    pytest.importorskip("daft")
    from runner.pipeline_builder import process_udf_ops

    monkeypatch.delenv("VOLC_PROCESS_UDF_OPS", raising=False)
    assert process_udf_ops() == frozenset(_MODEL_FILTERS | _IMAGE_CPU_OPS)


@pytest.mark.parametrize("raw, expected", [
    ("", frozenset()),
    (" , ", frozenset()),
    ("alphanumeric_filter", frozenset({"alphanumeric_filter"})),
    (" perplexity_filter , alphanumeric_filter ", frozenset({"perplexity_filter", "alphanumeric_filter"})),
])
def test_process_ops_env_override(monkeypatch, raw, expected):
    pytest.importorskip("daft")
    from runner.pipeline_builder import process_udf_ops

    monkeypatch.setenv("VOLC_PROCESS_UDF_OPS", raw)
    assert process_udf_ops() == expected


def _filter_step(dj_ops: str) -> dict:
    return {"dj_ops": dj_ops, "category": "filter", "params": {}}


@pytest.mark.parametrize("env, expected_process", [
    (None, _MODEL_FILTERS),
    ("", set()),
    ("alphanumeric_filter", {"alphanumeric_filter"}),
])
def test_apply_single_step_records_mode_per_filter(monkeypatch, env, expected_process):
    """只构建计划、不执行：每个 filter 的执行方式按开关记录，其余 filter 保持行式。"""
    daft = pytest.importorskip("daft")
    from runner.pipeline_builder import _apply_single_step

    if env is None:
        monkeypatch.delenv("VOLC_PROCESS_UDF_OPS", raising=False)
    else:
        monkeypatch.setenv("VOLC_PROCESS_UDF_OPS", env)
    monkeypatch.setenv("VOLC_REAL_TEXT_OPS", "0")   # 困惑度用桩，构建计划不需要 KenLM 模型
    df = daft.from_pydict({"text": ["hello world"]})
    records: list[dict] = []
    ops = ["alphanumeric_filter", "language_id_score_filter", "perplexity_filter"]
    for seq, op in enumerate(ops):
        df, _ = _apply_single_step(df, "text", _filter_step(op), seq=seq, filter_execution=records)

    assert [r["dj_ops"] for r in records] == ops
    assert [r["order"] for r in records] == [0, 1, 2]
    for r in records:
        assert r["mode"] == ("use_process" if r["dj_ops"] in expected_process else "row"), r
        assert r["impl"] and "is_stub" in r


def test_stub_perplexity_is_flagged_and_real_impls_are_not(monkeypatch):
    daft = pytest.importorskip("daft")
    from runner.pipeline_builder import _apply_single_step

    monkeypatch.setenv("VOLC_REAL_TEXT_OPS", "0")
    df = daft.from_pydict({"text": ["hello world"]})
    records: list[dict] = []
    for seq, op in enumerate(["alphanumeric_filter", "perplexity_filter"]):
        df, _ = _apply_single_step(df, "text", _filter_step(op), seq=seq, filter_execution=records)
    by_op = {r["dj_ops"]: r for r in records}
    assert by_op["perplexity_filter"]["is_stub"] is True
    assert by_op["perplexity_filter"]["impl"].startswith("ops.spec_stub_ops.")
    assert by_op["alphanumeric_filter"]["is_stub"] is False


@pytest.mark.parametrize("real, impl, is_stub", [
    ("0", "ops.spec_stub_ops.dj_perplexity_ok", True),
    ("1", "ops.datajuicer_official_text_ops.dj_official_perplexity", False),
])
def test_origin_sees_through_registry_param_binding(monkeypatch, real, impl, is_stub):
    """带参数时 registry 会把实现包进绑定闭包：记录必须指向被绑定的真实实现，桩不能借闭包漏检。"""
    daft = pytest.importorskip("daft")
    import inspect

    from registry import resolve_filter_fn
    from runner.pipeline_builder import _apply_single_step, callable_origin

    monkeypatch.setenv("VOLC_REAL_TEXT_OPS", real)
    params = {"max_ppl": 1500}
    fn = resolve_filter_fn("perplexity_filter", params)
    assert fn.__qualname__.endswith("_bind_params.<locals>._fn")      # 确实经过了绑定
    assert list(inspect.signature(fn).parameters)[0] == "s"            # 绑定后的签名不被改写
    assert callable_origin(fn) == {"impl": impl, "is_stub": is_stub}

    records: list[dict] = []
    step = {"dj_ops": "perplexity_filter", "category": "filter", "params": params}
    _apply_single_step(daft.from_pydict({"text": ["hello world"]}), "text", step, seq=0,
                       filter_execution=records)
    assert (records[0]["impl"], records[0]["is_stub"]) == (impl, is_stub)


def test_callable_origin_unwraps_partial():
    pytest.importorskip("daft")
    import functools

    from ops.spec_stub_ops import dj_perplexity_ok
    from runner.pipeline_builder import callable_origin

    got = callable_origin(functools.partial(dj_perplexity_ok, max_ppl=10))
    assert got == {"impl": "ops.spec_stub_ops.dj_perplexity_ok", "is_stub": True}


# ─────────────────────────── 子进程里真的执行 ───────────────────────────

def test_use_process_filter_runs_outside_driver_process(tmp_path):
    """use_process=True 的 filter 在别的进程里执行；行式 filter 在 driver 进程里执行。"""
    daft = pytest.importorskip("daft")
    from daft import col

    from runner.pipeline_builder import _make_filter_udf

    def recorder(log: Path):
        def fn(s: str) -> bool:     # 局部函数：cloudpickle 按值序列化，子进程不需要 import 本测试模块
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(f"{os.getpid()}\n")
            return len(s) > 1
        return fn

    texts = ["aa", "b", "cc", "dd"]
    pids = {}
    for use_process in (False, True):
        log = tmp_path / f"pids_{use_process}.txt"
        udf = _make_filter_udf(recorder(log), use_process=use_process)
        df = daft.from_pydict({"text": texts}).with_column("_ok", udf(col("text"))).where(col("_ok"))
        assert sorted(df.to_pydict()["text"]) == ["aa", "cc", "dd"]
        pids[use_process] = {int(x) for x in log.read_text().split()}

    assert pids[False] == {os.getpid()}
    assert pids[True] and os.getpid() not in pids[True]


def test_pipeline_metrics_carry_filter_execution(monkeypatch, tmp_path):
    pytest.importorskip("daft")
    lance = pytest.importorskip("lance")
    pa = pytest.importorskip("pyarrow")
    from runner.pipeline_builder import run_daft_text_pipeline

    monkeypatch.delenv("VOLC_PROCESS_UDF_OPS", raising=False)
    monkeypatch.setenv("VOLC_REAL_TEXT_OPS", "0")
    texts = ["hello world, this is english text", "short", "another english sentence here"]
    uri = str(tmp_path / "docs.lance")
    lance.write_dataset(pa.table({"text": texts}), uri)
    pipeline = [_filter_step("alphanumeric_filter"), _filter_step("perplexity_filter")]
    resolved = {"kind": "lance", "lance_path": uri, "field": "text", "rows": len(texts), "dataset_uri": uri}
    res = run_daft_text_pipeline(resolved, pipeline,
                                 cluster_profile={"use_ray": False, "materialize_policy": "end"})
    modes = {r["dj_ops"]: r["mode"] for r in res["filter_execution"]}
    assert modes == {"alphanumeric_filter": "row", "perplexity_filter": "use_process"}
    assert res["process_udf_ops"] == sorted(_MODEL_FILTERS | _IMAGE_CPU_OPS)
    assert any(r["is_stub"] for r in res["filter_execution"])


def test_filter_execution_records_params(monkeypatch):
    daft = pytest.importorskip("daft")
    from runner.pipeline_builder import _apply_single_step

    monkeypatch.setenv("VOLC_REAL_TEXT_OPS", "0")
    records: list[dict] = []
    step = {"dj_ops": "perplexity_filter", "category": "filter", "params": {"max_ppl": 1500}}
    _apply_single_step(daft.from_pydict({"text": ["x"]}), "text", step, seq=3, filter_execution=records)
    assert records[0]["params"] == {"max_ppl": 1500} and records[0]["order"] == 3


def test_text_model_cache_candidates_only_for_official_impls(monkeypatch, tmp_path):
    pytest.importorskip("daft")
    from runner.pipeline_builder import text_model_cache_candidates

    (tmp_path / "en.arpa.bin").write_bytes(b"a" * (3 << 20))
    (tmp_path / "lid.176.bin").write_bytes(b"lid")
    monkeypatch.setenv("DATA_JUICER_MODELS_CACHE", str(tmp_path))
    assert text_model_cache_candidates([{"impl": "ops.text_ops.make_alphanumeric_filter.<locals>._filter"}]) is None
    got = text_model_cache_candidates([{"impl": "ops.datajuicer_official_text_ops.dj_official_perplexity"}])
    assert got["models_cache"] == str(tmp_path)
    assert got["evidence"] == "driver_cache_candidates_not_loaded_models"   # 字段自述为诊断信息
    assert set(got["files"]) == {"en.arpa.bin", "lid.176.bin"}           # 不存在的 en.sp.model 不记录
    assert got["files"]["en.arpa.bin"]["bytes"] == 3 << 20
    assert len(got["files"]["lid.176.bin"]["head_tail_sha256"]) == 64


# ─────────────────────────── 结果记录 → golden ───────────────────────────

def test_find_runtime_stub_filters():
    from runner.op_source_policy import find_runtime_stub_filters

    recs = [{"dj_ops": "alphanumeric_filter", "is_stub": False},
            {"dj_ops": "perplexity_filter", "is_stub": True},
            {"dj_ops": "perplexity_filter", "is_stub": True},
            "garbage"]
    assert find_runtime_stub_filters(recs) == ["perplexity_filter"]
    assert find_runtime_stub_filters(None) == []
    assert find_runtime_stub_filters([{"dj_ops": "x"}]) == []   # 没有 is_stub 也没有 impl：不算桩（完整性另查）
    # is_stub 被删或被改成 False，impl 仍是桩模块：照样识别
    assert find_runtime_stub_filters([{"dj_ops": "perplexity_filter",
                                       "impl": "ops.spec_stub_ops.dj_perplexity_ok"}]) == ["perplexity_filter"]
    assert find_runtime_stub_filters([{"dj_ops": "perplexity_filter", "is_stub": False,
                                       "impl": "ops.spec_stub_ops.dj_perplexity_ok"}]) == ["perplexity_filter"]


def test_text_filter_ops_resolve_to_text_filters():
    from registry import TEXT_FILTER_OPS, _ALL_FILTER_REGISTRY, resolve_filter_fn
    from ops.audio_ops import AUDIO_FILTER_REGISTRY
    from ops.image_ops import IMAGE_FILTER_REGISTRY
    from ops.video_ops import VIDEO_FILTER_REGISTRY

    media = set(AUDIO_FILTER_REGISTRY) | set(IMAGE_FILTER_REGISTRY) | set(VIDEO_FILTER_REGISTRY)
    assert not (TEXT_FILTER_OPS & media)
    for op in TEXT_FILTER_OPS - {"perplexity_filter"}:      # perplexity 真实现要模型，另有用例
        assert callable(resolve_filter_fn(op, {}))
    assert "perplexity_filter" in _ALL_FILTER_REGISTRY


_GOOD_TXT01_RECORDS = [
    {"order": 7, "dj_ops": "text_length_filter", "mode": "native_expr", "impl": "daft_native_expression",
     "is_stub": False},
    {"order": 8, "dj_ops": "alphanumeric_filter", "mode": "row",
     "impl": "ops.text_ops.make_alphanumeric_filter.<locals>._filter", "is_stub": False},
    {"order": 9, "dj_ops": "language_id_score_filter", "mode": "use_process",
     "impl": "ops.text_ops.make_language_id_score_filter.<locals>._filter", "is_stub": False},
    {"order": 10, "dj_ops": "perplexity_filter", "mode": "use_process",
     "impl": "ops.datajuicer_official_text_ops.dj_official_perplexity", "is_stub": False},
]


def _drop(records, idx, key):
    out = [dict(r) for r in records]
    out[idx].pop(key)
    return out


def _with(records, idx, **kw):
    out = [dict(r) for r in records]
    out[idx].update(kw)
    return out


@pytest.mark.parametrize("records,expect", [
    (_GOOD_TXT01_RECORDS, None),
    (None, "缺 filter_execution"),
    (_GOOD_TXT01_RECORDS[:3], "perplexity_filter 记录 0 条"),
    (_drop(_GOOD_TXT01_RECORDS, 3, "is_stub"), "is_stub 缺失"),
    (_drop(_GOOD_TXT01_RECORDS, 3, "impl"), "缺 impl"),
    (_with(_GOOD_TXT01_RECORDS, 3, impl="ops.spec_stub_ops.dj_perplexity_ok"), "不一致"),
    (_with(_GOOD_TXT01_RECORDS, 1, is_stub=True), "不一致"),
    (_with(_GOOD_TXT01_RECORDS, 1, mode="fused"), "mode='fused'"),
    (_with(_GOOD_TXT01_RECORDS, 0, mode="row"), "与 impl daft_native_expression 不一致"),
    (_with(_GOOD_TXT01_RECORDS, 1, mode="native_expr"), "不一致"),
])
def test_check_filter_execution(records, expect):
    from runner.op_source_policy import check_filter_execution

    want = ["text_length_filter", "alphanumeric_filter", "language_id_score_filter", "perplexity_filter"]
    errs = check_filter_execution(want, records)
    if expect is None:
        assert errs == []
    else:
        assert any(expect in e for e in errs), errs
    assert check_filter_execution([], None) == []            # task 无文本 filter：不要求记录


def test_classify_result_engine():
    from runner.op_source_policy import classify_result_engine

    assert classify_result_engine({"engine_id": "daft_ray"}) == "daft"
    assert classify_result_engine({"engine_id": "datajuicer_native"}) == "dj"
    assert classify_result_engine({}) == "legacy"
    assert classify_result_engine(None) == "legacy"


def test_manifest_entry_copies_filter_execution():
    from scripts.pipelines.emit_run_manifest import build_run_manifest_entry

    recs = [{"order": 0, "dj_ops": "perplexity_filter", "mode": "use_process",
             "impl": "ops.spec_stub_ops.dj_perplexity_ok", "is_stub": True}]
    task = {"task_id": "pipeline_text_fineweb_full_min@v0",
            "pipeline": [{"dj_ops": "perplexity_filter", "category": "filter"}]}
    _, entry = build_run_manifest_entry(
        task, result_doc={"status": "ok", "metrics": {"output_rows": 1, "filter_execution": recs}})
    assert entry["filter_execution"] == recs
    assert "engine_id" not in entry                          # result_doc 没给 engine_id：不编造
    _, entry = build_run_manifest_entry(
        task, result_doc={"status": "ok", "engine_id": "daft_ray", "metrics": {"output_rows": 1}})
    assert entry["engine_id"] == "daft_ray"


def _golden(tmp_path, entry, *extra):
    pid = "pipeline_text_fineweb_minhash_lsh_v1"
    rj = tmp_path / "r.json"
    rj.write_text(json.dumps({pid: entry}), encoding="utf-8")
    r = subprocess.run([sys.executable, "scripts/validation/check_golden_acceptance.py",
                        "--pipeline-id", pid, "--result-json", str(rj), *extra],
                       cwd=_REPO_ROOT, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_golden_cli_rejects_runtime_stub_filter(tmp_path):
    entry = {"status": "ok", "output_rows": 1, "engine_id": "daft_ray",
             "filter_execution": _with(_GOOD_TXT01_RECORDS, 3, impl="ops.spec_stub_ops.dj_perplexity_ok",
                                       is_stub=True)}
    rc, out = _golden(tmp_path, entry)
    assert rc == 3, out
    assert "[stub-runtime]" in out and "perplexity_filter" in out


# 其余 golden 校验（回读 Lance 等）在这些最小条目上本来就会失败，所以只看 [filter-exec] 是否出现
@pytest.mark.parametrize("entry,expect_tag", [
    ({"engine_id": "daft_ray", "filter_execution": _GOOD_TXT01_RECORDS}, False),
    ({"engine_id": "daft_ray"}, True),                                              # 整份记录被删
    ({"engine_id": "daft_ray", "filter_execution": _drop(_GOOD_TXT01_RECORDS, 3, "is_stub")}, True),
    ({"engine_id": "datajuicer_native"}, False),                                     # DJ：不适用
    ({}, True),                                                                      # 旧结果：缺省拒绝
])
def test_golden_cli_filter_execution_gate(tmp_path, entry, expect_tag):
    rc, out = _golden(tmp_path, {"status": "ok", "output_rows": 1, **entry})
    assert rc == 3, out
    assert ("[filter-exec]" in out) is expect_tag, out
    if entry.get("engine_id") == "datajuicer_native":
        assert "DJ（运行期 filter 记录不适用）" in out


def test_golden_cli_legacy_results_need_explicit_flag(tmp_path):
    rc, out = _golden(tmp_path, {"status": "ok", "output_rows": 1}, "--allow-legacy-results")
    assert "[filter-exec]" not in out and "LEGACY" in out, out


# ─────────────────────────── 原生传播子进程 ───────────────────────────

def _random_buckets(n: int, bands: int, seed: int):
    """确定性的随机分桶：桶值落在小范围里，制造多条链和若干独立文档。"""
    import random

    daft = pytest.importorskip("daft")
    from daft import col

    from runner.minhash_lsh import REP_COL

    rng = random.Random(seed)
    ids, bidx, bkey = [], [], []
    for doc in range(n):
        for band in range(bands):
            ids.append(doc)
            bidx.append(band)
            bkey.append(rng.randrange(n // 2) if rng.random() < 0.3 else 10_000 + doc * bands + band)
    buckets = daft.from_pydict({"id": ids, "band_idx": bidx, "band_hash": bkey})
    labels = daft.from_pydict({"id": list(range(n))}).with_column(REP_COL, col("id"))
    return buckets.collect(), labels.collect()


def _chain_buckets(n: int):
    daft = pytest.importorskip("daft")
    from daft import col

    from runner.minhash_lsh import REP_COL

    ids, bidx, bkey = [], [], []
    for i in range(n - 1):        # i 与 i+1 同桶：一条长度 n 的链
        ids += [i, i + 1]
        bidx += [i % 2, i % 2]
        bkey += [i, i]
    buckets = daft.from_pydict({"id": ids, "band_idx": bidx, "band_hash": bkey})
    labels = daft.from_pydict({"id": list(range(n))}).with_column(REP_COL, col("id"))
    return buckets.collect(), labels.collect()


@pytest.mark.parametrize("case", ["random_s1", "random_s2", "chain_300"])
def test_native_propagation_matches_current_runner_by_id(monkeypatch, tmp_path, case):
    daft = pytest.importorskip("daft")
    from runner.minhash_lsh import REP_COL, propagate_min_labels
    from runner.native_propagation import propagate_in_native_subprocess

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    if case == "chain_300":
        buckets, labels = _chain_buckets(300)
        n = 300
    else:
        n = 400
        buckets, labels = _random_buckets(n, bands=4, seed=int(case[-1]))
    ref, _ = propagate_min_labels(buckets, labels, "id", num_docs=n)
    got, stats = propagate_in_native_subprocess(buckets, labels, "id", num_docs=n)

    assert got.sort("id").to_pydict() == ref.sort("id").to_pydict()
    assert len(set(ref.to_pydict()[REP_COL])) < n          # 用例确实有被合并的文档
    assert stats["propagation_backend"] == "native_subprocess"
    assert stats["native_buckets_ipc_bytes"] > 0 and stats["native_labels_ipc_bytes"] > 0
    assert stats["native_threads"] == 5 and stats["native_timeout_s"] == 3600
    assert not list(tmp_path.glob("native_prop_*")), "成功路径须删掉临时目录"


def _tiny_inputs():
    daft = pytest.importorskip("daft")
    from daft import col

    from runner.minhash_lsh import REP_COL

    buckets = daft.from_pydict({"id": [0, 1], "band_idx": [0, 0], "band_hash": [7, 7]}).collect()
    labels = daft.from_pydict({"id": [0, 1]}).with_column(REP_COL, col("id")).collect()
    return buckets, labels


def test_native_propagation_failure_raises_with_stderr_and_cleans(monkeypatch, tmp_path):
    import runner.native_propagation as np_mod

    buckets, labels = _tiny_inputs()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(np_mod, "_child_cmd", lambda *a, **k: [
        sys.executable, "-c", "import sys; sys.stderr.write('boom-from-child'); sys.exit(3)"])
    with pytest.raises(RuntimeError, match="exited with code 3") as exc:
        np_mod.propagate_in_native_subprocess(buckets, labels, "id", num_docs=2)
    assert "boom-from-child" in str(exc.value)
    assert not list(tmp_path.glob("native_prop_*")), "失败路径也须删掉临时目录"


def test_native_propagation_timeout_raises_and_cleans(monkeypatch, tmp_path):
    import runner.native_propagation as np_mod

    buckets, labels = _tiny_inputs()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("VOLC_DEDUP_NATIVE_TIMEOUT_S", "1")
    monkeypatch.setattr(np_mod, "_child_cmd", lambda *a, **k: [
        sys.executable, "-c", "import time; time.sleep(60)"])
    with pytest.raises(RuntimeError, match="timed out after 1s"):
        np_mod.propagate_in_native_subprocess(buckets, labels, "id", num_docs=2)
    assert not list(tmp_path.glob("native_prop_*"))


def test_native_propagation_child_error_is_surfaced(monkeypatch, tmp_path):
    """子进程里的真实异常（这里是不收敛）通过 stderr 末尾带回父进程。"""
    pytest.importorskip("daft")
    import runner.native_propagation as np_mod

    buckets, labels = _chain_buckets(100)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    real_cmd = np_mod._child_cmd

    def cmd_with_round_cap(*a, **k):
        argv = real_cmd(*a, **k)
        assert argv[1:3] == ["-m", "runner.native_propagation"]
        code = ("import sys, runpy, runner.minhash_lsh as m; m.max_propagation_rounds = lambda n: 2; "
                "sys.argv = ['runner.native_propagation'] + sys.argv[1:]; "
                "runpy.run_module('runner.native_propagation', run_name='__main__')")
        return [argv[0], "-c", code, *argv[3:]]

    monkeypatch.setattr(np_mod, "_child_cmd", cmd_with_round_cap)
    with pytest.raises(RuntimeError, match="did not converge in 2 rounds"):
        np_mod.propagate_in_native_subprocess(buckets, labels, "id", num_docs=100)
    assert not list(tmp_path.glob("native_prop_*"))


@pytest.mark.parametrize("raw", ["0", "-5", "abc", "nan", "inf", "-inf", "1e309"])
def test_native_propagation_rejects_bad_timeout(monkeypatch, raw):
    from runner.native_propagation import native_propagation_timeout_s

    monkeypatch.setenv("VOLC_DEDUP_NATIVE_TIMEOUT_S", raw)
    with pytest.raises(ValueError, match="VOLC_DEDUP_NATIVE_TIMEOUT_S"):
        native_propagation_timeout_s()


def test_native_propagation_threads_env(monkeypatch):
    from runner.native_propagation import native_propagation_threads

    monkeypatch.delenv("VOLC_DEDUP_NATIVE_THREADS", raising=False)
    assert native_propagation_threads() == 5
    monkeypatch.setenv("VOLC_DEDUP_NATIVE_THREADS", "12")
    assert native_propagation_threads() == 12
    monkeypatch.setenv("VOLC_DEDUP_NATIVE_THREADS", "0")
    with pytest.raises(ValueError):
        native_propagation_threads()


def _words(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_minhash_dedup_same_kept_ids_for_both_backends(monkeypatch, tmp_path):
    """整条 MinHash-LSH：原生子进程传播与当前 runner 传播保留同一批 ID，后端字段如实记录。"""
    daft = pytest.importorskip("daft")
    from runner.minhash_lsh import MinHashLSHParams, minhash_lsh_dedup

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    base = [_words(p, 80) for p in ("a", "b", "c", "d")]
    near = [t.replace("a3 ", "zz ") for t in base[:1]] + [t + " tail" for t in base[1:3]]
    texts = base + near + base[:2] + ["x y"]
    params = MinHashLSHParams.from_dj_params(
        {"window_size": 5, "num_permutations": 64, "num_bands": 8, "num_rows_per_band": 8})

    kept, backends = {}, {}
    for flag in ("1", "0"):
        monkeypatch.setenv("VOLC_DEDUP_NATIVE_PROPAGATION", flag)
        df = daft.from_pydict({"text": texts, "source_doc_id": list(range(len(texts)))})
        out, stats = minhash_lsh_dedup(df, id_col="source_doc_id", text_col="text", params=params)
        kept[flag] = sorted(out.to_pydict()["source_doc_id"])
        backends[flag] = stats["propagation_backend"]

    assert kept["1"] == kept["0"]
    assert len(kept["1"]) < len(texts) - 1     # 确实去掉了重复
    assert backends == {"1": "native_subprocess", "0": "current_runner"}


# ─────────────────────────── Ray 已初始化时的环境检查 ───────────────────────────

def test_worker_import_probe_passes_with_repo_on_pythonpath():
    from runner.pipeline_builder import _REPO_ROOT as repo, _WORKER_IMPORT_PROBE  # noqa: N811

    env = {**os.environ, "PYTHONPATH": repo}
    r = subprocess.run([sys.executable, "-c", _WORKER_IMPORT_PROBE, repo], cwd="/", env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_worker_import_probe_fails_without_repo(tmp_path):
    pytest.importorskip("daft")
    from runner.pipeline_builder import _REPO_ROOT as repo, _WORKER_IMPORT_PROBE  # noqa: N811

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", _WORKER_IMPORT_PROBE, repo], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0


def test_ensure_ray_workers_import_repo(monkeypatch):
    pytest.importorskip("daft")
    import runner.pipeline_builder as pb

    calls = []

    def probe(rc):
        def _p(*a, **k):
            calls.append(rc)
            return rc, "stderr-tail"
        return _p

    monkeypatch.setenv("VOLC_PROCESS_UDF_OPS", "")
    monkeypatch.setattr(pb, "_probe_worker_subprocess_import", probe(1))
    pb.ensure_ray_workers_import_repo()            # 没有子进程 filter：不探测
    assert calls == []

    monkeypatch.delenv("VOLC_PROCESS_UDF_OPS", raising=False)
    monkeypatch.setattr(pb, "_probe_worker_subprocess_import", probe(0))
    pb.ensure_ray_workers_import_repo()
    monkeypatch.setattr(pb, "_probe_worker_subprocess_import", probe(1))
    with pytest.raises(RuntimeError, match="stderr-tail"):
        pb.ensure_ray_workers_import_repo()
    assert calls == [0, 1]


def test_init_ray_with_repo_path_checks_when_already_initialized(monkeypatch):
    pytest.importorskip("daft")
    ray = pytest.importorskip("ray")
    import runner.pipeline_builder as pb

    checked = []
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "init", lambda *a, **k: pytest.fail("已初始化时不得再 ray.init"))
    monkeypatch.setattr(pb, "ensure_ray_workers_import_repo", lambda: checked.append(True))
    pb._init_ray_with_repo_path("ray://unused:10001")
    assert checked == [True]


def test_worker_import_probe_on_real_local_ray():
    """真起一个本地 Ray（2 核）：driver 已把仓库加进 PYTHONPATH，worker 子进程能 import 产线代码。"""
    pytest.importorskip("daft")
    ray = pytest.importorskip("ray")
    import runner.pipeline_builder as pb

    if ray.is_initialized():
        pytest.skip("测试进程里已有 Ray，不在这里重建")
    ray.init(address="local", num_cpus=2, include_dashboard=False)
    try:
        rc, err = pb._probe_worker_subprocess_import(timeout_s=120)
        assert rc == 0, err
        pb.ensure_ray_workers_import_repo()
    finally:
        ray.shutdown()


# ─────────────────────────── DJ 侧 HTML 解析依赖 ───────────────────────────

def test_dj_html_parser_preflight(monkeypatch):
    """selectolax.parser 不可导入（selectolax>=1.0）时，含 clean_html_mapper 的 DJ 运行必须直接报依赖错。"""
    import runner.dj_native as dj

    html = [{"dj_ops": "clean_html_mapper"}, {"dj_ops": "text_length_filter"}]
    monkeypatch.setitem(sys.modules, "selectolax.parser", None)       # import 时抛 ImportError
    with pytest.raises(RuntimeError, match="selectolax"):
        dj.ensure_dj_html_parser(html)
    dj.ensure_dj_html_parser([{"dj_ops": "text_length_filter"}])       # 不用 clean_html 不检查
    dj.ensure_dj_html_parser(None)


def _selectolax_major(version: str) -> int:
    return int(version.split(".")[0])


def test_selectolax_below_1_wherever_dj_is_installed():
    """装 py-data-juicer 的每条安装路径都须把 selectolax 约束在 1.0 以下（DJ clean_html 用 selectolax.parser）。

    覆盖 pyproject extras、uv.lock 锁定版本、两份 deploy requirements 与离线安装脚本。
    """
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10 用第三方 tomli
        import tomli as tomllib

    def spec_of(lines: list[str]) -> str:
        return next(x for x in lines if re.match(r"selectolax\b", x))

    # pyproject：含 py-data-juicer 的 extra 都声明 selectolax，且版本 <1.0
    extras = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"]["optional-dependencies"]
    dj_extras = [name for name, deps in extras.items() if any(d.startswith("py-data-juicer") for d in deps)]
    assert dj_extras, "pyproject 里找不到安装 py-data-juicer 的 extra"
    for name in dj_extras:
        spec = spec_of(extras[name])
        assert spec == "selectolax==0.4.10", (name, spec)

    # uv.lock：锁定版本 <1.0，且两个 extra 的约束都已进锁（pyproject 改过但未重新加锁时失败）
    lock = tomllib.loads((_REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = [p["version"] for p in lock["package"] if p["name"] == "selectolax"]
    assert locked and all(_selectolax_major(v) < 1 for v in locked), locked
    me = next(p for p in lock["package"] if p["name"] == "data-infra-bench")
    locked_extras = {d.get("marker", "") for d in me["metadata"]["requires-dist"] if d["name"] == "selectolax"}
    assert {f"extra == '{e}'" for e in dj_extras} <= locked_extras, locked_extras

    # deploy requirements 与离线安装脚本
    for rel in ("deploy/requirements-cross-arch.txt", "deploy/requirements-wheels-p0-core.txt"):
        lines = [ln.split("#")[0].strip() for ln in (_REPO_ROOT / rel).read_text(encoding="utf-8").splitlines()]
        assert spec_of(lines) in ("selectolax==0.4.10", "selectolax<1.0"), rel
    sh = (_REPO_ROOT / "deploy/install_wheels_offline.sh").read_text(encoding="utf-8")
    assert '"selectolax<1.0"' in sh and '"selectolax.parser"' in sh


def test_vector_mapper_follows_process_udf_ops(monkeypatch):
    import runner.pipeline_builder as pb
    seen = []
    real = pb._make_vector_mapper_udf
    monkeypatch.setattr(pb, "_make_vector_mapper_udf", lambda fn, exec_mode="inline": seen.append(exec_mode) or real(fn, exec_mode=exec_mode))
    daft = pytest.importorskip("daft")
    step = {"dj_ops": "image_clip_vectorize_mapper", "category": "mapper", "params": {"dim": 8, "emit_vector": True}}
    for env, want in (("image_clip_vectorize_mapper", "process"), ("", "inline")):
        monkeypatch.setenv("VOLC_PROCESS_UDF_OPS", env)
        df = daft.from_pydict({"p": ["a.jpg"]})
        pb._apply_execution_group(df, "p", "mapper", [step], native_length_filter=False, group_idx=0)
        assert seen[-1] == want


def test_string_mapper_and_dedup_key_follow_process_udf_ops(monkeypatch):
    """Listed mappers / dedup keys become per-partition subprocess UDFs; unlisted ones keep the old path."""
    import runner.pipeline_builder as pb
    daft = pytest.importorskip("daft")
    seen = []
    real = pb._make_mapper_udf
    monkeypatch.setattr(pb, "_make_mapper_udf",
                        lambda fn, dtype=None, *, use_process=False: seen.append(use_process) or real(fn, dtype, use_process=use_process))
    blur = {"dj_ops": "image_blur_mapper", "category": "mapper", "params": {"threshold": 0.0}}
    dedup = {"dj_ops": "image_deduplicator", "category": "deduplicator"}
    for env, want in (("image_blur_mapper,image_deduplicator", True), ("", False)):
        monkeypatch.setenv("VOLC_PROCESS_UDF_OPS", env)
        df = daft.from_pydict({"p": ["a.jpg"]})
        pb._apply_execution_group(df, "p", "mapper", [blur], native_length_filter=False, group_idx=0)
        pb._apply_execution_group(df, "p", "deduplicator", [dedup], native_length_filter=False, group_idx=1)
        assert seen[-2:] == [want, want]


@pytest.mark.parametrize("batch", [False, True])
def test_process_mapper_udf_keeps_the_inline_udf_shape(monkeypatch, batch):
    """Subprocess mappers keep the row / batch form of the inline path, null handling included."""
    import runner.pipeline_builder as pb
    daft = pytest.importorskip("daft")
    from daft import col
    monkeypatch.setattr(pb, "_batch_mapper_udf_enabled", lambda: batch)
    monkeypatch.setattr(pb, "_udf_parallel_opts", lambda: {})
    df = daft.from_pydict({"p": ["a", "bc"]})
    for proc in (False, True):
        assert df.with_column("o", pb._make_mapper_udf(str.upper, use_process=proc)(col("p"))).to_pydict()["o"] == ["A", "BC"]
    nulls = daft.from_pydict({"p": ["a", None]})
    if batch:   # batch form passes null through
        assert nulls.with_column("o", pb._make_mapper_udf(str.upper, use_process=True)(col("p"))).to_pydict()["o"] == ["A", None]
    else:       # row form calls fn(None) exactly as the inline row UDF does
        with pytest.raises(Exception):
            nulls.with_column("o", pb._make_mapper_udf(str.upper, use_process=True)(col("p"))).to_pydict()


def test_udf_actor_pools_skip_process_listed_ops(monkeypatch):
    from runner.pipeline_builder import udf_actor_pools
    pytest.importorskip("daft")
    steps = [{"dj_ops": "download_file_mapper", "category": "mapper"},
             {"dj_ops": "image_shape_filter", "category": "filter", "params": {}},
             {"dj_ops": "image_blur_mapper", "category": "mapper", "params": {"threshold": 0.0}},
             {"dj_ops": "image_deduplicator", "category": "deduplicator"}]
    monkeypatch.setenv("VOLC_PROCESS_UDF_OPS", "")
    assert [p["ops"] for p in udf_actor_pools(steps, {})] == [["download_file_mapper"], ["image_blur_mapper"],
                                                             ["image_deduplicator"]]
    monkeypatch.delenv("VOLC_PROCESS_UDF_OPS", raising=False)
    assert udf_actor_pools(steps, {}) == []
