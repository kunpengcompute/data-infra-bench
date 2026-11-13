"""难例挖掘 I 显式版本化：v1 默认不变；core 候选（A–H + J，不跑 I）；独立 I 候选读 core 产出。

合成小 nuScenes（复用 test_ad_hardcase 的夹具），H 的向量化用注入的替身函数（_stub_vector_fn），
因此这里只验证编排、只读与合同逻辑；真实模型的运行另见阶段回执。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import test_ad_hardcase as T

ROOT = Path(__file__).resolve().parents[1]


def _core(base, *, model_chain=True):
    import runner.ad_hardcase as H
    root, tables, cfg = (base / "nusc", base / "tables" / "v1.0-test", base / "tiers.json") \
        if (base / "tiers.json").exists() else T._synthetic_frozen(base, complete=True, commit_rollup=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(H, "_vector_fn", T._stub_vector_fn)
        m = H.run_ad_hardcase(str(tables), str(base / "core"), nusc_root=str(root), tier="t1", scope_config=cfg,
                              model_chain=model_chain, run_stage_i=False)
    res = base / "core_result.json"
    res.write_text(json.dumps({"pipeline_ad_hardcase_core": m["run_result"]}, ensure_ascii=False), encoding="utf-8")
    return m, res, tables, cfg


def _query(core_res, tables, cfg, out, **kw):
    import runner.ad_hardcase as H
    from runner.ad_hardcase_query import run_ad_hardcase_query
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(H, "_vector_fn", T._stub_vector_fn)
        return run_ad_hardcase_query(core_res, tables, out, scope_config=cfg, **kw)


def _contract(pid):
    g = json.loads((ROOT / "configs/golden_acceptance.json").read_text(encoding="utf-8"))
    return {**g["defaults"], **g["pipelines"][pid], "pipeline_id": pid}


@pytest.fixture(scope="module")
def versioned(tmp_path_factory):
    pytest.importorskip("daft")
    pytest.importorskip("lance")
    base = tmp_path_factory.mktemp("hcv")
    m, res, tables, cfg = _core(base)
    q = _query(res, tables, cfg, base / "query")
    v1 = T._run(tmp_path_factory.mktemp("hcv_v1"), complete=True, commit_rollup=True)
    return {"base": base, "core": m, "core_result": res, "tables": tables, "cfg": cfg, "query": q, "v1": v1}


def test_v1_task_and_default_still_run_stage_i_inline(versioned):
    """v1 原样：任务文件仍含 I，默认 inline 跑 I、产出 I 表；run_result 不带候选字段。"""
    task = json.loads((ROOT / "tasks/pipeline_ad_hardcase_nuscenes.json").read_text(encoding="utf-8"))
    assert task["task_id"] == "pipeline_ad_hardcase_nuscenes@v1"
    assert {s["dj_ops"] for s in task["pipeline"] if s.get("stage") == "I"} == {"lance_vector_topk", "scene_stats_groupby",
                                                                              "anti_join"}
    v1 = versioned["v1"]
    assert "i_query" in v1["run_result"]["stages_run"]
    assert {"hc_scene_stats", "hc_regression_clips", "hc_query_results"} <= set(v1["lance_outputs"])
    assert not {"pipeline_id", "stage_i_run", "candidate"} & set(v1["run_result"])
    assert v1["summary"]["n_regression_clips"] == 1 and "n_query_results" in v1["summary"]
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    c = _contract("pipeline_ad_hardcase_nuscenes")
    assert check_golden(c, extract_observed(v1["run_result"], c, root="/")) == []


def test_core_candidate_skips_stage_i_and_has_own_contract(versioned):
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    m = versioned["core"]
    rr = m["run_result"]
    assert "i_query" not in rr["stages_run"] and rr["stage_i_run"] is False
    assert rr["pipeline_id"] == "pipeline_ad_hardcase_core" and rr["formal"] is False and rr["formal_blockers"]
    assert not {"hc_scene_stats", "hc_regression_clips", "hc_query_results"} & set(rr["lance_outputs"])
    core_dir = versioned["base"] / "core"
    assert not any((core_dir / f"{t}.lance").exists() for t in ("hc_scene_stats", "hc_regression_clips", "hc_query_results"))
    assert "n_regression_clips" not in m["summary"] and "n_query_results" not in m["summary"]
    assert m["summary"]["n_events"] == versioned["v1"]["summary"]["n_events"]          # A–H 产出与 v1 相同
    c = _contract("pipeline_ad_hardcase_core")
    assert check_golden(c, extract_observed(rr, c, root="/")) == []
    # 反向：拿 v1 合同验 core 结果必须失败（缺 I 阶段），不能用旧合同少要求表来造绿
    c1 = _contract("pipeline_ad_hardcase_nuscenes")
    assert any("缺阶段" in e or "不可回读" in e for e in check_golden(c1, extract_observed(rr, c1, root="/")))


def test_core_golden_rejects_result_that_ran_stage_i(versioned):
    """反向：core 合同遇到跑过 I 的结果（v1）要报 no_stage_i_ok。"""
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    c = _contract("pipeline_ad_hardcase_core")
    errs = check_golden(c, extract_observed(versioned["v1"]["run_result"], c, root="/"))
    assert any("core 候选跑了 I" in e for e in errs), errs


def test_query_candidate_reads_core_read_only_and_matches_v1_inline(versioned):
    import lance

    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    q = versioned["query"]
    assert q["status"] == "ok" and q["formal"] is False and all(q["gates"].values()), q["gates"]
    assert q["source"]["unchanged"] and q["source"]["tables"] == q["source"]["tables_after"]
    assert set(q["phase_s"]) == {"scene_stats_s", "regression_clips_and_checkpoint_s", "index_build_s", "retrieval_s"}
    cp = q["prep"]["copied_tables"]["hc_event_embeddings"]
    assert cp["bytes"] > 0 and cp["rows"] == versioned["core"]["counts"]["hc_event_embeddings"]
    # 索引只建在副本上：源 embeddings 无索引、版本不变；副本有索引
    src = lance.dataset(versioned["core"]["lance_outputs"]["hc_event_embeddings"])
    copy = lance.dataset(str(versioned["base"] / "query" / "hc_event_embeddings.lance"))
    assert not src.list_indices() and copy.list_indices()
    # 与 v1 inline 的 I 产出逐项一致（同一合成输入）
    v1 = versioned["v1"]

    def keys(uri, cols):
        return sorted(tuple(r[c] for c in cols) for r in lance.dataset(uri).to_table(columns=list(cols)).to_pylist())
    assert keys(q["lance_outputs"]["hc_regression_clips"], ("ann_token", "split")) == \
        keys(v1["lance_outputs"]["hc_regression_clips"], ("ann_token", "split"))
    assert keys(q["lance_outputs"]["hc_query_results"], ("query_name", "rank", "ann_token")) == \
        keys(v1["lance_outputs"]["hc_query_results"], ("query_name", "rank", "ann_token"))
    assert keys(q["lance_outputs"]["hc_scene_stats"], ("scene_token", "n_events", "n_candidates")) == \
        keys(v1["lance_outputs"]["hc_scene_stats"], ("scene_token", "n_events", "n_candidates"))
    c = _contract("pipeline_ad_hardcase_query")
    assert check_golden({**c, "allow_empty": False}, extract_observed(q, c, root="/")) == []


def test_query_candidate_rejects_bad_sources_and_path_collisions(versioned, tmp_path):
    from runner.ad_hardcase_query import HardcaseQueryInputError
    base, res, tables, cfg = versioned["base"], versioned["core_result"], versioned["tables"], versioned["cfg"]
    for out in (base / "core", base / "core" / "sub", base):          # 相同 / 嵌套在源内 / 源嵌套在输出内
        with pytest.raises(HardcaseQueryInputError, match="相同或互相嵌套"):
            _query(res, tables, cfg, out)
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x").write_text("1")
    with pytest.raises(HardcaseQueryInputError, match="非空"):
        _query(res, tables, cfg, busy)
    v1 = tmp_path / "v1.json"                                         # v1（已 inline 跑过 I）不能再接独立 I
    v1.write_text(json.dumps({"pipeline_ad_hardcase_nuscenes": versioned["v1"]["run_result"]}), encoding="utf-8")
    with pytest.raises(HardcaseQueryInputError, match="来源不是"):
        _query(v1, tables, cfg, tmp_path / "q1")
    rr = json.loads(res.read_text())["pipeline_ad_hardcase_core"]
    broken = {**rr, "lance_outputs": {**rr["lance_outputs"], "hc_candidates": str(tmp_path / "missing.lance")}}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"pipeline_ad_hardcase_core": broken}), encoding="utf-8")
    with pytest.raises(HardcaseQueryInputError, match="缺表"):
        _query(bad, tables, cfg, tmp_path / "q2")
    wrong_scope = {**rr, "scope": {**rr["scope"], "scene_names_sha256": "0" * 64}}
    ws = tmp_path / "ws.json"
    ws.write_text(json.dumps({"pipeline_ad_hardcase_core": wrong_scope}), encoding="utf-8")
    with pytest.raises(HardcaseQueryInputError, match="分档"):
        _query(ws, tables, cfg, tmp_path / "q3")


def test_query_output_failure_does_not_advance_checkpoint(versioned, tmp_path, monkeypatch):
    """反向：回归集写失败时 checkpoint 不前推，下次重跑不会漏导出。"""
    import lance

    import runner.ad_hardcase as H
    ckpt = tmp_path / "ckpt.lance"
    real = H._write

    def failing(ctx, df, name):
        if name == "hc_regression_clips":
            raise OSError("simulated write failure")
        return real(ctx, df, name)
    monkeypatch.setattr(H, "_write", failing)
    with pytest.raises(OSError, match="simulated"):
        _query(versioned["core_result"], versioned["tables"], versioned["cfg"], tmp_path / "qf", checkpoint_uri=str(ckpt))
    assert not ckpt.exists()
    monkeypatch.setattr(H, "_write", real)
    ok = _query(versioned["core_result"], versioned["tables"], versioned["cfg"], tmp_path / "qok", checkpoint_uri=str(ckpt))
    assert ok["status"] == "ok" and not ok["clip_checkpoint_preexisting"]
    assert lance.dataset(str(ckpt)).count_rows() == versioned["core"]["summary"]["n_events"]
    again = _query(versioned["core_result"], versioned["tables"], versioned["cfg"], tmp_path / "qagain", checkpoint_uri=str(ckpt))
    assert again["clip_checkpoint_preexisting"] and again["status"] == "ok"
    assert lance.dataset(again["lance_outputs"]["hc_regression_clips"]).count_rows() == 0   # 增量：已导出的不再导出


def test_no_model_core_and_query_skip_retrieval(tmp_path):
    pytest.importorskip("daft")
    m, res, tables, cfg = _core(tmp_path, model_chain=False)
    assert "hc_event_embeddings" not in m["run_result"]["lance_outputs"]
    q = _query(res, tables, cfg, tmp_path / "query")
    assert q["status"] == "ok" and q["model_chain"] is False and "hc_query_results" not in q["lance_outputs"]
    assert "query_results_ok" not in q["gates"] and q["prep"]["copied_tables"] == {}
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed
    c = _contract("pipeline_ad_hardcase_query")
    assert check_golden(c, extract_observed(q, c, root="/")) == []


def test_cli_skip_stage_i_refuses_checkpoint(monkeypatch):
    from scripts.pipelines import run_ad_hardcase as cli
    monkeypatch.setattr("sys.argv", ["run_ad_hardcase.py", "--out-dir", "o", "--tier", "t1", "--skip-stage-i",
                                    "--checkpoint-uri", "c.lance"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_candidates_are_not_in_formal_layers():
    cls = json.loads((ROOT / "configs/pipeline_classification.json").read_text(encoding="utf-8"))
    new = {"pipeline_ad_hardcase_core", "pipeline_ad_hardcase_query"}
    assert set(cls["candidate_extension"]) == new
    for layer in ("core_business", "framework_parity", "engine_best", "deep_extension"):
        assert not new & set(cls.get(layer) or [])
    from runner.benchmark_spec import all_pipeline_ids
    assert not new & set(all_pipeline_ids())
