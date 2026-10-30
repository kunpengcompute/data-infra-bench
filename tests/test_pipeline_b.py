"""Pipeline B(Daft 原生 MinHash-LSH 去重)：路由 + 端到端去重语义。

端到端用例需真 daft，.venv 自动 skip。
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
TASK = "pipeline_text_minhash_lsh_dedup.json"


def _task() -> dict:
    return json.loads((ROOT / "tasks" / TASK).read_text(encoding="utf-8"))


def _words(prefix: str, n: int = 40) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_pipeline_b_routes_to_native_runner(monkeypatch):
    import runner.run_perf_suite as suite

    marker = {"pipeline": "b"}
    fake = types.ModuleType("runner.pipeline_b")
    fake.run_pipeline_b = lambda task, resolved, cluster_profile=None: marker
    monkeypatch.setitem(sys.modules, "runner.pipeline_b", fake)
    assert suite.run_engine_daft_ray(_task(), {"kind": "parquet"}, {}) is marker


def test_pipeline_b_declares_zero_udf():
    assert _task()["expected"]["python_udf_nodes"] == 0


def test_parquet_input_resolves_rows(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from runner.input_loader import resolve_task_input

    path = tmp_path / "documents.parquet"
    pq.write_table(pa.table({"doc_id": ["a", "b", "c"], "text": ["x", "y", "z"]}), path)
    task = {"input": {"kind": "parquet", "path": str(path), "field": "text"}}
    resolved = resolve_task_input(task)
    assert resolved["kind"] == "parquet"
    assert resolved["parquet_path"] == path
    assert resolved["rows"] == 3

    task["input"]["path"] = str(tmp_path / "missing.parquet")
    with pytest.raises(FileNotFoundError):
        resolve_task_input(task)


def test_pipeline_b_dedups_exact_and_normalized_duplicates(tmp_path, monkeypatch):
    pytest.importorskip("daft")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from runner.pipeline_b import run_pipeline_b

    monkeypatch.delenv("VOLC_INPUT_ROW_CAP", raising=False)
    alpha, beta = _words("alpha"), _words("beta")
    docs = {
        "doc_id": ["d1", "d0", "d2", "d3"],
        # d0/d1 逐字相同；d2 仅大小写与首尾/连续空白不同，归一化后与 d0 相同；d3 无关
        "text": [alpha, alpha, "  " + alpha.upper().replace(" ", "   ") + " ", beta],
    }
    src = tmp_path / "documents.parquet"
    pq.write_table(pa.table(docs), src)

    task = _task()
    task["output"] = {"path": str(tmp_path / "out")}
    resolved = {"kind": "parquet", "parquet_path": src, "rows": 4, "dataset_uri": str(src)}
    result = run_pipeline_b(task, resolved, cluster_profile={"use_ray": False})

    assert result["input_rows"] == 4
    assert result["output_rows"] == 2
    assert result["invariants"]["physical_plan_udf_markers"] == 0

    import daft

    kept = daft.read_parquet(str(Path(result["output_uri"]) / "deduped" / "**" / "*.parquet"))
    rows = kept.to_pydict()
    assert sorted(rows["doc_id"]) == ["d0", "d3"]
    assert all(rep == doc for doc, rep in zip(rows["doc_id"], rows["component_rep"]))
