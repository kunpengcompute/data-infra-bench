"""b1c 候选的功能状态判定：轮间逐目标签名守恒、显式对拍覆盖且全部一致，否则 status=failed、CLI 非零退出。

只测判定逻辑（打桩媒体 / 查询 / oracle，对拍用真实的小 Lance 表），不是真实媒体运行或性能证据。
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from runner import ad_video_b1_container as cand

REQ = {"batch_id": "b", "slot": 0, "target_stream_id": "s"}


def _row(status="ok", code=None, sha="aa", slot=0):
    return {"batch_id": "b", "slot": slot, "status": status, "failure_code": code, "rgb_sha256": sha}


def _table(tmp_path, name, rows):
    import lance
    import pyarrow as pa
    uri = tmp_path / f"{name}.lance"
    lance.write_dataset(pa.Table.from_pylist(rows, schema=pa.schema([
        ("batch_id", pa.string()), ("slot", pa.int64()), ("status", pa.string()), ("failure_code", pa.string()),
        ("rgb_sha256", pa.string())])), str(uri), mode="overwrite")
    return str(uri)


def test_round_consistency_catches_status_and_code_changes_not_only_pixels():
    same = cand.round_consistency([[_row()], [_row()]])
    assert same["consistent"] and same["n_differences"] == 0
    assert [r["ok"] for r in same["per_round"]] == [1, 1]
    pix = cand.round_consistency([[_row(sha="aa")], [_row(sha="bb")]])
    assert not pix["consistent"] and pix["difference_examples"][0]["this_round"] == ["ok", None, "bb"]
    # 两轮都失败、像素 sha 都为空，但失败码变了：只比像素 hash 会漏掉
    code = cand.round_consistency([[_row("failed", "decode_error", None)], [_row("failed", "b1_wrong_frame", None)]])
    assert not code["consistent"]
    assert code["per_round"][0]["failed_by_code"] == {"decode_error": 1}
    assert code["per_round"][1]["failed_by_code"] == {"b1_wrong_frame": 1}
    lost = cand.round_consistency([[_row(), _row(slot=1)], [_row()]])          # 后续轮次丢目标
    assert not lost["consistent"] and lost["difference_examples"][0]["this_round"] is None


def test_compare_with_routes_requires_full_coverage_and_identity(tmp_path):
    mine = [_row(sha="aa"), _row("failed", "decode_error", None, slot=1)]
    ok = cand.compare_with_routes(mine, {"e": _table(tmp_path, "e", mine)})["e"]
    assert ok["ok"] and ok["identical"] == 2 and ok["mismatched"] == 0
    r = cand.compare_with_routes(mine, {
        "pix": _table(tmp_path, "pix", [_row(sha="zz"), mine[1]]),
        "code": _table(tmp_path, "code", [mine[0], _row("failed", "missing_history", None, slot=1)]),
        "missing": _table(tmp_path, "missing", [mine[0]]),
        "extra": _table(tmp_path, "extra", mine + [_row(slot=2)]),
        "gone": str(tmp_path / "nope.lance")})
    assert not r["pix"]["ok"] and r["pix"]["mismatched"] == 1 and r["pix"]["mismatch_examples"]
    assert not r["code"]["ok"] and r["code"]["mismatched"] == 1               # 失败码不同也算不一致
    assert not r["missing"]["ok"] and r["missing"]["only_b1c"] == 1
    assert not r["extra"]["ok"] and r["extra"]["only_other"] == 1
    assert not r["gone"]["ok"] and "error" in r["gone"]


class _Oracle:
    problems: list = []

    def __init__(self, *a, **k):
        pass

    def decode(self):
        pass

    def compare(self, *a):
        return {"violations": [], "n_ok": 1}


def _run(tmp_path, rows_per_round, compare_results=None):
    from runner import ad_video_common as common
    from runner import ad_video_gop_dataloader as loader
    from runner import ad_video_oracle as oracle_module
    win = {"tensors": {"b": {"tensor": np.zeros((1, 1, 2, 2, 3), dtype=np.uint8), "layout": "probe"}},
           "stats": {}, "phase_s": {"driver_arrow_view_s": 0.0}}
    with patch.object(cand, "load_official"), \
         patch.object(cand, "build_b1c_media", return_value={"cfr_contract_ok": True, "media_uri": "mock"}), \
         patch.object(cand, "time_mapping", return_value={}), patch.object(cand, "_b1c_query"), \
         patch.object(common, "resize_identity", return_value={"mock": True}), \
         patch.object(loader, "_normalise_ingest_result", return_value={"frozen_output": {}}), \
         patch.object(loader, "verify_frozen_input", return_value={"verified": True}), \
         patch.object(loader, "normalise_requests", return_value=[REQ]), \
         patch.object(loader, "_windows", return_value=[[REQ]]), \
         patch.object(loader, "request_rollup", return_value="mock"), \
         patch.object(loader, "_run_worker_tensor_window", return_value=win), \
         patch.object(loader, "_result_rows", side_effect=[([r], {}) for r in rows_per_round]), \
         patch.object(loader, "_write_lance"), patch.object(oracle_module, "IndependentOracle", _Oracle):
        return cand.run_b1c_candidate("mock", "mock", tmp_path / "out", ingest_result={}, requests=[REQ],
                                      official_path="mock", fps=12, rounds=len(rows_per_round), stream_root=str(tmp_path),
                                      exec_config=loader.ExecConfig(worker_tensor_size="2x2"),
                                      compare_results=compare_results)


def test_candidate_ok_when_rounds_and_requested_compare_agree(tmp_path):
    rep = _run(tmp_path, [_row(), _row()], {"e": _table(tmp_path, "e", [_row()])})
    assert rep["status"] == "ok" and rep["failure_reasons"] == []
    assert rep["formal"] is False and rep["formal_blockers"] == ["b1_container_contract_unapproved"]
    assert rep["rounds"]["consistent"] and rep["compare_routes"]["e"]["ok"]
    no_cmp = _run(tmp_path, [_row(), _row()])                                  # 未要求对拍：不要求外部表
    assert no_cmp["status"] == "ok" and no_cmp["compare_routes"] == {}


def test_candidate_fails_on_round_mismatch(tmp_path):
    rep = _run(tmp_path, [_row(sha="first"), _row(sha="second")])
    assert rep["status"] == "failed" and any(r.startswith("rounds_inconsistent") for r in rep["failure_reasons"])
    assert rep["results"]["rounds_consistent"] is False and rep["rounds"]["n_differences"] == 1
    assert rep["formal"] is False                                              # 资格身份不变


def test_candidate_fails_on_requested_compare_mismatch(tmp_path):
    rep = _run(tmp_path, [_row(), _row()], {"e": _table(tmp_path, "e", [_row(sha="other")])})
    assert rep["status"] == "failed" and any(r.startswith("compare_e_failed") for r in rep["failure_reasons"])
    assert rep["compare_routes"]["e"]["common_targets"] == 1 and rep["compare_routes"]["e"]["identical"] == 0


@pytest.mark.parametrize("status,rc", [("failed", 1), ("ok", 0)])
def test_cli_exit_code_follows_functional_status(tmp_path, monkeypatch, status, rc):
    import daft

    from scripts.pipelines import run_ad_video_b1_container_candidate as cli
    reqs = tmp_path / "req.jsonl"
    reqs.write_text(json.dumps(REQ) + "\n", encoding="utf-8")
    monkeypatch.setattr(daft, "set_runner_native", lambda *a, **k: None)
    monkeypatch.setattr("runner.ad_video_gop_dataloader.load_ingest_result",
                        lambda p: {"frozen_output": {"frames_uri": "f", "streams_uri": "s"}})
    monkeypatch.setattr("runner.ad_video_b1_container.run_b1c_candidate",
                        lambda *a, **k: {"status": status, "failure_reasons": [] if status == "ok" else ["rounds_inconsistent"],
                                         "formal": False, "build": {}})
    out = tmp_path / "res.json"
    monkeypatch.setattr("sys.argv", ["x", "--ingest-result", "i.json", "--requests", str(reqs), "--official", "o.py",
                                    "--out-dir", str(tmp_path / "o"), "--result-json", str(out), "--fps", "12"])
    assert cli.main() == rc
    assert json.loads(out.read_text())["status"] == status
