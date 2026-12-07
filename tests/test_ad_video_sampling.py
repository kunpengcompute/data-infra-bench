"""rt10 候选采样（随机 clip × 10 Hz 时间格）：正反例、重放、两路同一请求、编排的候选身份。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from runner import ad_video_sampling as S

CAMS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]


def _frames(n=60, clips=("c1", "c2"), drop_cam=None, stretch=1, gap=None):
    """合成帧表：12 Hz 名义帧率，时间戳量化到 50 ms 网格（同 nuScenes mini），每 6 帧一个关键帧 sample。"""
    rows = []
    for ci, clip in enumerate(clips):
        for k, cam in enumerate(CAMS):
            if cam == drop_cam:
                continue
            for i in range(n):
                if gap and gap[0] <= i < gap[1]:
                    continue
                t = 1_000_000_000 * (ci + 1) * 10 + (round(i * 83.333 / 50) * 50 + k) * 1_000_000 * stretch
                rows.append({"clip_id": clip, "camera_id": cam, "stream_id": f"{clip}/{cam}", "frame_seq_id": i,
                             "timestamp_ns": t, "sample_token": f"{clip}_s{i // 6}" if i % 6 == 0 else None})
    return rows


def test_rt10_draws_random_grid_times_not_limited_to_keyframes_and_replays():
    rows, plan = S.random_grid_requests(_frames(), CAMS, count=12, seed=7)
    rep = plan["report"]
    assert rep["produced"] == 12 and rep["shortfall"] == 0
    assert rep["current_targets"] == 12 * 6 and rep["current_on_keyframe_sample"] < rep["current_targets"]  # 不只关键帧
    assert len({(t["clip_id"], t["grid_k"]) for t in plan["targets"]}) == 12                           # 不重复格点
    assert {t["clip_id"] for t in plan["targets"]} == {"c1", "c2"}                                      # 随机 clip
    again, _ = S.random_grid_requests(_frames(), CAMS, count=12, seed=7)
    other, _ = S.random_grid_requests(_frames(), CAMS, count=12, seed=8)
    assert again == rows and other != rows                                                              # 同种子重放


def test_rt10_six_cameras_three_times_real_time_mapping():
    rows, plan = S.random_grid_requests(_frames(), CAMS, count=5, seed=1)
    by = {}
    for r in rows:
        by.setdefault(r["batch_id"], []).append(r)
    assert all(len(v) == 18 for v in by.values())
    assert all([(r["history_index"], r["camera_id"]) for r in v] == [(h, c) for h in range(3) for c in CAMS] for v in by.values())
    grid = plan["report"]["grid"]["clips"]["c1"]
    for t in plan["targets"]:
        assert t["want_ns"] == t["current_ns"] - round(S.OFFSETS_S[t["history_index"]] * 1e9)
        assert abs(t["actual_ns"] - t["want_ns"]) <= S.TOL_NS and t["deviation_ms"] == (t["actual_ns"] - t["want_ns"]) / 1e6
        if t["clip_id"] == "c1":
            assert (t["current_ns"] - grid["first_current_ns"]) % S.GRID_STEP_NS == 0                 # 落在 10 Hz 格点上
            assert grid["first_current_ns"] == grid["origin_ns"] + 200_000_000
    for v in by.values():
        for c in CAMS:
            seqs = [r["target_frame_seq_id"] for r in v if r["camera_id"] == c]
            assert seqs[0] > seqs[1] > seqs[2]


def test_rt10_rejects_missing_camera_tolerance_and_duplicate_visibly():
    _, plan = S.random_grid_requests(_frames(drop_cam="CAM_BACK"), CAMS, count=3, seed=1)
    rep = plan["report"]
    assert rep["produced"] == 0 and rep["shortfall"] == 3                                               # 缺相机：无格点
    assert all(c["missing_cameras"] == ["CAM_BACK"] for c in rep["grid"]["clips"].values())
    _, plan = S.random_grid_requests(_frames(gap=(20, 30)), CAMS, count=200, seed=1)                   # 中段缺帧
    assert plan["report"]["rejected_by_reason"].get("no_frame_within_tolerance", 0) > 0
    ex = next(x for x in plan["report"]["rejected_examples"] if x["reason"] == "no_frame_within_tolerance")
    assert abs(ex["nearest_ns"] - ex["want_ns"]) > S.TOL_NS
    _, plan = S.random_grid_requests(_frames(stretch=3), CAMS, count=50, seed=1)                       # 帧间隔拉大
    reasons = plan["report"]["rejected_by_reason"]
    assert reasons and set(reasons) <= {"no_frame_within_tolerance", "duplicate_frame"}
    assert plan["report"]["rejected"] == sum(reasons.values())


def test_rt10_shortfall_is_visible_and_never_repeats_grid_points():
    frames = _frames(n=20, clips=("c1",))
    rows, plan = S.random_grid_requests(frames, CAMS, count=1000, seed=3)
    rep = plan["report"]
    avail = rep["grid"]["available_grid_points"]
    assert rep["draws"] == avail and rep["produced"] + rep["rejected"] == avail                        # 有界：每个格点最多一次
    assert rep["shortfall"] == 1000 - rep["produced"] > 0
    keys = [(t["clip_id"], t["grid_k"]) for t in plan["targets"] if t["history_index"] == 0 and t["camera_id"] == "CAM_FRONT"]
    assert len(keys) == len(set(keys)) == rep["produced"]
    with pytest.raises(ValueError):
        S.random_grid_requests(frames, CAMS, count=0)


def test_rt10_frozen_requests_drive_dataloader_and_oracle(e2e, tmp_path):
    """冻结的 rt10 请求原样交给取帧（本地执行器、B1 / B2 两路）：逐目标 = 独立 oracle，两路请求 rollup 相同。"""
    from runner.ad_video_gop_dataloader import ExecConfig, run_ad_video_gop_dataloader
    frozen = e2e["ingest"]["frozen_output"]
    plan = S.freeze_sampling(frozen["frames_uri"], tmp_path / "req", count=4, seed=5)
    assert plan["produced"] >= 1 and Path(plan["requests_file"]).exists() and Path(plan["targets_file"]).exists()
    reqs = [json.loads(x) for x in Path(plan["requests_file"]).read_text().splitlines()]
    rollups = set()
    for path in ("b1", "b2"):
        run = run_ad_video_gop_dataloader(frozen["frames_uri"], frozen["streams_uri"], tmp_path / path,
                                          ingest_result=e2e["ingest"], request_rows=reqs, paths=(path,),
                                          exec_config=ExecConfig(worker_tensor_size="40x24"))["run_result"]
        assert run["status"] == "ok" and run["gates"]["gates"]["targets_match_oracle"], run["gates"]
        rollups.add(run["request_rollup_sha256"])
    assert rollups == {plan["request_rollup_sha256"]}


from test_ad_video_chain import current_bag_config, e2e  # noqa: E402,F401  复用合成 nuScenes + 真 x265 夹具


def test_orchestration_feeds_same_frozen_requests_to_engine_and_b1c(tmp_path, monkeypatch):
    """编排：E 与 b1c 拿同一份冻结请求文件；结果是候选身份、formal=false、两个未批准原因；B2 只作诊断。"""
    from scripts.pipelines import run_ad_video_sampling_candidate as cli
    calls = []
    plan = {"produced": 2, "shortfall": 0, "requested_count": 2, "request_rollup_sha256": "R",
            "requests_file": str(tmp_path / "req.jsonl")}

    def fake_run(name, argv, log, env, python=None):
        calls.append((name, argv))
        if "--result-json" in argv:
            res = Path(argv[argv.index("--result-json") + 1])
            if argv[0].endswith("run_ad_video_gop_dataloader.py"):
                res.write_text(json.dumps({"pipeline_ad_video_gop_dataloader": {
                    "status": "ok", "formal": True, "request_rollup_sha256": "R", "gates": {"gates": {}, "details": {}},
                    "path_metrics": {"e": {"windows": [{"round": 0, "n_batches": 1, "wall_s": 0.1}]}}}}))
            else:
                res.write_text(json.dumps({"status": "ok", "requests": {"request_rollup_sha256": "R"},
                                           "timing": {"windows": [{"round": 0, "n_batches": 1, "wall_s": 0.2}]}}))
        return True
    media = tmp_path / "media_ref"
    media.mkdir()
    (media / cli.MEDIA_RECORD).write_text(json.dumps({"engine_path": "/e.so"}))
    monkeypatch.setattr(cli, "_run", fake_run)
    monkeypatch.setattr(cli, "_prepare_media", lambda *a, **k: media)
    monkeypatch.setattr("runner.ad_video_sampling.freeze_sampling", lambda *a, **k: plan)
    monkeypatch.setattr("runner.ad_video_gop_dataloader.load_ingest_result",
                        lambda p: {"scope": {"tier": "s0"}, "frozen_output": {"frames_uri": "f", "streams_uri": "s"}})
    monkeypatch.setattr("runner.ad_video_chain.validate_ingest_for_tier", lambda ingest, tier: None)
    res = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["x", "--tier", "s0", "--reuse-ingest", "i.json", "--sample-count", "2",
                                    "--media-python", "/m/bin/python", "--media-fork-root", "/f", "--official", "o.py",
                                    "--diagnostic-b2", "--out-dir", str(tmp_path / "o"), "--result-json", str(res)])
    assert cli.main() == 0
    req_args = {n: a[a.index("--request-file" if "--request-file" in a else "--requests") + 1] for n, a in calls}
    assert set(req_args.values()) == {plan["requests_file"]} and len(req_args) == 3
    b1c_argv = next(a for n, a in calls if n == "B1 容器候选")
    assert any(x.startswith("e=") for x in b1c_argv)                                                   # b1c 对拍引擎
    r = json.loads(res.read_text())[S.CANDIDATE_ID]
    assert r["status"] == "ok" and r["formal"] is False and r["same_requests_all_routes"]
    assert r["formal_blockers"] == ["sampling_contract_unapproved", "b1_container_contract_unapproved"]
    assert r["main_routes"] == ["e", "b1c"] and r["diagnostic_routes"] == ["b2"]
    # 反例：数量不足必须可见并失败
    monkeypatch.setattr("runner.ad_video_sampling.freeze_sampling", lambda *a, **k: {**plan, "produced": 1, "shortfall": 1})
    assert cli.main() == 1
    assert any("sampling_shortfall" in x for x in json.loads(res.read_text())[S.CANDIDATE_ID]["failure_reasons"])


def test_video_processing_metrics_use_one_percentile_definition_for_all_routes():
    from runner.ad_video_common import nearest_rank, video_processing_metrics
    from runner.ad_video_gop_dataloader import _pct

    vals = [0.4, 0.1, 0.3, 0.2]
    for q in (0.5, 0.9):
        assert nearest_rank(vals, q) == _pct(vals, q)
    assert nearest_rank(vals, 0.5) == 0.2            # 偶数个时取下中位，旧 B1 写法 s[n // 2] 会得 0.3
    windows = [{"round": 0, "n_batches": 2, "wall_s": 0.4}, {"round": 0, "n_batches": 0, "wall_s": 0.1},
               {"round": 1, "n_batches": 1, "wall_s": 0.3}]
    m = video_processing_metrics(windows)
    assert m["timed_rounds"] == 2 and m["windows"] == 3 and m["batches"] == 3
    assert m["rounds_wall_s"] == [0.5, 0.3]
    assert m["batch_wall_s_p50"] == 0.2 and m["batch_wall_s_p90"] == 0.3     # 0 batch 的窗口不进每 batch 统计
    assert video_processing_metrics([]) is None and video_processing_metrics(None) is None


def test_window_batches_cap_large_tiers_at_calibrated_window():
    """s100 一个窗口 15000 批（约 730 GB 张量）撑爆 object store：默认按 1500 批一个窗口。"""
    from scripts.pipelines.run_ad_video_sampling_candidate import WINDOW_BATCHES, window_batches
    assert WINDOW_BATCHES == 1500
    assert window_batches(15000) == 1500          # s100：10 个窗口
    assert window_batches(1500) == 1500           # s10：与校准相同，一个窗口
    assert window_batches(12) == 12
    assert window_batches(15000, 16) == 16        # 显式给出时照用
    with pytest.raises(ValueError):
        window_batches(15000, 0)
