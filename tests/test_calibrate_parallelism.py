"""并行度标定器回归:只产建议、证据不足→insufficient_evidence(设计裁定 2026-07-22)。"""
from __future__ import annotations

from scripts.bench.calibrate_parallelism_policy import (
    calibrate_fanout, calibrate_into_partitions,
)


def test_into_partitions_scaling_pipeline_proposed():
    # vectorize(x86):speedup 2.68、best_N 32、32000 行、USL 可信 N*≈24
    s = {"task": "pipeline_text_vectorize_full_min@v0", "arch": "x86_64",
         "speedup_best_vs_base": 2.68, "best_N": 32, "input_rows": 32000,
         "usl": {"fit_trustworthy": True, "peak_N_predicted": 24.1, "r2_on_speedup": 0.998},
         "provenance": {"git_sha": "03cc13b"}, "out_dir": "sweep_x86/.."}
    r = calibrate_into_partitions(s)
    assert r.status == "proposed"
    assert r.proposed["rows_per_partition"] == 1000  # round(32000/32)
    assert r.proposed["peak_n_cap"] == 24


def test_into_partitions_flat_pipeline_insufficient():
    # 固定开销主导(image_laion:speedup≈1.02)→ 不标定扩展轴
    s = {"task": "image_laion_clean_canonical@v0", "speedup_best_vs_base": 1.02,
         "best_N": 4, "input_rows": 20, "usl": {"fit_trustworthy": False}}
    r = calibrate_into_partitions(s)
    assert r.status == "insufficient_evidence" and "平" in r.reason


def test_into_partitions_untrustworthy_usl_no_peak_cap():
    s = {"task": "x", "speedup_best_vs_base": 1.5, "best_N": 8, "input_rows": 16000,
         "usl": {"fit_trustworthy": False, "peak_N_predicted": 9, "r2_on_speedup": 0.3}}
    r = calibrate_into_partitions(s)
    assert r.status == "proposed" and r.proposed["peak_n_cap"] is None


def test_fanout_flat_increasing_curve_min_at_f1_insufficient():
    # 平/微增(最低点在 F=1)→ 无并行收益
    curve = [{"F": 1, "fanout_stage_s": 8.9, "units": 20}, {"F": 4, "fanout_stage_s": 9.0, "units": 20},
             {"F": 8, "fanout_stage_s": 9.0, "units": 20}, {"F": 16, "fanout_stage_s": 9.4, "units": 20}]
    r = calibrate_fanout("media_fanout_video_v1", "objects", curve)
    assert r.status == "insufficient_evidence" and "F=1" in r.reason


def test_fanout_real_x86_noise_curves_insufficient():
    # 20 对象曲线(~8% 噪声抖动,无真信号)——旧判据会误标定,robust 后应 insufficient
    clip = [{"F": 1, "fanout_stage_s": 7.98, "units": 20}, {"F": 4, "fanout_stage_s": 7.82, "units": 20},
            {"F": 8, "fanout_stage_s": 7.95, "units": 20}, {"F": 16, "fanout_stage_s": 7.30, "units": 20}]
    vec = [{"F": 1, "fanout_stage_s": 7.82, "units": 20}, {"F": 4, "fanout_stage_s": 7.38, "units": 20},
           {"F": 8, "fanout_stage_s": 8.14, "units": 20}, {"F": 16, "fanout_stage_s": 7.72, "units": 20}]
    for c in (clip, vec):
        r = calibrate_fanout("media_fanout_video_v1", "objects", c)
        assert r.status == "insufficient_evidence", r


def test_fanout_scaling_curve_proposes_units_per_partition():
    curve = [{"F": 1, "fanout_stage_s": 8.0, "units": 1000}, {"F": 4, "fanout_stage_s": 4.0, "units": 1000},
             {"F": 8, "fanout_stage_s": 2.5, "units": 1000}, {"F": 16, "fanout_stage_s": 2.4, "units": 1000}]
    r = calibrate_fanout("media_fanout_video_v1", "objects", curve)
    assert r.status == "proposed"
    assert r.evidence["knee_F"] == 8 and r.proposed["units_per_partition"] == 125  # round(1000/8)


def test_fanout_steep_min_at_boundary_insufficient():
    # 全程猛降、最低点落在末测点、未走平也未见回升 → 边界产物,不能标定(须补点)。
    # 实测 msrvtt 1000 对象 x86 到 F=64 为止(argmin=末点),旧判据会误标 upp=16。
    curve = [{"F": 1, "fanout_stage_s": 960.4, "units": 1000}, {"F": 4, "fanout_stage_s": 247.2, "units": 1000},
             {"F": 8, "fanout_stage_s": 131.2, "units": 1000}, {"F": 16, "fanout_stage_s": 70.7, "units": 1000},
             {"F": 32, "fanout_stage_s": 40.3, "units": 1000}, {"F": 64, "fanout_stage_s": 25.9, "units": 1000}]
    r = calibrate_fanout("media_fanout_video_v1", "objects", curve)
    assert r.status == "insufficient_evidence" and "边界" in r.reason, r


def test_fanout_interior_min_after_rebound_proposed():
    # 补到 F=128 见回升(F=64 成内部真极小)→ 可标定 upp=round(1000/64)=16。
    curve = [{"F": 1, "fanout_stage_s": 960.4, "units": 1000}, {"F": 4, "fanout_stage_s": 247.2, "units": 1000},
             {"F": 8, "fanout_stage_s": 131.2, "units": 1000}, {"F": 16, "fanout_stage_s": 70.7, "units": 1000},
             {"F": 32, "fanout_stage_s": 40.3, "units": 1000}, {"F": 64, "fanout_stage_s": 25.9, "units": 1000},
             {"F": 128, "fanout_stage_s": 28.1, "units": 1000}]
    r = calibrate_fanout("media_fanout_video_v1", "objects", curve)
    assert r.status == "proposed", r
    assert r.evidence["argmin_F"] == 64 and r.proposed["units_per_partition"] == 16
    assert r.proposed["peak_n_cap"] == 64  # 设计裁定 2026-07-24:防 units>1024 推 F>实测最优


def test_fanout_too_few_points_insufficient():
    r = calibrate_fanout("media_fanout_video_v1", "objects",
                         [{"F": 1, "fanout_stage_s": 8.0, "units": 100}])
    assert r.status == "insufficient_evidence" and "< 3" in r.reason
