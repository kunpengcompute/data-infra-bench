"""Memory bandwidth: counter discovery, perf parsing, calibration and workload summary."""
from pathlib import Path
import json

from runner import membw


def _pmu(root: Path, name: str, events=(), formats=()) -> None:
    for event in events:
        (root / name / "events").mkdir(parents=True, exist_ok=True)
        (root / name / "events" / event).write_text("config=0x1\n")
    for fmt in formats:
        (root / name / "format").mkdir(parents=True, exist_ok=True)
        (root / name / "format" / fmt).write_text("config:8-9\n")
    (root / name).mkdir(parents=True, exist_ok=True)


def test_discover_prefers_memory_controller_pmus_by_family(tmp_path):
    hisi = tmp_path / "hisi"
    _pmu(hisi, "hisi_sccl1_ddrc0", ("flux_rd", "flux_wr", "act_cmd"))
    _pmu(hisi, "hisi_sccl3_ddrc1_0", ("flux_rd", "flux_wr"))
    _pmu(hisi, "hisi_sccl1_l3c0", ("rd_cpipe",))
    found = membw.discover(str(hisi), perf_names=[])
    assert found["family"] == "hisi_ddrc"
    assert found["read"] == ["hisi_sccl1_ddrc0/flux_rd/", "hisi_sccl3_ddrc1_0/flux_rd/"]
    assert found["write"] == ["hisi_sccl1_ddrc0/flux_wr/", "hisi_sccl3_ddrc1_0/flux_wr/"]

    umc = tmp_path / "umc"
    _pmu(umc, "amd_umc_0", formats=("event", "rdwrmask"))
    _pmu(umc, "amd_umc_1", formats=("event", "rdwrmask"))
    _pmu(umc, "amd_df", formats=("event",))
    found = membw.discover(str(umc), perf_names=[])
    assert found["family"] == "amd_umc"
    assert found["read"] == ["amd_umc_0/event=0x0a,rdwrmask=0x1/", "amd_umc_1/event=0x0a,rdwrmask=0x1/"]

    imc = tmp_path / "imc"
    _pmu(imc, "uncore_imc_0", ("cas_count_read", "cas_count_write"))
    assert membw.discover(str(imc), perf_names=[])["family"] == "intel_imc"

    df = tmp_path / "df"
    _pmu(df, "amd_df", formats=("event",))
    names = ["cycles", "local_processor_read_data_beats_cs0", "local_processor_write_data_beats_cs0",
             "remote_processor_read_data_beats_cs1", "dram_channel_data_controller_0"]
    found = membw.discover(str(df), perf_names=names)
    assert found["family"] == "amd_df"
    assert found["read"] == ["local_processor_read_data_beats_cs0", "remote_processor_read_data_beats_cs1"]
    assert found["write"] == ["local_processor_write_data_beats_cs0"]

    assert membw.discover(str(tmp_path / "none"), perf_names=["cycles"]) is None


def test_parse_perf_handles_interval_and_uncounted_lines():
    text = ("# started on x\n\n"
            "1.001,100,,hisi_sccl1_ddrc0/flux_rd/,1000,100.00,,\n"
            "1.001,<not counted>,,hisi_sccl1_ddrc0/flux_wr/,0,0.00,,\n"
            "2.002,300,,hisi_sccl1_ddrc0/flux_rd/,1000,100.00,,\n")
    rows = membw.parse_perf(text, interval=True)
    assert rows == [(1.001, "hisi_sccl1_ddrc0/flux_rd/", 100.0), (1.001, "hisi_sccl1_ddrc0/flux_wr/", None),
                    (2.002, "hisi_sccl1_ddrc0/flux_rd/", 300.0)]
    plain = membw.parse_perf("5,,a/flux_rd/,1,100.00,,\n7,,a/flux_wr/,1,100.00,,\n", interval=False)
    events = {"read": ["a/flux_rd/"], "write": ["a/flux_wr/"]}
    assert membw.totals(plain, events) == {"read": 5.0, "write": 7.0}
    assert membw.totals(rows, {"read": ["hisi_sccl1_ddrc0/flux_rd/"], "write": ["hisi_sccl1_ddrc0/flux_wr/"]}) \
        == {"read": 400.0, "write": None}


def test_snap_unit_and_calibration_use_known_traffic_minus_idle_background():
    assert membw.snap_unit(31.7) == 32.0
    assert membw.snap_unit(1048576 * 1.1) == 1048576.0      # perf-scaled MiB counts
    assert membw.snap_unit(48.0) is None                      # between 32 and 64: not trusted
    assert membw.snap_unit(None) is None and membw.snap_unit(0) is None
    all_core = {"read": {"window_s": 2.0, "expected_bytes": {"read": 3200, "write": 0}, "counts": {"read": 110, "write": 1}},
                "write": {"window_s": 2.0, "expected_bytes": {"read": 0, "write": 6400}, "counts": {"read": 3, "write": 210}}}
    idle = {"seconds": 4.0, "counts": {"read": 20, "write": 20}}
    cal = membw.calibrate(all_core, idle)
    assert cal["read"] == {"measured_bytes_per_count": 32.0, "unit_bytes": 32.0}
    assert cal["write"] == {"measured_bytes_per_count": 32.0, "unit_bytes": 32.0}
    assert cal["ok"] is True
    all_core["write"]["counts"]["write"] = None
    assert membw.calibrate(all_core, idle)["ok"] is False


def test_sampler_plan_needs_calibration_and_uses_the_highest_kernel_for_headroom():
    cap = {"counters": {"family": "hisi_ddrc", "events": {"read": ["r"], "write": ["w"]}, "idle_gbps": 0.5,
                        "calibration": {"ok": True, "read": {"unit_bytes": 32.0}, "write": {"unit_bytes": 32.0}}},
           "gbps": {"read": 170.0, "write": 200.0, "copy": 126.0}, "headline": {"gbps": 126.0}}
    plan = membw.sampler_plan(cap)
    assert plan["capability_gbps"] == 200.0 and plan["unit_bytes"] == {"read": 32.0, "write": 32.0}
    cap["counters"]["calibration"]["ok"] = False
    assert membw.sampler_plan(cap) is None


def test_summarize_intervals_rates_per_core_and_headroom():
    plan = {"family": "hisi_ddrc", "events": {"read": ["r"], "write": ["w"]}, "unit_bytes": {"read": 32.0, "write": 32.0},
            "idle_gbps": 0.5, "capability_gbps": 200.0}
    gb = 1e9 / 32
    rows = [(1.0, "r", 10 * gb), (1.0, "w", 10 * gb), (2.0, "r", 40 * gb), (2.0, "w", 0.0),
            (3.0, "r", None), (3.0, "w", 10 * gb), (3.0, "x", 99.0)]
    used = membw.summarize_intervals(rows, plan, cores=20, bucket_s=2.0)
    assert used["samples"] == 3 and used["uncounted_samples"] == 1 and used["duration_s"] == 3.0
    assert used["read_gb"] == 50.0 and used["write_gb"] == 20.0
    assert used["mean_gbps"] == round(70 / 3, 2) and used["peak_gbps"] == 40.0
    assert used["mean_gbps_per_core"] == round(70 / 3 / 20, 3) and used["peak_gbps_per_core"] == 2.0
    assert used["headroom_vs_peak"] == 5.0
    assert [t["t_s"] for t in used["timeline"]] == [0.0, 2.0]
    assert membw.summarize_intervals([], plan, cores=20)["samples"] == 0


def test_peak_above_the_capability_flags_the_capability_not_the_workload():
    """运行期峰值高于本机能力测量值时，标记的是能力测量偏低，而不是负载受带宽限制。"""
    plan = {"family": "hisi_ddrc", "events": {"read": ["r"], "write": ["w"]}, "unit_bytes": {"read": 32.0, "write": 32.0},
            "idle_gbps": 0.05, "capability_gbps": 537.67}
    gb = 1e9 / 32
    used = membw.summarize_intervals([(1.0, "r", 300 * gb), (1.0, "w", 284.6 * gb)], plan, cores=168)
    assert used["headroom_vs_peak"] == 0.92 and used["capability_below_peak"] is True
    ok = membw.summarize_intervals([(1.0, "r", 100 * gb), (1.0, "w", 100 * gb)], plan, cores=168)
    assert "capability_below_peak" not in ok and ok["headroom_vs_peak"] == 2.69
