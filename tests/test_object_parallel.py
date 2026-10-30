"""对象层分区并行(B3)dev 侧单测：负值 loud-fail、N=1 串行语义、requested/actual 指标、
以及三条两层 runner + CLI 的接线契约。

这些是**纯机制**单测(不跑 daft/ray)：分区语义与校验收敛在 runner.object_parallel，用 FakeDf
验证 into_partitions 只在 N>=2 触发、N=1/None 保持串行、requested/actual 如实上报；再用
inspect.signature 验三条对象层函数与其 wrapper 都接了 object_partitions 参数(默认 None=串行基线)。
真分区加速由 benchmark 主机上的 N-sweep 验证。
"""
from __future__ import annotations

import inspect
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]

from runner.object_parallel import (
    apply_object_partitions,
    object_parallel_info,
    validate_object_partitions,
)


class _FakeDf:
    """记录 into_partitions 调用的假 df；num_partitions 反映当前(逻辑)分区数。"""

    def __init__(self, nparts: int = 1):
        self._nparts = nparts
        self.into_calls: list[int] = []

    def into_partitions(self, n: int) -> "_FakeDf":
        self.into_calls.append(n)
        self._nparts = n
        return self

    def num_partitions(self) -> int:
        return self._nparts


# ---- validate_object_partitions：负值 loud-fail，1/None/>=2 放行 ----

@pytest.mark.parametrize("val", [None, 1, 2, 8, 64, 96])
def test_validate_accepts_serial_and_parallel(val):
    validate_object_partitions(val)  # 不抛即通过


@pytest.mark.parametrize("bad", [0, -1, -8])
def test_validate_loud_fail_on_non_positive(bad):
    with pytest.raises(ValueError) as ei:
        validate_object_partitions(bad)
    assert "object_partitions" in str(ei.value)  # 报错点名参数，不静默夹到 1


# ---- apply_object_partitions：N=1/None 串行(不分区)，N>=2 才 into_partitions ----

def test_apply_none_is_serial_no_repartition():
    df = _FakeDf(nparts=1)
    out, info = apply_object_partitions(df, None)
    assert out is df
    assert df.into_calls == []  # 未分区
    assert info == {"object_partitions_requested": None, "object_partitions_actual": 1}


def test_apply_one_is_serial_no_repartition():
    df = _FakeDf(nparts=1)
    out, info = apply_object_partitions(df, 1)
    assert out is df
    assert df.into_calls == []  # N=1 显式串行，绝不 into_partitions(1)
    assert info == {"object_partitions_requested": 1, "object_partitions_actual": 1}


@pytest.mark.parametrize("n", [2, 8, 16, 32, 64, 96])
def test_apply_ge2_repartitions_and_reports(n):
    df = _FakeDf(nparts=1)
    out, info = apply_object_partitions(df, n)
    assert df.into_calls == [n]  # 恰好分区一次到 N
    assert info["object_partitions_requested"] == n
    assert info["object_partitions_actual"] == n


def test_info_actual_none_when_num_partitions_unavailable():
    class _NoParts:
        def num_partitions(self):
            raise RuntimeError("no plan")

    info = object_parallel_info(_NoParts(), 8)
    assert info == {"object_partitions_requested": 8, "object_partitions_actual": None}


# ---- 接线契约：三条对象层函数 + 三个 wrapper 都接 object_partitions(默认 None) ----

def _param(func, name):
    return inspect.signature(func).parameters.get(name)


def test_object_stage_funcs_accept_object_partitions():
    from runner.two_layer_audio import run_audio_object_stage
    from runner.two_layer_pipeline import run_object_stage
    from runner.two_layer_video_segments import run_video_object_stage

    for fn in (run_object_stage, run_video_object_stage, run_audio_object_stage):
        p = _param(fn, "object_partitions")
        assert p is not None, f"{fn.__name__} 缺 object_partitions 形参"
        assert p.default is None, f"{fn.__name__} 默认须 None(串行基线)"


def test_wrappers_accept_object_partitions():
    from runner.two_layer_audio import run_two_layer_audio
    from runner.two_layer_pipeline import run_two_layer_video
    from runner.two_layer_video_segments import run_two_layer_video_segments

    for fn in (run_two_layer_video, run_two_layer_video_segments, run_two_layer_audio):
        p = _param(fn, "object_partitions")
        assert p is not None, f"{fn.__name__} 缺 object_partitions 形参"
        assert p.default is None, f"{fn.__name__} 默认须 None(串行基线)"


@pytest.mark.parametrize("script", [
    "scripts/pipelines/run_two_layer_video.py",
    "scripts/pipelines/run_two_layer_video_segments.py",
    "scripts/pipelines/run_two_layer_audio.py",
])
def test_cli_exposes_object_partitions_flag(script):
    """--help 短路在任何 daft import 之前，故此测试不依赖 daft/ray。"""
    r = subprocess.run([sys.executable, str(_REPO / script), "--help"],
                       capture_output=True, text=True, cwd=str(_REPO))
    assert r.returncode == 0, r.stderr
    assert "--object-partitions" in r.stdout


# ---- 策略链接入(B3 标定后):classify→resolve→apply,object_partitions=对象层 into_partitions 轴 ----

def test_classify_routes_two_layer_object_stage_to_into_partitions():
    from runner.parallelism_policy import Axis, Engine, PipelineSpec, StageKind, classify_axis
    obj = classify_axis(PipelineSpec((), is_two_layer=True, two_layer_stage="object"), Engine.DAFT_RAY)
    assert obj.axis is Axis.INTO_PARTITIONS
    assert obj.stage_kind is StageKind.TWO_LAYER_OBJECT
    # fanout(默认/未声明 stage)仍走 fanout_partitions,不受影响
    fan = classify_axis(PipelineSpec((), is_two_layer=True), Engine.DAFT_RAY)
    assert fan.axis is Axis.FANOUT_PARTITIONS


@pytest.mark.parametrize("objs,cpu,expect", [(1000, 64, 64), (20, 64, 20), (1000, 160, 160), (996, 64, 64)])
def test_resolve_object_rule_is_min_objects_cpu(objs, cpu, expect):
    """object_partitions_media_v1:N=min(对象数,cpu)(units_per_partition=1 + cpu_cap + peak_n_cap=null)。"""
    from runner.parallelism_policy import (DataSize, PipelineSpec, Source, Unit, WorkloadKind,
                                           load_parallelism_policy, resolve_parallelism)
    dec = resolve_parallelism(
        PipelineSpec((), is_two_layer=True, two_layer_stage="object"),
        DataSize(Unit.OBJECTS, objs, Source.MANIFEST), cpu, load_parallelism_policy(),
        arch="x86_64", workload_kind=WorkloadKind.MEDIA_OBJECT)
    assert dec.value == expect
    assert dec.source.value == "derived"
    assert dec.rule_id == "object_partitions_media_v1"


def test_resolve_object_partitions_explicit_wins(monkeypatch):
    from runner.object_parallel import resolve_object_partitions
    monkeypatch.setenv("VOLC_PARALLELISM_APPLY", "all")
    assert resolve_object_partitions(8, 1000, "x86_64") == 8  # 显式恒优先,不被标定覆盖


def test_resolve_object_partitions_apply_default_and_off(monkeypatch):
    from runner.object_parallel import detect_cpu_budget, resolve_object_partitions
    monkeypatch.setenv("VOLC_PARALLELISM_APPLY", "all")
    got = resolve_object_partitions(None, 1000, "x86_64")
    assert got == min(1000, detect_cpu_budget())  # apply 开 → 标定 N=min(对象数,cpu)
    monkeypatch.setenv("VOLC_PARALLELISM_APPLY", "off")
    assert resolve_object_partitions(None, 1000, "x86_64") is None  # apply 关 → 串行基线


def test_object_stage_shadow_routes_to_object_rule():
    from runner.parallelism_shadow import parallelism_shadow
    s = parallelism_shadow({"pipeline": []}, {"ray_num_cpus": 64}, "daft_ray", "x86_64",
                           object_stage={"units": 1000, "actual_partitions": 64})
    assert s["mode"] == "shadow_observe_only"
    rec = s["recommended"]
    assert rec["axis"] == "into_partitions"
    assert rec["rule_id"] == "object_partitions_media_v1"
    assert rec["value"] == 64  # min(1000, 64)
    assert s["actual"] == {"object_partitions": 64}
