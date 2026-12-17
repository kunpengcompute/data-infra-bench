"""P2-apply 门控回归:默认 observe-only(不接管);授权+推荐有效才接管;显式参数恒优先;永不抛。

口径(设计):shadow 攒证据 → 逐条 rule_id 授权 → apply 才接管默认值。
"""
from __future__ import annotations

from runner.parallelism_apply import apply_enabled_rules, apply_parallelism

REC = {"axis": "into_partitions", "value": 24, "source": "derived",
       "rule_id": "into_partitions_cpu_bound_x86_v1"}


def test_default_off_does_not_take_over():
    # 白名单空 = 默认关 → 不接管(行为与现状一致)
    prof, dec = apply_parallelism({"ray_num_cpus": 32}, REC, enabled=frozenset())
    assert "into_partitions" not in prof and dec["mode"] == "observe_only"


def test_explicit_wins_even_when_authorized():
    # 显式 task/sweep 参数已设 → 恒优先,即使规则已授权也不覆盖
    prof, dec = apply_parallelism({"into_partitions": 8}, REC, enabled="all")
    assert prof["into_partitions"] == 8 and dec["mode"] == "explicit_kept"


def test_authorized_rule_takes_over_default():
    prof, dec = apply_parallelism({"ray_num_cpus": 32}, REC, enabled=frozenset({REC["rule_id"]}))
    assert prof["into_partitions"] == 24 and dec["mode"] == "applied" and dec["rule_id"] == REC["rule_id"]


def test_authorized_but_non_derived_not_applied():
    # 推荐非 derived 有效值(system_default/None)→ 即使授权也不接管
    rec = {**REC, "source": "system_default", "value": None}
    prof, dec = apply_parallelism({}, rec, enabled="all")
    assert "into_partitions" not in prof and dec["mode"] == "observe_only"


def test_fanout_axis_takes_over_when_authorized():
    rec = {"axis": "fanout_partitions", "value": 33, "source": "derived",
           "rule_id": "media_fanout_audio_v1"}
    prof, dec = apply_parallelism({}, rec, enabled="all")
    assert prof["fanout_partitions"] == 33 and dec["mode"] == "applied"


def test_udf_axis_not_a_profile_key_skipped():
    # udf_concurrency 走 env 非 cluster_profile 键 → apply 不接管(skip)
    rec = {"axis": "udf_concurrency", "value": 4, "source": "derived", "rule_id": "udf_concurrency_gil_v1"}
    prof, dec = apply_parallelism({}, rec, enabled="all")
    assert dec["mode"] == "skip" and "udf_concurrency" not in prof


def test_enabled_rules_env_parsing():
    # 默认开(未设/空/all → "all");显式 off 家族 → 关;列表 → 白名单
    assert apply_enabled_rules("") == "all"
    assert apply_enabled_rules("  ") == "all"
    assert apply_enabled_rules("all") == "all"
    for off in ("off", "none", "0", "false", "NO"):
        assert apply_enabled_rules(off) == frozenset(), off
    r = apply_enabled_rules("r1, r2 ,r3")
    assert r == frozenset({"r1", "r2", "r3"})


def test_default_on_takes_over_active_rule():
    # 未设 env → 默认开 → active 规则的 derived 推荐接管缺省
    prof, dec = apply_parallelism({"ray_num_cpus": 32}, REC, enabled=apply_enabled_rules(""))
    assert prof["into_partitions"] == 24 and dec["mode"] == "applied"


def test_never_raises_on_garbage():
    prof, dec = apply_parallelism(None, None, enabled="all")
    assert isinstance(prof, dict) and dec["mode"] == "skip"


def test_resolve_fanout_default_uses_ratified_constants(monkeypatch):
    # 两层 media 缺省:apply 开(默认)→ 用 ratified 常数(audio 200 段/分区、video 16 对象/分区),cpu 封顶 64
    from runner.parallelism_apply import resolve_fanout_default
    monkeypatch.delenv("VOLC_PARALLELISM_APPLY", raising=False)
    assert resolve_fanout_default("segments", 6412, cpu=128) == 33   # ceil(6412/200)
    assert resolve_fanout_default("objects", 1000, cpu=128) == 63    # ceil(1000/16)
    assert resolve_fanout_default("segments", 20000, cpu=128) == 64  # peak_n_cap=64 封顶


def test_resolve_fanout_default_off_returns_none(monkeypatch):
    from runner.parallelism_apply import resolve_fanout_default
    monkeypatch.setenv("VOLC_PARALLELISM_APPLY", "off")
    assert resolve_fanout_default("segments", 6412, cpu=128) is None  # 关→调用方回落启发式
