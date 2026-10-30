"""run_perf_rounds 的实际生效值折叠（_collapse）单测。

USL 的 N 必须用实际分区、且跨轮应恒定；_collapse 保证：全等→取值+consistent，
不等→consistent=False 并列出所有取值（不静默取一个，供排障）。
"""
from __future__ import annotations

import runner.run_perf_rounds as rr


def test_collapse_all_equal():
    c = rr._collapse([32, 32, 32])
    assert c == {"value": 32, "consistent": True, "values": None}


def test_collapse_ignores_none():
    c = rr._collapse([None, 64, 64])
    assert c["value"] == 64 and c["consistent"] is True and c["values"] is None


def test_collapse_inconsistent_lists_all():
    c = rr._collapse([32, 48, 32])
    assert c["consistent"] is False
    assert set(c["values"]) == {32, 48}
    # 不一致时 value 兜底为最后一次实测（供人看，但 consistent=False 才是判据）
    assert c["value"] == 32


def test_collapse_all_none():
    c = rr._collapse([None, None])
    assert c == {"value": None, "consistent": True, "values": None}


def test_collapse_fingerprint_strings():
    same = rr._collapse(["sha:abc", "sha:abc"])
    assert same["value"] == "sha:abc" and same["consistent"] is True
    diff = rr._collapse(["sha:abc", "sha:def"])
    assert diff["consistent"] is False and set(diff["values"]) == {"sha:abc", "sha:def"}
