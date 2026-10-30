"""并发 UDF 的 actor-ready 超时策略。"""
from __future__ import annotations

import pytest

pytest.importorskip("daft", reason="pipeline_builder 顶层 import daft")

from runner import pipeline_builder as pb  # noqa: E402


def _enable_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOLC_UDF_CONCURRENCY", "4")
    monkeypatch.setenv("VOLC_UDF_USE_PROCESS", "1")


def test_timeout_not_applied_without_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOLC_UDF_CONCURRENCY", raising=False)
    monkeypatch.delenv("VOLC_UDF_ACTOR_TIMEOUT", raising=False)
    assert pb._actor_udf_ready_timeout_s() is None


def test_timeout_defaults_to_short_daft_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_concurrency(monkeypatch)
    monkeypatch.delenv("VOLC_UDF_ACTOR_TIMEOUT", raising=False)
    assert pb._actor_udf_ready_timeout_s() == 120


@pytest.mark.parametrize("value", ["0", "abc", "600"])
def test_invalid_or_overwide_timeout_is_rejected(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    _enable_concurrency(monkeypatch)
    monkeypatch.setenv("VOLC_UDF_ACTOR_TIMEOUT", value)
    with pytest.raises(ValueError, match="VOLC_UDF_ACTOR_TIMEOUT"):
        pb._actor_udf_ready_timeout_s()


def test_apply_sets_requested_short_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_concurrency(monkeypatch)
    monkeypatch.setenv("VOLC_UDF_ACTOR_TIMEOUT", "90")
    seen: dict[str, int] = {}

    def fake_set_execution_config(**kwargs) -> None:
        seen.update(kwargs)

    monkeypatch.setattr(pb.daft, "set_execution_config", fake_set_execution_config)
    pb._apply_actor_udf_timeout()
    assert seen == {"actor_udf_ready_timeout": 90}


def test_apply_loud_fails_when_daft_rejects_config(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_concurrency(monkeypatch)

    def reject_config(**_kwargs) -> None:
        raise TypeError("unsupported")

    monkeypatch.setattr(pb.daft, "set_execution_config", reject_config)
    with pytest.raises(RuntimeError, match="缺少内部启动上界"):
        pb._apply_actor_udf_timeout()
