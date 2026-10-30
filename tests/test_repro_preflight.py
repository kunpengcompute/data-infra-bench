"""P5-A 跨机可复现预检单测（纯逻辑）。

覆盖：通过 / 缺 sidecar / 输入漂移 / 环境漂移 / dirty tree / SHA 不同。env_diff_fn 注入，
compare 复用 scale_freeze.compare_sidecars（真 parity 语义）。不跑 pipeline、不碰 unblock_perf。
"""
from __future__ import annotations

from runner import repro_preflight as R


def _sidecar(pipeline="p1", *, files=3, nbytes=100, rollup="abc", rows=10, input_path=None):
    return {"pipeline": pipeline, "modality": "text", "files": files, "bytes": nbytes,
            "sha256_rollup": rollup, "rows": rows, "partition_spec": {"num_fragments": 1},
            "metrics": {"objects": rows}, "input_path": input_path}


def _machine(arch="aarch64", *, sha="deadbeef", clean=True, sidecars=None, env=None):
    scs = sidecars if sidecars is not None else [
        R.collect_sidecar("p1", "/root", lambda _p: _sidecar("p1"))]
    return R.build_manifest(arch=arch, git_sha=sha, git_dirty=not clean,
                            env_fingerprint=env or {"blas": "openblas"},
                            sidecars=scs, timestamp_utc="2026-08-05T00:00:00Z")


_NO_HARD = lambda a, b: {"hard": [], "soft": []}                       # noqa: E731
_HARD = lambda a, b: {"hard": [("blas", a.get("blas"), b.get("blas"))], "soft": []}  # noqa: E731


def test_collect_sidecar_present_and_missing():
    got = R.collect_sidecar("p1", "/root/frozen", lambda _p: _sidecar("p1"))
    assert got["present"] and got["digest"] and got["sidecar"]["pipeline"] == "p1"
    assert got["path"].endswith("p1.scale.freeze.json")
    miss = R.collect_sidecar("p2", "/root/frozen", lambda _p: None)
    assert miss["present"] is False and miss["digest"] is None and miss["sidecar"] is None


def test_pass_when_all_aligned():
    a, b = _machine("aarch64"), _machine("x86_64")
    rep = R.compare_manifests(a, b, env_diff_fn=_NO_HARD)
    assert rep["pass"] is True and rep["errors"] == []
    assert set(rep["closes_gates"]) == {"input_parity", "env_consistency", "git_sha_clean"}
    assert rep["pipelines"]["p1"]["ok"] and rep["pipelines"]["p1"]["digest_match"] is True


def test_fail_missing_sidecar():
    a = _machine("aarch64")
    b = _machine("x86_64", sidecars=[R.collect_sidecar("p1", "/root", lambda _p: None)])
    rep = R.compare_manifests(a, b, env_diff_fn=_NO_HARD)
    assert rep["pass"] is False
    assert any("缺 sidecar" in e for e in rep["errors"])


def test_fail_input_drift():
    a = _machine("aarch64")
    b = _machine("x86_64", sidecars=[
        R.collect_sidecar("p1", "/root", lambda _p: _sidecar("p1", nbytes=999))])  # bytes 漂移
    rep = R.compare_manifests(a, b, env_diff_fn=_NO_HARD)
    assert rep["pass"] is False
    assert any("parity" in e and "bytes" in e for e in rep["errors"])
    assert rep["pipelines"]["p1"]["digest_match"] is False


def test_fail_env_hard_drift():
    a = _machine("aarch64", env={"blas": "openblas"})
    b = _machine("x86_64", env={"blas": "mkl"})
    rep = R.compare_manifests(a, b, env_diff_fn=_HARD)
    assert rep["pass"] is False
    assert any("环境硬性不一致" in e for e in rep["errors"])
    assert rep["env_hard_diff"]


def test_fail_dirty_tree():
    a = _machine("aarch64", clean=False)
    b = _machine("x86_64", clean=True)
    rep = R.compare_manifests(a, b, env_diff_fn=_NO_HARD)
    assert rep["pass"] is False
    assert any("dirty tree" in e for e in rep["errors"])


def test_fail_sha_differ():
    a = _machine("aarch64", sha="aaaa")
    b = _machine("x86_64", sha="bbbb")
    rep = R.compare_manifests(a, b, env_diff_fn=_NO_HARD)
    assert rep["pass"] is False
    assert any("git SHA 不同" in e for e in rep["errors"])
    assert rep["git"]["sha_match"] is False


def test_soft_env_diff_does_not_fail():
    a, b = _machine("aarch64"), _machine("x86_64")
    soft = lambda x, y: {"hard": [], "soft": [("logical_cores", 80, 192)]}  # noqa: E731
    rep = R.compare_manifests(a, b, env_diff_fn=soft)
    assert rep["pass"] is True and rep["env_soft_diff"]        # 软性差异只报不作废


def _lance_logical(dataset_sha="same", *, rows=10):
    return {
        "status": "ok",
        "algorithm": "lance-column-content-sha256.v1",
        "rows": rows,
        "schema": [{"name": "text", "type": "string", "nullable": True}],
        "column_sha256": {"text": dataset_sha},
        "dataset_sha256": dataset_sha,
        "batches": 1,
    }


def test_lance_logical_content_passes_when_physical_layout_differs():
    a_sc = _sidecar(files=3, nbytes=100, rollup="arm", input_path="/a/p1.lance")
    b_sc = _sidecar(files=8, nbytes=250, rollup="x86", input_path="/b/p1.lance")
    a = _machine("aarch64", sidecars=[
        R.collect_sidecar("p1", "/root", lambda _p: a_sc,
                          lance_fingerprint_fn=lambda _p: _lance_logical())
    ])
    b = _machine("x86_64", sidecars=[
        R.collect_sidecar("p1", "/root", lambda _p: b_sc,
                          lance_fingerprint_fn=lambda _p: _lance_logical())
    ])

    rep = R.compare_manifests(a, b, env_diff_fn=_NO_HARD)

    got = rep["pipelines"]["p1"]
    assert rep["pass"] is True
    assert got["parity_basis"] == "lance_logical_content"
    assert got["logical_match"] is True
    assert got["physical_layout_diffs"]


def test_lance_logical_content_mismatch_still_fails():
    sidecar = _sidecar(input_path="/a/p1.lance")
    a = _machine("aarch64", sidecars=[
        R.collect_sidecar("p1", "/root", lambda _p: sidecar,
                          lance_fingerprint_fn=lambda _p: _lance_logical("arm"))
    ])
    b = _machine("x86_64", sidecars=[
        R.collect_sidecar("p1", "/root", lambda _p: sidecar,
                          lance_fingerprint_fn=lambda _p: _lance_logical("x86"))
    ])

    rep = R.compare_manifests(a, b, env_diff_fn=_NO_HARD)

    assert rep["pass"] is False
    assert any("Lance 逻辑" in error for error in rep["errors"])
