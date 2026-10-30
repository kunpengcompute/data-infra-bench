"""离线向量索引扩展链(B5)单测:参数派生纯逻辑 + 小型确定性向量集 build/reopen/Top-K/readback。

设计裁定 2026-07-29:先用小型确定性向量集验证 Top-K,再接 PDF embedding[384] 真产物。
真 build 需 lance(有则跑,否则 skip);参数派生纯函数本机必跑。
"""
from __future__ import annotations

import pytest

from runner import vector_index as vi


# ---- 参数派生(纯逻辑,不碰 lance)----

def test_num_sub_vectors_divides_dim():
    assert vi._derive_num_sub_vectors(384) == 48 and 384 % 48 == 0
    for dim in (128, 256, 384, 512, 768):
        k = vi._derive_num_sub_vectors(dim)
        assert dim % k == 0 and k >= 1                # 必整除 dim


def test_num_partitions_bounds():
    assert vi._derive_num_partitions(512) == 22       # ≈√512
    assert vi._derive_num_partitions(1) == 1
    assert vi._derive_num_partitions(4) <= 4           # 不超过 rows


def test_resolve_index_type_auto_and_explicit():
    assert vi._resolve_index_type("auto", 8)[0] == "IVF_FLAT"      # 小表
    assert vi._resolve_index_type("auto", 256)[0] == "IVF_PQ"      # 达阈值
    assert vi._resolve_index_type("auto", 999)[0] == "IVF_PQ"
    assert vi._resolve_index_type("IVF_FLAT", 8)[0] == "IVF_FLAT"  # 显式 FLAT 放行
    with pytest.raises(ValueError):
        vi._resolve_index_type("IVF_PQ", 8)                        # 显式 PQ<256 loud-fail


# ---- 端到端(需 lance+numpy;小型确定性集)----

_lance = pytest.importorskip("lance")
np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")


def _make_vec_lance(tmp_path, N=512, d=384):
    import os as _os
    _os.makedirs(str(tmp_path), exist_ok=True)
    rng = np.random.default_rng(0)
    V = rng.normal(0, 0.01, (N, d)).astype(np.float32)
    for i in range(N):
        V[i, i % d] += 1.0                              # row i 在第 i%d 维凸起 → 确定性最近邻
    p = str(tmp_path / "v.lance")
    _lance.write_dataset(pa.table({
        "id": list(range(N)),
        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(V.reshape(-1)), d)}), p, mode="overwrite")
    return p, V


def test_metric_default_is_cosine(tmp_path):
    p, _ = _make_vec_lance(tmp_path, N=8)
    info = vi.build_vector_index(p, "embedding")                    # 核心 API 默认 metric 也须 cosine
    assert info["metric"] == "cosine"                               # 与 CLI/ MiniLM 归一化一致


def test_build_param_validation(tmp_path):
    p8, _ = _make_vec_lance(tmp_path / "a", N=8)
    with pytest.raises(ValueError):
        vi.build_vector_index(p8, "embedding", num_sub_vectors=48)  # 非 PQ 传 nsub → 报错(不悄悄忽略)
    with pytest.raises(ValueError):
        vi.build_vector_index(p8, "embedding", num_partitions=99)   # num_partitions>rows
    p512, _ = _make_vec_lance(tmp_path / "b", N=512)
    with pytest.raises(ValueError):
        vi.build_vector_index(p512, "embedding", num_sub_vectors=7)  # PQ:7 不整除 384


def test_no_deprecated_lance_api(tmp_path):
    # index_names/has/partitions 走 describe_indices/stats.index_stats,不触发 DeprecationWarning
    import warnings
    p, _ = _make_vec_lance(tmp_path, N=64)
    vi.build_vector_index(p, "embedding")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert vi.has_vector_index(p) and vi.index_names(p) == ["embedding_idx"]
        vi.index_partitions(p)


def test_build_reopen_topk_deterministic_512_ivf_pq(tmp_path):
    p, V = _make_vec_lance(tmp_path, N=512)
    info = vi.build_vector_index(p, "embedding")                    # auto → IVF_PQ(512>=256)
    assert info["resolved_index_type"] == "IVF_PQ" and info["num_sub_vectors"] == 48
    assert info["metric"] == "cosine"
    assert info["requested_index_type"] == "AUTO" and "auto" in info["selection_reason"]
    assert vi.has_vector_index(p) is True                           # 重开带持久化索引
    for k in (1, 5, 10):
        rows = vi.topk_search(p, "embedding", V[5], k, nprobes=22, extra_columns=["id"])
        assert len(rows) == k and rows[0]["id"] == 5 and "_distance" in rows[0]


def test_small_table_auto_ivf_flat(tmp_path):
    # 小表(8 行,< 256)→ auto 选 IVF_FLAT、不传 num_sub_vectors、可重开可检索
    p, V = _make_vec_lance(tmp_path, N=8)
    info = vi.build_vector_index(p, "embedding")
    assert info["resolved_index_type"] == "IVF_FLAT" and info["num_sub_vectors"] is None
    assert vi.has_vector_index(p) is True
    rows = vi.topk_search(p, "embedding", V[0], 3, extra_columns=["id"])
    assert len(rows) == 3 and rows[0]["id"] == 0 and "_distance" in rows[0]


def test_explicit_ivf_pq_too_small_loud_fail(tmp_path):
    p, _ = _make_vec_lance(tmp_path, N=8)
    with pytest.raises(ValueError):
        vi.build_vector_index(p, "embedding", index_type="IVF_PQ")  # 不悄悄降级


def test_verify_index_and_search_golden(tmp_path):
    p, V = _make_vec_lance(tmp_path)
    vi.build_vector_index(p, "embedding")
    obs = vi.verify_index_and_search(p, "embedding", V[7], k=8, nprobes=22)
    assert obs["index_reopenable"] and obs["topk_count_ok"] and obs["readback_ok"] and obs["has_distance"]


def test_build_non_vector_column_loud_fail(tmp_path):
    p, _ = _make_vec_lance(tmp_path)
    with pytest.raises(ValueError):
        vi.build_vector_index(p, "id")                   # 非 fixed_size_list → loud-fail


def test_validate_search_checks(tmp_path):
    p, V = _make_vec_lance(tmp_path, N=64)               # <256 → IVF_FLAT
    vi.build_vector_index(p, "embedding")
    q = list(map(float, V[0]))
    vi.validate_search(p, "embedding", q, 5, nprobes=4, expected_dim=384)   # 合法,不抛
    with pytest.raises(ValueError):
        vi.validate_search(p, "embedding", q, 999)                          # k>rows
    with pytest.raises(ValueError):
        vi.validate_search(p, "embedding", q, 0)                            # k<1
    with pytest.raises(ValueError):
        vi.validate_search(p, "embedding", q[:100], 5)                      # 查询维度错
    with pytest.raises(ValueError):
        vi.validate_search(p, "embedding", q, 5, expected_dim=512)          # 列维度 != 期望
    parts = vi.index_partitions(p)
    if parts is not None:
        with pytest.raises(ValueError):
            vi.validate_search(p, "embedding", q, 5, nprobes=parts + 1)     # nprobes>分区数


def test_cli_help_has_subcommands():
    import subprocess
    import sys
    from pathlib import Path as _P
    r = subprocess.run([sys.executable, str(_P(__file__).resolve().parents[1]
                        / "scripts/pipelines/build_vector_index.py"), "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and all(m in r.stdout for m in ("build", "search", "verify"))
