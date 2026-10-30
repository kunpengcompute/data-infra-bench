"""离线向量索引扩展链(B5,设计裁定 2026-07-29):build → persist → reopen → Top-K → readback。

**离线扩展链,不进 11 Core/14 基线,不接在线服务,不改 PDF Core 主链**(设计 边界)。
基于 Lance 7.0.0 实测 API(不预设索引类型):create_index(IVF_PQ)持久化进 dataset;
scanner(nearest=...) 做 Top-K;has_index/list_indices 验重开。lance/numpy 惰性导入。

参数口径(实测):384 维 → num_sub_vectors 取 dim 的因子(默认 dim//8);num_partitions≈√rows
(受 rows 上限,小集合退到 1)。metric 默认 l2。
"""
from __future__ import annotations

import math
from typing import Any, Sequence

# Lance 7.0.0 实测(设计裁定 2026-07-29):IVF_PQ 少于 256 行直接失败;IVF_FLAT 在 1/8/64 行都能建/重开/检索。
# 故默认 auto:小表 IVF_FLAT、大表 IVF_PQ;显式 IVF_PQ 但行数不足 → loud-fail,不悄悄降级。
_IVF_PQ_MIN_ROWS = 256


def _resolve_index_type(requested: str, rows: int) -> tuple[str, str]:
    """按行数解析实际索引类型 + 选择理由。requested='auto' 自动选;显式 IVF_PQ<256 行 loud-fail。"""
    req = (requested or "auto").upper()
    if req == "AUTO":
        if rows < _IVF_PQ_MIN_ROWS:
            return "IVF_FLAT", f"auto: rows({rows}) < {_IVF_PQ_MIN_ROWS} → IVF_FLAT(小表训练不代表)"
        return "IVF_PQ", f"auto: rows({rows}) >= {_IVF_PQ_MIN_ROWS} → IVF_PQ"
    if req == "IVF_PQ" and rows < _IVF_PQ_MIN_ROWS:
        raise ValueError(
            f"显式 IVF_PQ 但 rows({rows}) < {_IVF_PQ_MIN_ROWS}(Lance 训练会失败);"
            f"用 index_type=auto 或 IVF_FLAT,不悄悄降级")
    return req, f"explicit: {req}"


def _derive_num_sub_vectors(dim: int) -> int:
    """PQ 子向量数:取能整除 dim 的、接近 dim//8 的值(实测 384→48)。"""
    target = max(1, dim // 8)
    for k in range(target, 0, -1):
        if dim % k == 0:
            return k
    return 1


def _derive_num_partitions(rows: int) -> int:
    """IVF 分区数 ≈ √rows,至少 1,不超过 rows(小集合训练不炸)。"""
    return max(1, min(rows, int(math.isqrt(max(1, rows)))))


def _vector_dim(dataset: Any, column: str) -> int:
    import pyarrow as pa
    t = dataset.schema.field(column).type
    if not pa.types.is_fixed_size_list(t):
        raise ValueError(f"列 {column!r} 非 fixed_size_list(向量索引要求定长向量列): {t}")
    return int(t.list_size)


def build_vector_index(lance_uri: str, column: str, *, index_type: str = "auto",
                       metric: str = "cosine", num_partitions: int | None = None,
                       num_sub_vectors: int | None = None, replace: bool = True) -> dict[str, Any]:
    """在 Lance dataset 的向量列上建索引并**持久化**。返回建索引参数(含 requested/resolved/reason)+ 统计。

    column 须是 fixed_size_list<float>[dim](如 PDF 的 embedding[384]),否则 loud-fail。
    index_type='auto':小表 IVF_FLAT、大表(>=256)IVF_PQ;num_sub_vectors 仅 IVF_PQ 用。
    metric 默认 **cosine**(与 CLI 及 MiniLM 归一化向量一致,设计裁定 2026-07-29;可显式 l2)。
    参数硬校验(设计裁定 2026-07-29):1<=num_partitions<=rows;PQ 时 1<=num_sub_vectors<=dim 且整除;
    非 PQ 传 num_sub_vectors 直接报错(不悄悄忽略)。
    """
    import lance
    ds = lance.dataset(lance_uri)
    rows = int(ds.count_rows())
    if rows <= 0:
        raise ValueError(f"空 dataset 无法建索引: {lance_uri}")
    dim = _vector_dim(ds, column)
    resolved, reason = _resolve_index_type(index_type, rows)
    npart = int(num_partitions) if num_partitions else _derive_num_partitions(rows)
    if not (1 <= npart <= rows):
        raise ValueError(f"num_partitions={npart} 越界(须 1<=n<=rows={rows})")
    if resolved != "IVF_PQ" and num_sub_vectors is not None:
        raise ValueError(f"num_sub_vectors 仅 IVF_PQ 有效;index_type 解析为 {resolved} 时禁传(避免被悄悄忽略)")
    kwargs: dict[str, Any] = {"index_type": resolved, "metric": metric,
                              "num_partitions": npart, "replace": replace}
    nsub: int | None = None
    if resolved == "IVF_PQ":   # num_sub_vectors 只对 PQ 有意义(设计裁定 2026-07-29)
        nsub = int(num_sub_vectors) if num_sub_vectors else _derive_num_sub_vectors(dim)
        if not (1 <= nsub <= dim) or dim % nsub != 0:
            raise ValueError(f"num_sub_vectors={nsub} 越界或不整除(须 1<=n<=dim={dim} 且 dim%n==0)")
        kwargs["num_sub_vectors"] = nsub
    ds.create_index(column, **kwargs)
    return {"lance_uri": lance_uri, "column": column,
            "requested_index_type": (index_type or "auto").upper(), "resolved_index_type": resolved,
            "selection_reason": reason, "metric": metric, "dim": dim, "rows": rows,
            "num_partitions": npart, "num_sub_vectors": nsub, "index_names": index_names(lance_uri)}


def _index_name(entry: Any) -> str | None:
    """describe_indices() 返回 IndexDescription(有 .name);兼容 dict 版本。"""
    return getattr(entry, "name", None) if not isinstance(entry, dict) else entry.get("name")


def index_names(lance_uri: str) -> list[str]:
    """reopen dataset 列出已持久化索引名(用 describe_indices,替代弃用 list_indices)。"""
    import lance
    ds = lance.dataset(lance_uri)
    return [n for n in (_index_name(i) for i in ds.describe_indices()) if n]


def has_vector_index(lance_uri: str) -> bool:
    """全新打开 dataset 是否带持久化索引(重开验证;不用弃用 API)。"""
    return bool(index_names(lance_uri))


def index_partitions(lance_uri: str, name: str | None = None) -> int | None:
    """读索引分区数(IVF)。用 ds.stats.index_stats(替代弃用 index_statistics)。
    无索引/取不到返回 None。排除 centroids(省内存,避 Lance 警告)。"""
    import json
    import os

    import lance
    os.environ.setdefault("LANCE_INCLUDE_VECTOR_CENTROIDS", "false")
    ds = lance.dataset(lance_uri)
    names = index_names(lance_uri)
    nm = name or (names[0] if names else None)
    if not nm:
        return None
    st = ds.stats.index_stats(nm)
    st = json.loads(st) if isinstance(st, str) else st
    idx = (st or {}).get("indices") or []
    return idx[0].get("num_partitions") if idx else None


def validate_search(lance_uri: str, column: str, query: Sequence[float], k: int,
                    *, nprobes: int | None = None, expected_dim: int | None = None) -> None:
    """检索前校验(设计裁定 2026-07-29 点4):向量列 fixed-size、维度匹配、1<=k<=rows、nprobes<=分区数。"""
    import lance
    ds = lance.dataset(lance_uri)
    rows = int(ds.count_rows())
    dim = _vector_dim(ds, column)   # 顺带验 fixed_size_list
    if expected_dim is not None and dim != int(expected_dim):
        raise ValueError(f"向量列 dim={dim} != 期望 {expected_dim}")
    if len(query) != dim:
        raise ValueError(f"query 维度 {len(query)} != 向量列 dim {dim}")
    if not (1 <= int(k) <= rows):
        raise ValueError(f"k={k} 越界(须 1<=k<=rows={rows})")
    if nprobes is not None:
        parts = index_partitions(lance_uri)
        if parts is not None and int(nprobes) > int(parts):
            raise ValueError(f"nprobes={nprobes} 不得超过索引分区数 {parts}")


def topk_search(lance_uri: str, column: str, query: Sequence[float], k: int, *,
                nprobes: int | None = None, extra_columns: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Top-K 向量检索:返回 k 行(含 _distance + 指定列)。有索引=ANN,无索引=暴力精确。"""
    import lance
    import numpy as np
    ds = lance.dataset(lance_uri)
    q = np.asarray(query, dtype=np.float32)
    nearest: dict[str, Any] = {"column": column, "q": q, "k": int(k)}
    if nprobes:
        nearest["nprobes"] = int(nprobes)
    cols = list(extra_columns) if extra_columns else None
    tbl = ds.scanner(nearest=nearest, columns=cols).to_table().to_pylist()
    return tbl


def verify_index_and_search(lance_uri: str, column: str, query: Sequence[float], k: int,
                            *, nprobes: int | None = None) -> dict[str, Any]:
    """Golden 用:验(1)索引重开、(2)Top-K 数量==k、(3)结果可回读(含 _distance)。纯观测,返回证据。"""
    obs: dict[str, Any] = {}
    try:
        obs["index_reopenable"] = has_vector_index(lance_uri)
        obs["index_names"] = index_names(lance_uri)
        rows = topk_search(lance_uri, column, query, k, nprobes=nprobes, extra_columns=None)
        obs["topk_count"] = len(rows)
        obs["topk_count_ok"] = len(rows) == int(k)
        obs["has_distance"] = bool(rows) and "_distance" in rows[0]
        obs["readback_ok"] = bool(rows) and all("_distance" in r for r in rows)
    except Exception as e:  # noqa: BLE001 — 验证失败如实记,不静默
        obs["error"] = f"{type(e).__name__}: {e}"
        obs.setdefault("index_reopenable", False)
    return obs
