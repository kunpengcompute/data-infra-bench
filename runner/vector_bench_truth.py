"""向量检索验收的过滤条件与精确真值。

过滤条件只有一份结构化描述（spec），Lance 的 filter 字符串与 numpy 精确掩码都由它生成：
  lang_in  : [语言...]           → lang IN (...)
  article_lt : int               → article_id < A（文章号，真实属性，粒度细，用于凑低选择率）
  rect     : [xmin, ymin, xmax, ymax]（6 位小数）
                                 → st_intersects(geometry, POLYGON(...))，点在闭矩形内
各场景按目标选择率在真实数据上算定条件并冻结，记录实际选择率。

真值：L2 精确暴力检索。按块扫描库向量，float32 粗筛后用 float64 精算，同距离按 (distance, row_id)
排序；每个条件在其过滤后的子集上单独计算。不受资源档位限制。

粗筛只丢弃可证明不可能进入前 k 的行（含同距离）：float32 算出的 d32 = ‖x‖² − 2x·q + ‖q‖² 与精确值之差
不超过 err = 2·γ·(‖x‖² + 2‖x‖‖q‖ + ‖q‖²)，γ = (d+2)·u/(1−(d+2)·u)，u = 2⁻²⁴（点积与平方和的标准
舍入误差界，再乘 2 倍余量）。一行可被丢弃，当且仅当 d32 > 当前精确第 k 名距离 + err，或本块中至少已有
k 行的 d32 ≤ v 且该行 d32 > v + 2·err（此时其精确距离严格大于这 k 行）。不设固定候选上限。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from runner.vector_bench_data import geo_centers, sha256_file

_U32 = 2.0 ** -24


def float32_l2_error_bound(dim: int, xx_max: float, qq: np.ndarray) -> np.ndarray:
    """d32 与精确 L2² 之差的上界（每个查询一个值），见模块说明。"""
    n = dim + 2
    gamma = n * _U32 / (1 - n * _U32)
    return 2.0 * gamma * (xx_max + 2.0 * np.sqrt(xx_max * qq) + qq)


# ---------------------------------------------------------------------------
# 条件
# ---------------------------------------------------------------------------

def spec_sql(spec: dict[str, Any]) -> str | None:
    parts = []
    if spec.get("lang_in"):
        langs = spec["lang_in"]
        parts.append(f"lang = '{langs[0]}'" if len(langs) == 1 else
                     "lang IN (" + ", ".join(f"'{l}'" for l in langs) + ")")
    if spec.get("article_lt") is not None:
        parts.append(f"article_id < {int(spec['article_lt'])}")
    if spec.get("rect"):
        x0, y0, x1, y1 = spec["rect"]
        poly = f"POLYGON(({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))"
        parts.append(f"st_intersects(geometry, st_geomfromtext('{poly}'))")
    return " AND ".join(parts) if parts else None


def spec_mask(spec: dict[str, Any], attrs: dict[str, np.ndarray]) -> np.ndarray:
    m = np.ones(len(attrs["row_id"]), dtype=bool)
    if spec.get("lang_in"):
        codes = [attrs["lang_dict"].index(l) for l in spec["lang_in"] if l in attrs["lang_dict"]]
        m &= np.isin(attrs["lang_code"], codes)
    if spec.get("article_lt") is not None:
        m &= attrs["article_id"] < int(spec["article_lt"])
    if spec.get("rect"):
        x0, y0, x1, y1 = spec["rect"]
        m &= (attrs["x"] >= x0) & (attrs["x"] <= x1) & (attrs["y"] >= y0) & (attrs["y"] <= y1)
    return m


def row_satisfies(spec: dict[str, Any], lang: str, article_id: int, x: float, y: float) -> bool:
    """查询结果逐行核对过滤条件（与 spec_mask 同一语义）。"""
    if spec.get("lang_in") and lang not in spec["lang_in"]:
        return False
    if spec.get("article_lt") is not None and not article_id < int(spec["article_lt"]):
        return False
    if spec.get("rect"):
        x0, y0, x1, y1 = spec["rect"]
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return False
    return True


def load_attributes(dataset_uri: str) -> dict[str, Any]:
    import lance
    import pyarrow.compute as pc

    t = lance.dataset(dataset_uri).to_table(columns=["row_id", "lang", "article_id", "geometry"])
    row_id = t.column("row_id").to_numpy()
    if not np.array_equal(row_id, np.arange(len(row_id))):
        raise RuntimeError("row_id 须为按存储顺序的 0…N−1")
    lang = pc.dictionary_encode(t.column("lang")).combine_chunks()
    geom = t.column("geometry").combine_chunks()
    return {"row_id": row_id, "lang_dict": [str(v) for v in lang.dictionary.to_pylist()],
            "lang_code": lang.indices.to_numpy(), "article_id": t.column("article_id").to_numpy(),
            "x": geom.field("x").to_numpy(), "y": geom.field("y").to_numpy()}


def _scalar_spec(target: int, attrs: dict[str, Any], base: np.ndarray | None = None) -> dict[str, Any]:
    """标量条件：单语言（±25%）→ 语言组合（±10%）→ 单语言 + article_id 上界（按分位点取）。"""
    sel = np.ones(len(attrs["row_id"]), bool) if base is None else base
    counts = np.bincount(attrs["lang_code"][sel], minlength=len(attrs["lang_dict"]))
    order = np.argsort(-counts)
    langs = attrs["lang_dict"]
    best = min(order, key=lambda i: abs(counts[i] - target))
    if counts[best] > 0 and abs(counts[best] - target) <= 0.25 * target:
        return {"lang_in": [langs[best]]}
    acc, picked = 0, []
    for i in order:
        if acc + counts[i] <= 1.1 * target:
            acc += counts[i]
            picked.append(langs[i])
        if abs(acc - target) <= 0.1 * target:
            return {"lang_in": picked}
    bigger = [i for i in order if counts[i] >= target]
    li = bigger[-1] if bigger else order[0]
    art = np.sort(attrs["article_id"][sel & (attrs["lang_code"] == li)])
    a = int(art[min(target, len(art)) - 1]) + 1 if len(art) else 0
    return {"lang_in": [langs[li]], "article_lt": a}


def _rect_spec(target: int, attrs: dict[str, Any], geo_cfg: dict[str, Any],
               base: np.ndarray | None = None) -> dict[str, Any]:
    """以权重最大的中心为心、二分正方形半边长，使命中行数刚好不少于 target。"""
    c = geo_centers(geo_cfg)
    i = int(np.argmax(c["weight"]))
    cx, cy = float(c["x"][i]), float(c["y"][i])
    sel = np.ones(len(attrs["row_id"]), bool) if base is None else base
    x, y = attrs["x"][sel], attrs["y"][sel]

    def rect(h: float) -> list[float]:
        return [round(cx - h, 6), round(cy - h, 6), round(cx + h, 6), round(cy + h, 6)]

    def hits(h: float) -> int:
        x0, y0, x1, y1 = rect(h)
        return int(((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)).sum())

    lo, hi = 0.0, 360.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if hits(mid) >= target:
            hi = mid
        else:
            lo = mid
    return {"rect": rect(hi)}


def build_conditions(attrs: dict[str, Any], scenarios: list[str], selectivities: list[float],
                     geo_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    n = len(attrs["row_id"])
    conds: list[dict[str, Any]] = []
    for sc in scenarios:
        targets = [None] if sc == "vector" else selectivities
        for t in targets:
            if sc == "vector":
                spec: dict[str, Any] = {}
            elif sc == "vector_scalar":
                spec = _scalar_spec(max(1, round(t * n)), attrs)
            elif sc == "gis_vector":
                spec = _rect_spec(max(1, round(t * n)), attrs, geo_cfg)
            elif sc == "gis_vector_scalar":
                # 两者独立：标量取 √t，再对组合后的命中二分空间范围
                spec = _scalar_spec(max(1, round(math.sqrt(t) * n)), attrs)
                spec.update(_rect_spec(max(1, round(t * n)), attrs, geo_cfg, base=spec_mask(spec, attrs)))
            else:
                raise ValueError(f"未知场景 {sc!r}")
            rows = int(spec_mask(spec, attrs).sum())
            cid = sc if t is None else f"{sc}@{t:g}"
            conds.append({"id": cid, "scenario": sc, "target_selectivity": t, "spec": spec,
                          "filter": spec_sql(spec), "rows": rows, "selectivity": rows / n})
    return conds


# ---------------------------------------------------------------------------
# 真值
# ---------------------------------------------------------------------------

def _merge(ids: np.ndarray, dists: np.ndarray, new_ids: np.ndarray, new_d: np.ndarray, k: int):
    all_ids = np.concatenate([ids[ids >= 0], new_ids])
    all_d = np.concatenate([dists[ids >= 0], new_d])
    order = np.lexsort((all_ids, all_d))[:k]
    out_ids = np.full(k, -1, np.int64)
    out_d = np.full(k, np.inf)
    out_ids[: len(order)] = all_ids[order]
    out_d[: len(order)] = all_d[order]
    return out_ids, out_d


def exact_topk(dataset_uri: str, queries: np.ndarray, masks: dict[str, np.ndarray], k: int,
               block_rows: int = 65536) -> dict[str, dict[str, np.ndarray]]:
    import lance

    q = queries.astype(np.float32)
    q64 = q.astype(np.float64)
    qq = (q64 * q64).sum(axis=1)
    nq = len(q)
    state = {c: {"ids": np.full((nq, k), -1, np.int64), "d": np.full((nq, k), np.inf)} for c in masks}
    ds = lance.dataset(dataset_uri)
    for batch in ds.to_batches(columns=["row_id", "vector"], batch_size=block_rows):
        rid = batch.column(0).to_numpy()
        x = batch.column(1).flatten().to_numpy().reshape(-1, q.shape[1])
        xx = (x.astype(np.float64) ** 2).sum(axis=1)
        d32 = (x * x).sum(axis=1)[None, :] - 2.0 * (q @ x.T) + (q * q).sum(axis=1)[:, None]
        err = float32_l2_error_bound(q.shape[1], float(xx.max()), qq)        # 每个查询一个上界
        for c, mask in masks.items():
            m = mask[rid]
            if not m.any():
                continue
            cols = np.nonzero(m)[0]
            dm = d32[:, cols]
            st = state[c]
            hit = dm <= (st["d"][:, -1] + err)[:, None]      # 精确第 k 名未满时为 inf，全部保留
            for qi in np.nonzero(hit.any(axis=1))[0]:
                cand = np.nonzero(hit[qi])[0]
                if cand.size > k:
                    v = np.partition(dm[qi, cand], k - 1)[k - 1]
                    cand = cand[dm[qi, cand] <= v + 2.0 * err[qi]]
                xc = x[cols[cand]].astype(np.float64)
                d64 = ((xc - q64[qi]) ** 2).sum(axis=1)
                st["ids"][qi], st["d"][qi] = _merge(st["ids"][qi], st["d"][qi], rid[cols[cand]], d64, k)
    return state


def compute_truth(work_dir: Path, k_max: int, *, block_rows: int = 65536, repo_sha: str | None = None) -> dict:
    from runner.vector_bench_data import data_fingerprint_violations

    dataset_uri = str(work_dir / "dataset.lance")
    v = data_fingerprint_violations(dataset_uri, json.loads((work_dir / "manifest.json").read_text()).get("data_fingerprint"))
    if v:
        raise RuntimeError("库表与数据清单不符，不能计算真值：" + "；".join(v))
    conds = json.loads((work_dir / "conditions.json").read_text())["conditions"]
    attrs = load_attributes(dataset_uri)
    masks = {c["id"]: spec_mask(c["spec"], attrs) for c in conds}
    queries = np.load(work_dir / "queries.npy")
    t0 = time.perf_counter()
    state = exact_topk(dataset_uri, queries, masks, k_max, block_rows=block_rows)
    out_dir = work_dir / "truth"
    out_dir.mkdir(exist_ok=True)
    files = {}
    for c in conds:
        f = out_dir / f"{c['id']}.npz"
        np.savez(f, ids=state[c["id"]]["ids"], dists=state[c["id"]]["d"])
        files[c["id"]] = {"file": f.name, "sha256": sha256_file(f), "subset_rows": c["rows"]}
    meta = {"k_max": k_max, "prune": "float32 error bound, no candidate cap", "metric": "l2",
            "tie_break": "(distance, row_id)",
            "queries": len(queries), "elapsed_s": round(time.perf_counter() - t0, 2),
            "manifest_sha256": sha256_file(work_dir / "manifest.json"),
            "conditions_sha256": sha256_file(work_dir / "conditions.json"),
            "queries_sha256": sha256_file(work_dir / "queries.npy"), "repo_sha": repo_sha, "files": files}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    return meta


def recall_at_k(ann_ids: list[int], gt_ids: np.ndarray, k: int) -> float:
    """|ANN 前 k ∩ 真值前 k| / min(k, 子集行数)；子集不足 k 行时按子集行数计。"""
    gt = gt_ids[:k]
    gt = gt[gt >= 0]
    if gt.size == 0:
        return 1.0
    return len(set(ann_ids[:k]) & set(gt.tolist())) / gt.size
