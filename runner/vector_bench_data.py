"""向量检索验收的数据准备：Cohere v3 分片 → 选取计划 → Lance 库表 + 查询集 + 过滤用索引。

不计入被测指标。正式环境须用 V0（原生）构建的 Python 环境执行，保证三个版本读同一份数据与标量索引。

选取规则（docs/ops/EXTENDED_PIPELINES.md §2.1）：
- prefix（正式）：按语言顺序整语言纳入、文件名顺序、行顺序，取前 N+Q 行；
- stratified（Pilot / 冒烟）：按数据卡段落数占比给每种语言配额，各取其前若干行，共 N+Q 行。
随后在这 N+Q 行内按语言分层、固定种子抽 Q 条作查询，其余 N 条入库（row_id 按选取顺序 0…N−1）。
查询与库内语言分布一致且不在库内。

空间属性：数据集无坐标，按 row_id 的计数器哈希确定性生成（与分批方式无关），多中心聚集分布。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

# 数据卡语言表（段落数降序）前 27 种：正式 2 亿的选取范围（2026-11-10 核对）
COHERE_V3_LANG_COUNTS: dict[str, int] = {
    "en": 41488110, "de": 20772081, "fr": 17813768, "ru": 13734543, "es": 12905284, "it": 10462162,
    "ceb": 9818657, "uk": 6901192, "ja": 6626537, "nl": 6101353, "pl": 5973650, "pt": 5637930,
    "sv": 4911480, "ca": 4156889, "ar": 3691451, "cs": 3118524, "he": 2948882, "hu": 2924609,
    "vi": 2835049, "zh": 2775260, "fi": 2427097, "id": 2358335, "no": 2211270, "sr": 2154631,
    "fa": 2073154, "tr": 1775036, "ro": 1770527,
}
VECTOR_DIM = 1024
GEO_FIELD_METADATA = {b"ARROW:extension:name": b"geoarrow.point", b"ARROW:extension:metadata": b"{}"}


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 选取计划
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Segment:
    lang: str
    file: str      # 相对 source_dir
    start: int     # 文件内起始行
    count: int


def scan_source(source_dir: Path, langs: Iterable[str]) -> dict[str, list[tuple[str, int]]]:
    """各语言的分片（按文件名排序）及行数，只读 parquet 元数据。"""
    import pyarrow.parquet as pq

    out: dict[str, list[tuple[str, int]]] = {}
    for lang in langs:
        files = sorted((source_dir / lang).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"{source_dir / lang} 下没有 parquet 分片")
        out[lang] = [(str(f.relative_to(source_dir)), pq.ParquetFile(f).metadata.num_rows) for f in files]
    return out


def _take_prefix(files: list[tuple[str, int]], lang: str, n: int) -> list[Segment]:
    segs, left = [], n
    for f, rows in files:
        if left <= 0:
            break
        c = min(rows, left)
        segs.append(Segment(lang, f, 0, c))
        left -= c
    if left > 0:
        raise ValueError(f"语言 {lang} 本地只有 {n - left} 行，需要 {n}")
    return segs


def selection_plan(available: dict[str, list[tuple[str, int]]], langs: list[str], total: int,
                   mode: str) -> list[Segment]:
    """取 total（= N+Q）行的分段计划。"""
    if mode == "prefix":
        segs, left = [], total
        for lang in langs:
            have = sum(r for _, r in available[lang])
            take = min(have, left)
            segs += _take_prefix(available[lang], lang, take)
            left -= take
            if left == 0:
                return segs
        raise ValueError(f"所列语言共 {total - left} 行，不足 {total}")
    if mode == "stratified":
        weights = np.array([COHERE_V3_LANG_COUNTS.get(l) or sum(r for _, r in available[l]) for l in langs],
                           dtype=np.float64)
        quota = np.floor(total * weights / weights.sum()).astype(np.int64)
        for i in np.argsort(-(total * weights / weights.sum() - quota))[: total - quota.sum()]:
            quota[i] += 1
        segs = []
        for lang, q in zip(langs, quota):
            segs += _take_prefix(available[lang], lang, int(q))
        return segs
    raise ValueError(f"未知选取模式 {mode!r}")


def query_positions(segs: list[Segment], n_queries: int, seed: int) -> np.ndarray:
    """在选取序列内按语言分层抽 n_queries 个位置（升序），其余为库内行。"""
    total = sum(s.count for s in segs)
    lang_ranges: dict[str, list[tuple[int, int]]] = {}
    pos = 0
    for s in segs:
        lang_ranges.setdefault(s.lang, []).append((pos, pos + s.count))
        pos += s.count
    sizes = {l: sum(b - a for a, b in r) for l, r in lang_ranges.items()}
    langs = list(lang_ranges)
    exact = np.array([n_queries * sizes[l] / total for l in langs])
    quota = np.floor(exact).astype(np.int64)
    for i in np.argsort(-(exact - quota))[: n_queries - quota.sum()]:
        quota[i] += 1
    rng = np.random.default_rng(seed)
    picked = []
    for lang, q in zip(langs, quota):
        idx = np.concatenate([np.arange(a, b) for a, b in lang_ranges[lang]])
        picked.append(rng.choice(idx, size=int(q), replace=False))
    return np.sort(np.concatenate(picked)) if picked else np.zeros(0, dtype=np.int64)


def sweep_order(langs: list[str], seed: int) -> np.ndarray:
    """查询集的分层扫描顺序：各语言内按固定种子打乱，再按"实际占比最落后于目标占比"交错，
    使任意前缀（nprobes 扫描子集）的语言分布都接近全集。"""
    rng = np.random.default_rng(seed + 1)
    pools: dict[str, list[int]] = {}
    for i, l in enumerate(langs):
        pools.setdefault(l, []).append(i)
    for l in pools:
        rng.shuffle(pools[l])
    share = {l: len(v) / len(langs) for l, v in pools.items()}
    taken = {l: 0 for l in pools}
    order: list[int] = []
    for i in range(len(langs)):
        l = max((l for l in pools if taken[l] < len(pools[l])), key=lambda l: (share[l] * (i + 1) - taken[l], l))
        order.append(pools[l][taken[l]])
        taken[l] += 1
    return np.asarray(order, dtype=np.int64)


# ---------------------------------------------------------------------------
# 空间属性：row_id → 点（确定性，与分批无关）
# ---------------------------------------------------------------------------

_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = (x + np.uint64(0x9E3779B97F4A7C15)) & _M64
        z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _M64
        z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _M64
        return z ^ (z >> np.uint64(31))


def _unit(h: np.ndarray) -> np.ndarray:
    return (h >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def geo_centers(geo_cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(geo_cfg["seed"]))
    k = int(geo_cfg["centers"])
    cx = rng.uniform(*geo_cfg["lon_range"], size=k)
    cy = rng.uniform(*geo_cfg["lat_range"], size=k)
    sigma = rng.uniform(*geo_cfg["sigma_range_deg"], size=k)
    w = 1.0 / np.arange(1, k + 1) ** float(geo_cfg["zipf_s"])
    return {"x": cx, "y": cy, "sigma": sigma, "weight": w / w.sum()}


def geo_points(row_ids: np.ndarray, geo_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    c = geo_centers(geo_cfg)
    seed = np.uint64(int(geo_cfg["seed"]) & 0xFFFFFFFF)
    h1 = _splitmix64(row_ids.astype(np.uint64) ^ (seed << np.uint64(32)))
    h2, h3 = _splitmix64(h1), _splitmix64(_splitmix64(h1))
    idx = np.minimum(np.searchsorted(np.cumsum(c["weight"]), _unit(h1), side="right"), len(c["x"]) - 1)
    r = np.sqrt(-2.0 * np.log1p(-_unit(h2)))
    theta = 2.0 * math.pi * _unit(h3)
    x = np.clip(c["x"][idx] + r * np.cos(theta) * c["sigma"][idx], -180.0, 180.0)
    y = np.clip(c["y"][idx] + r * np.sin(theta) * c["sigma"][idx], -90.0, 90.0)
    return x, y


# ---------------------------------------------------------------------------
# 写 Lance
# ---------------------------------------------------------------------------

def table_schema():
    import pyarrow as pa

    return pa.schema([
        pa.field("row_id", pa.int64()),
        pa.field("doc_id", pa.string()),
        pa.field("lang", pa.string()),
        pa.field("article_id", pa.int64()),
        pa.field("para_idx", pa.int32()),
        pa.field("vector", pa.list_(pa.float32(), VECTOR_DIM)),
        pa.field("geometry", pa.struct([("x", pa.float64()), ("y", pa.float64())]), metadata=GEO_FIELD_METADATA),
    ])


def _iter_selected(source_dir: Path, segs: list[Segment], batch_rows: int = 65536) -> Iterator[tuple[str, Any]]:
    """按计划顺序产出 (lang, pyarrow Table[_id, emb])。"""
    import pyarrow.parquet as pq

    for s in segs:
        pf = pq.ParquetFile(source_dir / s.file)
        pos, left = 0, s.count
        for b in pf.iter_batches(batch_size=batch_rows, columns=["_id", "emb"]):
            if left <= 0:
                break
            lo = max(s.start - pos, 0)
            hi = min(b.num_rows, s.start + s.count - pos)
            pos += b.num_rows
            if hi <= lo:
                continue
            piece = b.slice(lo, hi - lo)
            left -= piece.num_rows
            yield s.lang, piece


def _to_columns(lang: str, piece: Any) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.compute as pc

    emb = piece.column("emb")
    lengths = pc.list_value_length(emb)
    if pc.min(lengths).as_py() != VECTOR_DIM or pc.max(lengths).as_py() != VECTOR_DIM:
        raise ValueError(f"{lang}: emb 维度不是 {VECTOR_DIM}")
    values = pc.cast(emb.flatten(), pa.float32())
    vec = pa.FixedSizeListArray.from_arrays(values, VECTOR_DIM)
    ids = piece.column("_id")   # 形如 20231101.ab_807_0：<日期>.<语言>_<文章号>_<段落序号>
    parts = pc.extract_regex(ids, r"_(?P<a>\d+)_(?P<p>\d+)$")
    if parts.null_count:
        raise ValueError(f"{lang}: 有 _id 不符合 <语言>_<文章号>_<段落序号> 格式")
    article = pc.cast(pc.struct_field(parts, "a"), pa.int64())
    para = pc.cast(pc.struct_field(parts, "p"), pa.int32())
    return {"doc_id": ids, "lang": pa.array([lang] * piece.num_rows, pa.string()), "article_id": article,
            "para_idx": para, "vector": vec}


def write_dataset(source_dir: Path, segs: list[Segment], q_pos: np.ndarray, out_dir: Path,
                  geo_cfg: dict[str, Any], *, rows_per_file: int, data_storage_version: str) -> dict[str, Any]:
    """写库表 dataset.lance 与查询集 queries.npy / queries.json，返回计数。"""
    import lance
    import pyarrow as pa

    schema = table_schema()
    q_set = q_pos
    q_vecs: list[np.ndarray] = []
    q_meta: list[dict[str, Any]] = []
    counter = {"base": 0, "pos": 0}

    def batches() -> Iterator[Any]:
        for lang, piece in _iter_selected(source_dir, segs):
            cols = _to_columns(lang, piece)
            n = piece.num_rows
            gpos = np.arange(counter["pos"], counter["pos"] + n)
            counter["pos"] += n
            is_q = np.isin(gpos, q_set, assume_unique=True)
            if is_q.any():
                qi = np.nonzero(is_q)[0]
                q_vecs.append(np.asarray(cols["vector"].take(pa.array(qi)).flatten()).reshape(-1, VECTOR_DIM))
                for i in qi:
                    q_meta.append({"doc_id": cols["doc_id"][i].as_py(), "lang": lang, "selection_pos": int(gpos[i])})
            keep = np.nonzero(~is_q)[0]
            if keep.size == 0:
                continue
            take = pa.array(keep)
            row_id = np.arange(counter["base"], counter["base"] + keep.size, dtype=np.int64)
            counter["base"] += keep.size
            x, y = geo_points(row_id, geo_cfg)
            geom = pa.StructArray.from_arrays([pa.array(x), pa.array(y)], names=["x", "y"])
            yield pa.RecordBatch.from_arrays(
                [pa.array(row_id), cols["doc_id"].take(take), cols["lang"].take(take), cols["article_id"].take(take),
                 cols["para_idx"].take(take), cols["vector"].take(take), geom], schema=schema)

    reader = pa.RecordBatchReader.from_batches(schema, batches())
    lance.write_dataset(reader, str(out_dir / "dataset.lance"), mode="create",
                        max_rows_per_file=rows_per_file, data_storage_version=data_storage_version)
    queries = np.concatenate(q_vecs) if q_vecs else np.zeros((0, VECTOR_DIM), np.float32)
    np.save(out_dir / "queries.npy", queries.astype(np.float32))
    (out_dir / "queries.json").write_text(json.dumps(q_meta, ensure_ascii=False, indent=0) + "\n")
    return {"base_rows": counter["base"], "queries": len(q_meta)}


def write_sweep_order(out_dir: Path, seed: int) -> np.ndarray:
    meta = json.loads((out_dir / "queries.json").read_text())
    order = sweep_order([m["lang"] for m in meta], seed)
    np.save(out_dir / "queries_sweep_order.npy", order)
    return order


def data_fingerprint(dataset_uri: str) -> dict[str, Any]:
    """库表基础数据片段的指纹：片段 ID、行数、删除文件、数据文件路径 / 大小 / sha256，以及表结构。

    建索引只新增版本与索引文件、不改数据文件，因此正常的索引变化不影响该指纹；数据文件被替换、
    片段增删或出现删除文件都会改变它。
    """
    import lance

    ds = lance.dataset(dataset_uri)
    data_dir = Path(dataset_uri) / "data"
    frags = []
    for f in sorted(ds.get_fragments(), key=lambda f: f.fragment_id):
        m = f.metadata
        files = []
        for df in m.files:
            p = data_dir / df.path
            files.append({"path": df.path, "size": p.stat().st_size, "sha256": sha256_file(p)})
        frags.append({"id": m.id, "physical_rows": m.physical_rows,
                      "deletion_file": None if m.deletion_file is None else str(m.deletion_file), "files": files})
    return {"rows": ds.count_rows(), "schema": [f"{fld.name}:{fld.type}" for fld in ds.schema], "fragments": frags}


def data_fingerprint_violations(dataset_uri: str, frozen: dict[str, Any] | None) -> list[str]:
    if not frozen:
        return ["数据清单缺 data_fingerprint（须用当前版本的 prepare 重新准备数据）"]
    cur = data_fingerprint(dataset_uri)
    v = []
    if cur["rows"] != frozen["rows"] or cur["schema"] != frozen["schema"]:
        v.append(f"库表行数或结构与冻结时不同（{cur['rows']} vs {frozen['rows']}）")
    if any(f["deletion_file"] for f in cur["fragments"]):
        v.append("库表出现删除文件")
    a = {f["id"]: f for f in cur["fragments"]}
    b = {f["id"]: f for f in frozen["fragments"]}
    if set(a) != set(b):
        v.append(f"数据片段集合与冻结时不同（多 {sorted(set(a) - set(b))}，少 {sorted(set(b) - set(a))}）")
    for i in sorted(set(a) & set(b)):
        if a[i] != b[i]:
            v.append(f"数据片段 {i} 的文件或行数与冻结时不同")
    return v


def build_filter_indexes(dataset_uri: str) -> list[dict[str, Any]]:
    """过滤用标量与空间索引（数据准备的一部分，不计入被测指标）。"""
    import lance

    ds = lance.dataset(dataset_uri)
    out = []
    for col, kind in (("lang", "BITMAP"), ("article_id", "BTREE"), ("geometry", "RTREE")):
        t0 = time.perf_counter()
        ds.create_scalar_index(col, kind, replace=True)
        out.append({"column": col, "type": kind, "build_s": round(time.perf_counter() - t0, 3)})
    return out


def prepare(source_dir: Path, out_dir: Path, *, langs: list[str], base_rows: int, n_queries: int,
            mode: str, seed: int, geo_cfg: dict[str, Any], rows_per_file: int,
            data_storage_version: str, hash_sources: bool = True) -> dict[str, Any]:
    import lance

    out_dir.mkdir(parents=True, exist_ok=False)
    available = scan_source(source_dir, langs)
    segs = selection_plan(available, langs, base_rows + n_queries, mode)
    q_pos = query_positions(segs, n_queries, seed)
    counts = write_dataset(source_dir, segs, q_pos, out_dir, geo_cfg, rows_per_file=rows_per_file,
                           data_storage_version=data_storage_version)
    write_sweep_order(out_dir, seed)
    indexes = build_filter_indexes(str(out_dir / "dataset.lance"))
    used_files = sorted({s.file for s in segs})
    manifest = {
        "dataset": "CohereLabs/wikipedia-2023-11-embed-multilingual-v3",
        "selection": {"mode": mode, "langs": langs, "base_rows": base_rows, "queries": n_queries, "seed": seed,
                      "segments": [s.__dict__ for s in segs]},
        "counts": counts,
        "geo": geo_cfg,
        "rows_per_file": rows_per_file,
        "data_storage_version": data_storage_version,
        "filter_indexes": indexes,
        "lance_version_used": lance.__version__,
        "source_sha256": {f: sha256_file(source_dir / f) for f in used_files} if hash_sources else None,
        "queries_sha256": sha256_file(out_dir / "queries.npy"),
        "queries_sweep_order_sha256": sha256_file(out_dir / "queries_sweep_order.npy"),
        "data_fingerprint": data_fingerprint(str(out_dir / "dataset.lance")),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if counts["base_rows"] != base_rows or counts["queries"] != n_queries:
        raise RuntimeError(f"写出行数与计划不符：{counts}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest
