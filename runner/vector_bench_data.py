"""准备 Cohere v3 的 Lance 库表、查询集和过滤索引。

固定输入任务用行号对照表确定分片、分层配额和行序。直接读 Parquet 时从分片取 `_id` 和
`emb`。复用 fbin 时从连续的向量文件读 `emb`，从同序的附带文件读 `_id`。抽取查询使用
同一个随机种子，查询行从库表排除。用于空间过滤的坐标由行号确定性生成。
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

# 未指定行号对照表时使用数据卡的语种权重。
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
                   mode: str, weights: str = "data_card") -> list[Segment]:
    """取 total（= N+Q）行的分段计划。

    weights（stratified）：data_card = 数据卡段落数占比；available = 本数据源实际可取的行数占比
    （fbin 只含按路径排序的前 2 亿行，部分语种不全或缺失，须按实际占比分层）。
    """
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
        if weights not in ("data_card", "available"):
            raise ValueError(f"未知分层权重 {weights!r}")
        w = np.array([(COHERE_V3_LANG_COUNTS.get(l) if weights == "data_card" else None)
                      or sum(r for _, r in available[l]) for l in langs], dtype=np.float64)
        weights = w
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


# ---------------------------------------------------------------------------
# fbin 数据源
# ---------------------------------------------------------------------------

FBIN_HEADER = struct.Struct("<II")
IDS_MANIFEST = "ids_manifest.json"     # scripts/data/fetch_cohere_v3_ids.py 写出


def fbin_header(path: Path) -> tuple[int, int]:
    """(rows, dim)，并核对文件大小 = 8 + rows × dim × 4。"""
    with open(path, "rb") as f:
        rows, dim = FBIN_HEADER.unpack(f.read(FBIN_HEADER.size))
    expected = FBIN_HEADER.size + rows * dim * 4
    if path.stat().st_size != expected:
        raise ValueError(f"{path} 大小 {path.stat().st_size} 与文件头 {rows}×{dim} 不符（应为 {expected}）")
    return rows, dim


def load_fbin_rowmap(path: Path) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if sum(r for _, r in doc["files"]) < doc["base_rows"] + doc["query_rows"]:
        raise ValueError(f"{path}: 对照表行数不足 base+query")
    return doc


def scan_fbin(rowmap: dict[str, Any], fbin_rows: int) -> tuple[dict[str, list[tuple[str, int]]], dict[str, int]]:
    """fbin（base 后接 query，共 fbin_rows 行）内各语言的分片及可取行数（按 fbin 顺序），以及每个分片首行的行号。"""
    available: dict[str, list[tuple[str, int]]] = {}
    offsets: dict[str, int] = {}
    start = 0
    for file, rows in rowmap["files"]:
        if start >= fbin_rows:
            break
        take = min(rows, fbin_rows - start)
        offsets[file] = start
        available.setdefault(file.split("/")[0], []).append((file, take))
        start += rows
    if start < fbin_rows:
        raise ValueError(f"对照表只覆盖 {start} 行，fbin 有 {fbin_rows} 行")
    return available, offsets


def mapped_selection(available: dict[str, list[tuple[str, int]]], langs: list[str] | None,
                     total: int, mode: str) -> tuple[list[str], list[Segment]]:
    selected_langs = list(available) if langs is None else langs
    missing = [lang for lang in selected_langs if lang not in available]
    if missing:
        raise ValueError(f"Cohere 数据源缺少语言：{missing}")
    return selected_langs, selection_plan(available, selected_langs, total, mode, weights="available")


def mapped_parquet_selection(rowmap: dict[str, Any], langs: list[str] | None,
                            total: int, mode: str) -> tuple[list[str], list[Segment]]:
    available, _ = scan_fbin(rowmap, rowmap["base_rows"] + rowmap["query_rows"])
    return mapped_selection(available, langs, total, mode)


def _id_lang(doc_id: str) -> str:
    """20231101.be-x-old_807_0 → be-x-old。"""
    return doc_id.split(".", 1)[1].rsplit("_", 2)[0]


class FbinRows:
    """base.fbin 后接 query.fbin（可无）的只读行序列：按全局行号取 [g0, g0 + n) 行向量。"""

    def __init__(self, base: Path, query: Path | None = None):
        rows, dim = fbin_header(base)
        if dim != VECTOR_DIM:
            raise ValueError(f"{base} 维度 {dim}，应为 {VECTOR_DIM}")
        self.parts = [(0, rows, np.memmap(base, dtype="<f4", mode="r", offset=FBIN_HEADER.size, shape=(rows, dim)))]
        if query is not None:
            q_rows, q_dim = fbin_header(query)
            if q_dim != dim:
                raise ValueError(f"{query} 维度 {q_dim} 与 {base} 的 {dim} 不同")
            self.parts.append((rows, q_rows, np.memmap(query, dtype="<f4", mode="r", offset=FBIN_HEADER.size,
                                                       shape=(q_rows, dim))))
        self.rows = sum(n for _, n, _ in self.parts)

    def read(self, g0: int, n: int) -> np.ndarray:
        if g0 < 0 or g0 + n > self.rows:
            raise ValueError(f"行 [{g0}, {g0 + n}) 超出 fbin 行数 {self.rows}")
        out = []
        for start, rows, mm in self.parts:
            lo, hi = max(g0, start), min(g0 + n, start + rows)
            if lo < hi:
                out.append(np.asarray(mm[lo - start:hi - start], dtype=np.float32))
        return np.ascontiguousarray(np.concatenate(out) if len(out) > 1 else out[0])


def check_fbin_ids(ids_dir: Path, rowmap: dict[str, Any], segs: list[Segment]) -> None:
    """写表前核对 _id 附带文件：存在；行数等于对照表；每段首尾两行 _id 的语种等于对照表给出的语种。"""
    import pyarrow.parquet as pq

    expected_rows = dict((f, r) for f, r in rowmap["files"])
    for s in segs:
        ids_file = ids_dir / s.file
        if not ids_file.is_file():
            raise FileNotFoundError(f"缺 _id 附带文件 {ids_file}（scripts/data/fetch_cohere_v3_ids.py）")
        if pq.ParquetFile(ids_file).metadata.num_rows != expected_rows[s.file]:
            raise ValueError(f"{ids_file} 行数与对照表 {expected_rows[s.file]} 不符")
        ids = pq.read_table(ids_file, columns=["_id"]).column("_id")
        for edge in (s.start, s.start + s.count - 1):
            if _id_lang(ids[edge].as_py()) != s.lang:
                raise ValueError(f"{s.file} 第 {edge} 行 _id {ids[edge].as_py()} 的语种不是 {s.lang}：附带文件与 fbin 不对齐")


def _iter_selected_fbin(vectors: FbinRows, ids_dir: Path, offsets: dict[str, int],
                        segs: list[Segment], batch_rows: int = 65536) -> Iterator[tuple[str, Any]]:
    """按计划顺序产出 (lang, RecordBatch[_id, emb])：向量按全局行号读 fbin，_id 读同序附带文件（先经 check_fbin_ids）。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    for s in segs:
        ids = pq.read_table(ids_dir / s.file, columns=["_id"]).column("_id").combine_chunks()
        g0 = offsets[s.file] + s.start
        for off in range(0, s.count, batch_rows):
            n = min(batch_rows, s.count - off)
            vec = vectors.read(g0 + off, n)
            emb = pa.FixedSizeListArray.from_arrays(pa.array(vec.reshape(-1)), VECTOR_DIM)
            yield s.lang, pa.RecordBatch.from_arrays([ids.slice(s.start + off, n), emb], names=["_id", "emb"])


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
                  geo_cfg: dict[str, Any], *, rows_per_file: int, data_storage_version: str,
                  pieces: Iterable[tuple[str, Any]] | None = None) -> dict[str, Any]:
    """写库表 dataset.lance 与查询集 queries.npy / queries.json，返回计数。"""
    import lance
    import pyarrow as pa

    schema = table_schema()
    q_set = q_pos
    q_vecs: list[np.ndarray] = []
    q_meta: list[dict[str, Any]] = []
    counter = {"base": 0, "pos": 0}

    def batches() -> Iterator[Any]:
        for lang, piece in (pieces if pieces is not None else _iter_selected(source_dir, segs)):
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


def _fbin_source(source_dir: Path, source: dict[str, Any]) -> dict[str, Any]:
    """解析并核对 fbin 数据源：对照表、base / query fbin 文件头与大小、下载状态与 _id 附带文件的版本。"""
    rowmap_path = Path(source["rowmap"])
    rowmap = load_fbin_rowmap(rowmap_path)
    base = source_dir / source.get("base", "base.fbin")
    rows, dim = fbin_header(base)
    if (rows, dim) != (rowmap["base_rows"], rowmap["dimension"]):
        raise ValueError(f"{base} 文件头 {rows}×{dim} 与对照表 {rowmap['base_rows']}×{rowmap['dimension']} 不符")
    query = source_dir / source.get("query", "query.fbin")
    if query.is_file():
        q_rows, q_dim = fbin_header(query)
        if (q_rows, q_dim) != (rowmap["query_rows"], rowmap["dimension"]):
            raise ValueError(f"{query} 文件头 {q_rows}×{q_dim} 与对照表 {rowmap['query_rows']}×{rowmap['dimension']} 不符")
    else:
        query = None
    vectors = FbinRows(base, query)
    ids_dir = source_dir / source.get("ids_dir", "ids")
    ids_manifest_path = ids_dir / IDS_MANIFEST
    ids_manifest = None
    if ids_manifest_path.is_file():
        ids_manifest = json.loads(ids_manifest_path.read_text(encoding="utf-8"))
        if (ids_manifest.get("repo"), ids_manifest.get("revision")) != (rowmap["repo"], rowmap["revision"]):
            raise ValueError(f"_id 附带文件的来源 {ids_manifest.get('repo')}@{ids_manifest.get('revision')} 与对照表不同")
    state_path = source_dir / source.get("download_state", "download_state.json")
    state_revision = None
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state_revision = state.get("revision")
        if state_revision != rowmap["revision"] or state.get("repo") != rowmap["repo"]:
            raise ValueError(f"下载状态的仓库 / 版本 {state.get('repo')}@{state_revision} 与对照表不同")
        listed = state.get("files") or []
        mapped = [f for f, _ in rowmap["files"]]
        n = min(len(listed), len(mapped))
        if listed[:n] != mapped[:n]:
            raise ValueError("下载状态中的分片顺序与对照表不同")
    elif source.get("require_download_state", True):
        raise FileNotFoundError(f"缺下载状态 {state_path}（核对 fbin 的来源版本与分片顺序）")
    available, offsets = scan_fbin(rowmap, vectors.rows)
    return {"rowmap": rowmap, "rowmap_path": rowmap_path, "base": base, "query": query, "vectors": vectors,
            "rows": vectors.rows, "dim": dim, "ids_dir": ids_dir, "ids_manifest": ids_manifest,
            "available": available, "offsets": offsets, "download_state_revision": state_revision}


def prepare(source_dir: Path, out_dir: Path, *, langs: list[str] | None, base_rows: int, n_queries: int,
            mode: str, seed: int, geo_cfg: dict[str, Any], rows_per_file: int,
            data_storage_version: str, hash_sources: bool = True,
            source: dict[str, Any] | None = None) -> dict[str, Any]:
    import lance

    out_dir.mkdir(parents=True, exist_ok=False)
    source = source or {}
    kind = source.get("kind", "parquet")
    fb = None
    rowmap = None
    if kind == "fbin":
        fb = _fbin_source(source_dir, source)
        langs, segs = mapped_selection(fb["available"], langs, base_rows + n_queries, mode)
        check_fbin_ids(fb["ids_dir"], fb["rowmap"], segs)
        pieces = _iter_selected_fbin(fb["vectors"], fb["ids_dir"], fb["offsets"], segs)
    elif kind == "parquet" and source.get("rowmap"):
        import pyarrow.parquet as pq

        rowmap = load_fbin_rowmap(Path(source["rowmap"]))
        langs, segs = mapped_parquet_selection(rowmap, langs, base_rows + n_queries, mode)
        expected_rows = dict(rowmap["files"])
        for seg in segs:
            rows = pq.ParquetFile(source_dir / seg.file).metadata.num_rows
            if rows != expected_rows[seg.file]:
                raise ValueError(f"{seg.file} 有 {rows} 行，行号对照表要求 {expected_rows[seg.file]} 行")
        pieces = None
    elif kind == "parquet":
        langs = langs or list(COHERE_V3_LANG_COUNTS)
        available = scan_source(source_dir, langs)
        segs = selection_plan(available, langs, base_rows + n_queries, mode)
        pieces = None
    else:
        raise ValueError(f"未知数据源 {kind!r}")
    q_pos = query_positions(segs, n_queries, seed)
    counts = write_dataset(source_dir, segs, q_pos, out_dir, geo_cfg, rows_per_file=rows_per_file,
                           data_storage_version=data_storage_version, pieces=pieces)
    write_sweep_order(out_dir, seed)
    indexes = build_filter_indexes(str(out_dir / "dataset.lance"))
    used_files = sorted({s.file for s in segs})
    if fb is None:
        source_record = {"kind": "parquet",
                         "source_sha256": {f: sha256_file(source_dir / f) for f in used_files} if hash_sources else None}
        if rowmap is not None:
            source_record.update(repo=rowmap["repo"], revision=rowmap["revision"],
                                 rowmap_sha256=sha256_file(Path(source["rowmap"])))
    else:
        source_record = {
            "kind": "fbin", "repo": fb["rowmap"]["repo"], "revision": fb["rowmap"]["revision"],
            "download_state_revision": fb["download_state_revision"],
            "rowmap": str(fb["rowmap_path"]), "rowmap_sha256": sha256_file(fb["rowmap_path"]),
            "base_fbin": {"rows": fb["vectors"].parts[0][1], "dim": fb["dim"], "bytes": fb["base"].stat().st_size,
                          "sha256": sha256_file(fb["base"]) if hash_sources else None},
            "query_fbin": None if fb["query"] is None else {
                "rows": fb["vectors"].parts[1][1], "bytes": fb["query"].stat().st_size,
                "sha256": sha256_file(fb["query"]) if hash_sources else None},
            "ids_manifest_present": fb["ids_manifest"] is not None,
            "ids_sha256": {f: sha256_file(fb["ids_dir"] / f) for f in used_files} if hash_sources else None}
    manifest = {
        "dataset": "CohereLabs/wikipedia-2023-11-embed-multilingual-v3",
        "source": source_record,
        "selection": {"mode": mode, "langs": langs, "base_rows": base_rows, "queries": n_queries, "seed": seed,
                      "segments": [s.__dict__ for s in segs]},
        "counts": counts,
        "geo": geo_cfg,
        "rows_per_file": rows_per_file,
        "data_storage_version": data_storage_version,
        "filter_indexes": indexes,
        "lance_version_used": lance.__version__,
        "queries_sha256": sha256_file(out_dir / "queries.npy"),
        "queries_sweep_order_sha256": sha256_file(out_dir / "queries_sweep_order.npy"),
        "data_fingerprint": data_fingerprint(str(out_dir / "dataset.lance")),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if counts["base_rows"] != base_rows or counts["queries"] != n_queries:
        raise RuntimeError(f"写出行数与计划不符：{counts}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest
