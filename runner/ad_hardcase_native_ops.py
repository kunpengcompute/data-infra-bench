"""Daft-native replacements for the hardcase pipeline's Python UDF steps.

Every function here builds plans from existing Daft expressions / DataFrame operators only
(join, explode, groupby, when, string/binary/list functions, download).  The single exception is
the LiDAR binary decode in `lidar_support_native`, which Daft cannot express (Binary cannot be
cast to a float list); that UDF only decodes bytes and returns flat lists.

Native is the default for every step. VOLC_HC_NATIVE_OPS (comma list of NATIVE_OPS, "all" or "none")
selects a subset, e.g. "none" restores the original UDF paths for comparison. Semantics mirror the original Python implementations
line by line; see the comments next to each step.
"""
from __future__ import annotations

NATIVE_OPS = ("assoc", "health", "polygon", "lidar")
F_COLS = ("_f_exists", "_f_size", "_f_head")   # C-stage scratch columns kept only in work table c_joined


def resolve_native_ops(value: str | None) -> frozenset[str]:
    """None (variable unset) -> all native steps; "none" or "" -> original UDF paths."""
    if value is None:
        return frozenset(NATIVE_OPS)
    if value.strip().lower() == "none":
        return frozenset()
    items = {s.strip() for s in value.split(",") if s.strip()}
    if "all" in items:
        items = (items - {"all"}) | set(NATIVE_OPS)
    bad = items - set(NATIVE_OPS)
    if bad:
        raise ValueError(f"Invalid VOLC_HC_NATIVE_OPS entries {sorted(bad)}; expected subset of {NATIVE_OPS}, 'all' or 'none'")
    return frozenset(items)


# ---------------------------------------------------------------------------
# C: ad_index_lookup_join without _ad_relkey_udf / _ad_assemble_udf
# ---------------------------------------------------------------------------
def _json_str(e):
    """json.dumps(str, ensure_ascii=False) for the characters that can occur here; null -> null."""
    from daft import functions as F, lit
    s = (e.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
         .replace("\r", "\\r").replace("\t", "\\t"))
    return F.when(e.is_null(), lit("null")).otherwise(lit('"') + s + lit('"'))


def _json_bool(e):
    from daft import functions as F, lit
    return F.when(e, lit("true")).otherwise(lit("false"))


def _make_file_probe_udf():
    """Small batch UDF (design doc, stage D: file health checks that cannot be expressed natively):
    os.stat + the first 6 bytes per file.  Daft has no native existence / ranged-read primitive here
    (file_size raises on missing files, download reads whole files), and reading every sensor file in
    full would contradict stage A ("avoid loading media unnecessarily")."""
    import os

    import daft
    import pyarrow as pa
    from daft import DataType
    dtype = DataType.struct({"e": DataType.bool(), "n": DataType.int64(), "h": DataType.binary()})

    @daft.func.batch(return_dtype=dtype)
    def file_probe(path):
        es, ns, hs = [], [], []
        for p in path.to_pylist():
            exists = bool(p and os.path.exists(str(p)))       # == assemble_ad_index_json
            try:
                size = os.stat(p).st_size                       # == file_health
            except (FileNotFoundError, TypeError, OSError):
                size = None
            head = None
            if size is not None:
                try:
                    with open(p, "rb") as f:
                        head = f.read(6)
                except OSError:
                    head = None
            es.append(exists); ns.append(size); hs.append(head)
        return pa.StructArray.from_arrays([pa.array(es, pa.bool_()), pa.array(ns, pa.int64()), pa.array(hs, pa.binary())],
                                          names=["e", "n", "h"])
    return file_probe


def _file_columns(df, file_field: str):
    """exists / size / 6-byte header (F_COLS) per file."""
    from daft import col
    df = df.with_column("_f_parts", _make_file_probe_udf()(col(file_field)))
    return df.with_columns({"_f_exists": col("_f_parts")["e"], "_f_size": col("_f_parts")["n"],
                            "_f_head": col("_f_parts")["h"]}).exclude("_f_parts")


def associate_native(left, file_field: str, index_uri: str, keep_columns: list[str],
                     write=None, back=None, uri=None):
    """Same plan shape as pipeline_builder._apply_join('ad_index_lookup_join', keep_columns=...).

    _ad_relkey_udf == ops.ad_ops.nusc_rel_key: first 'samples/' anchor, else first 'sweeps/', else basename.
    _ad_assemble_udf == ops.ad_ops.assemble_ad_index_json; existence, size and the 6-byte header come
    from one small file-probe UDF (F_COLS, reused by stage D), so every file is stat-ed once.
    """
    import daft
    from daft import DataType, col, functions as F, lit
    base_cols = ["filename", "sample_token", "channel", "modality", "timestamp"]
    keep = [c for c in keep_columns if c not in base_cols]
    right = daft.read_lance(index_uri).select(*[col(c) for c in base_cols + keep])
    fp = col(file_field)
    rel = (F.when(fp.contains("samples/").fill_null(False), fp.regexp_extract(r"(samples/.*)$", 1))
           .when(fp.contains("sweeps/").fill_null(False), fp.regexp_extract(r"(sweeps/.*)$", 1))
           .otherwise(fp.regexp_extract(r"([^/]*)$", 1)))
    df = left.with_column("_ad_relkey", rel)
    df = df.join(right, left_on="_ad_relkey", right_on="filename", how="left")
    if write is None:
        df = _file_columns(df, file_field)
    else:
        # File probing runs as its own small plan: a separate file table, compacted to one fragment and
        # broadcast-joined back, so c_joined keeps the fragment layout of the UDF path.
        import lance
        files = _file_columns(left.select(col(file_field).alias("_fp")), "_fp")
        write(files, "c_files")
        if uri("c_files").endswith(".lance"):
            ds = lance.dataset(uri("c_files"))
            n = ds.count_rows()
            if n and len(ds.get_fragments()) > 1:
                ds.optimize.compact_files(target_rows_per_fragment=n)
        df = df.join(back("c_files"), left_on=file_field, right_on="_fp", how="left",
                     strategy="broadcast").exclude("_fp")
    st = col("sample_token")
    exists = col("_f_exists").fill_null(False) & fp.not_null() & (fp != "")
    status = (F.when(~exists, lit("missing_file"))
              .when(st.not_null() & (st != "").fill_null(False), lit("indexed"))
              .otherwise(lit("unmatched")))
    ts = F.when(col("timestamp").is_null(), lit("null")).otherwise(col("timestamp").cast(DataType.string()))
    js = (lit('{"file_path": ') + _json_str(fp) + lit(', "sample_token": ') + _json_str(st)
          + lit(', "channel": ') + _json_str(col("channel")) + lit(', "modality": ') + _json_str(col("modality"))
          + lit(', "timestamp": ') + ts + lit(', "aligned": ') + _json_bool(st.not_null())
          + lit(', "file_exists": ') + _json_bool(exists) + lit(', "index_status": "') + status + lit('"}'))
    df = df.with_column("ad_index_json", js)
    # scratch columns last so the remaining column order equals the UDF path
    return df.select(*[col(c) for c in df.column_names if c not in F_COLS], *[col(c) for c in F_COLS])


# ---------------------------------------------------------------------------
# D: file_health without the Python UDF
# ---------------------------------------------------------------------------
def file_health_native(rec, fh=None):
    """rec: hc_sensor_records rows (+ F_COLS when fh is None); fh: optional file_path + F_COLS to join.
    Returns rec + `_h` struct, F_COLS removed.

    Mirrors file_health(): missing -> empty -> size_mismatch -> bad_lidar_size -> bad_jpeg_header /
    bad_pcd_header (header = first 6 bytes; a shorter header fails startswith like bytes.startswith).
    """
    from daft import DataType, col, functions as F, lit
    if fh is not None:
        rec = rec.join(fh.distinct("file_path"), on="file_path", how="left")
    n, ch, mb, head = col("_f_size"), col("channel"), col("manifest_bytes"), col("_f_head")
    missing = col("file_path").is_null() | ~col("_f_exists").fill_null(False)
    none = lit(None).cast(DataType.string())
    reason = (F.when(missing, lit("missing"))
              .when((n == 0).fill_null(False), lit("empty"))
              .when((mb.not_null() & (n != mb.cast(DataType.int64()))).fill_null(False), lit("size_mismatch"))
              .when(((ch == "LIDAR_TOP") & ((n % 20) != 0)).fill_null(False), lit("bad_lidar_size"))
              .when(ch.startswith("CAM_").fill_null(False)
                    & (F.slice(head, 0, 2) != lit(b"\xff\xd8")).fill_null(True), lit("bad_jpeg_header"))
              .when(ch.startswith("RADAR_").fill_null(False)
                    & (F.slice(head, 0, 6) != lit(b"# .PCD")).fill_null(True), lit("bad_pcd_header"))
              .otherwise(none))
    file_bytes = F.when(missing, lit(None).cast(DataType.int64())).otherwise(n)
    rec = rec.with_column("_h", F.to_struct(file_bytes.alias("file_bytes"), reason.is_null().alias("healthy"),
                                            reason.alias("health_reason")))
    return rec.exclude(*F_COLS)


# ---------------------------------------------------------------------------
# E: ego_in_polygon without the Python UDF (ray casting as explode + groupby parity)
# ---------------------------------------------------------------------------
def _ring_inside(df, key: str, xs: str, ys: str):
    """df: key, e_tx, e_ty, xs(list), ys(list) -> key, _in (point_in_polygon.inside for that ring)."""
    from daft import DataType, col, functions as F, lit
    x, y = col("e_tx").cast(DataType.float64()), col("e_ty").cast(DataType.float64())
    r = df.select(col(key), col("e_tx"), col("e_ty"),
                  col(xs).cast(DataType.list(DataType.float64())).alias("_px"),
                  col(ys).cast(DataType.list(DataType.float64())).alias("_py"))
    # point_in_polygon: rings with < 3 vertices are never "inside"; drop them before the explode
    # (they would make list_append(slice, get(0)) produce a null element on empty lists).
    r = r.with_column("_nv", F.list_count(col("_px"), "all")).where(col("_nv").fill_null(0) >= 3)
    r = r.with_columns({"_qx": F.list_append(F.slice(col("_px"), 1), F.get(col("_px"), 0)),
                        "_qy": F.list_append(F.slice(col("_py"), 1), F.get(col("_py"), 0))})
    e = r.explode(col("_px"), col("_py"), col("_qx"), col("_qy"))
    px, py, qx, qy = col("_px"), col("_py"), col("_qx"), col("_qy")
    den = F.when(qy != py, qy - py).otherwise(lit(float("inf")))
    cross = ((py > y) != (qy > y)) & (x < (qx - px) * (y - py) / den + px)
    e = e.with_column("_c", cross.fill_null(False).cast(DataType.int64()))
    g = e.groupby(key).agg(col("_c").sum().alias("_nc"), col("_nv").min().alias("_nv"))
    return g.select(col(key), ((col("_nv").fill_null(0) >= 3) & ((col("_nc") % 2) == 1)).alias("_in"))


def polygon_inside_native(pairs, write=None, back=None):
    """pairs (sample_token, segment_token, e_tx, e_ty, xs, ys, hole_xs, hole_ys) -> pairs + inside.

    Generated ids are materialised (write/back) before reuse: a lazily re-executed
    monotonically_increasing_id is not stable across plan branches on the Ray runner.
    """
    from daft import DataType, col, functions as F

    def pin(df, name):
        if write is None:
            return df
        write(df, name)
        return back(name)
    p = pin(pairs.with_column("_pid", F.monotonically_increasing_id()), "e_poly_pairs")
    outer = _ring_inside(p, "_pid", "xs", "ys")
    holes = pin(p.select("_pid", "e_tx", "e_ty", col("hole_xs").alias("_hx"), col("hole_ys").alias("_hy"))
                .explode(col("_hx"), col("_hy")).where(col("_hx").not_null())
                .with_column("_hid", F.monotonically_increasing_id()), "e_poly_holes")
    hin = _ring_inside(holes, "_hid", "_hx", "_hy").join(holes.select("_hid", "_pid"), on="_hid")
    hin = hin.groupby("_pid").agg(col("_in").cast(DataType.int64()).max().alias("_hole_in"))
    res = (p.join(outer, on="_pid", how="left").join(hin, on="_pid", how="left")
           .with_column("inside", col("_in").fill_null(False) & (col("_hole_in").fill_null(0) == 0)))
    return res.exclude("_pid", "_in", "_hole_in")


# ---------------------------------------------------------------------------
# E: lidar_box_stats -> decode UDF (bytes only) + native geometry / grid join / exact test / groupby
# ---------------------------------------------------------------------------
LIDAR_CELL_M = 2.0          # grid cell edge for the point x box candidate join (sensor frame, metres)
LIDAR_MARGIN_M = 1e-3       # same 1 mm widening as the original x-range prefilter (exact test decides)
LIDAR_BOXES_PER_CHUNK = 60000  # bounds per-chunk memory on the Ray runner (override: VOLC_HC_LIDAR_BOXES_PER_CHUNK)
LIDAR_WORK_PREFIX = "e_lidar_"   # e_lidar_boxes, e_lidar_points_<c>, e_lidar_hits_<c>


def make_lidar_decode_udf():
    """The only Python left on the LiDAR path: bytes -> float32 x/y/z lists (+ lidarseg labels).

    Uses the original readers, so error strings are identical to lidar_box_stats
    (f"{type(exc).__name__}: {exc}").
    """
    import daft
    import numpy as np
    import pyarrow as pa
    from daft import DataType

    from runner.ad_hardcase import read_lidar_points, read_lidarseg_labels
    f32 = DataType.list(DataType.float32())
    dtype = DataType.struct({"xs": f32, "ys": f32, "zs": f32, "labels": DataType.list(DataType.uint8()),
                             "has_labels": DataType.bool(), "n": DataType.int64(), "err": DataType.string()})

    @daft.func.batch(return_dtype=dtype)
    def lidar_decode(lidar_path, lidarseg_path):
        xs, ys, zs, labs, off, loff = [], [], [], [], [0], [0]
        has, ns, errs, pmask, lmask = [], [], [], [], []
        for lp, sp in zip(lidar_path.to_pylist(), lidarseg_path.to_pylist()):
            try:
                pts = read_lidar_points(lp)
                labels = read_lidarseg_labels(sp, pts.shape[1]) if sp else None
                err = None
            except Exception as exc:  # noqa: BLE001 — same isolation as lidar_box_stats
                pts, labels, err = None, None, f"{type(exc).__name__}: {exc}"
            if pts is None:
                off.append(off[-1]); pmask.append(True); ns.append(None)
            else:
                xs.append(pts[0]); ys.append(pts[1]); zs.append(pts[2])
                off.append(off[-1] + pts.shape[1]); pmask.append(False); ns.append(int(pts.shape[1]))
            if labels is None:
                loff.append(loff[-1]); lmask.append(True)
            else:
                labs.append(labels); loff.append(loff[-1] + labels.size); lmask.append(False)
            has.append(labels is not None); errs.append(err)
        cat = lambda parts, t: pa.array(np.concatenate(parts) if parts else np.empty(0, t))  # noqa: E731
        o, lo = pa.array(off, pa.int32()), pa.array(loff, pa.int32())
        pm, lm = pa.array(pmask, pa.bool_()), pa.array(lmask, pa.bool_())
        lists = [pa.ListArray.from_arrays(o, cat(v, np.float32), mask=pm) for v in (xs, ys, zs)]
        lists.append(pa.ListArray.from_arrays(lo, cat(labs, np.uint8), mask=lm))
        return pa.StructArray.from_arrays(
            [*lists, pa.array(has, pa.bool_()), pa.array(ns, pa.int64()), pa.array(errs, pa.string())],
            names=["xs", "ys", "zs", "labels", "has_labels", "n", "err"])

    return lidar_decode


def _quat_rot(q):
    """(w,x,y,z) expressions -> 3x3 rotation expressions, normalised first (= quat_to_rotmat)."""
    w, x, y, z = q
    nrm = (w * w + x * x + y * y + z * z).sqrt()
    w, x, y, z = w / nrm, x / nrm, y / nrm, z / nrm
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def _with_box_sensor_geometry(df):
    """Add LiDAR-frame box geometry with the operation order of boxes_to_sensor + points_in_box_mask.

    Output columns: _p1{x,y,z} (corner 0), _i*/_j*/_k* (corner4/1/3 - corner0), _ii/_jj/_kk, and the
    xy bounds of all 8 corners _bx0/_bx1/_by0/_by1.  Rotation entries are staged as columns so the
    expression tree stays small.
    """
    from daft import DataType, col, functions as F
    f = lambda n: col(n).cast(DataType.float64())  # noqa: E731
    stage = {}
    for pre, q in (("b", ("qw", "qx", "qy", "qz")), ("e", ("e_qw", "e_qx", "e_qy", "e_qz")),
                   ("c", ("c_qw", "c_qx", "c_qy", "c_qz"))):
        r = _quat_rot([f(n) for n in q])
        stage.update({f"_R{pre}{i}{j}": r[i][j] for i in range(3) for j in range(3)})
    df = df.with_columns(stage)
    R = lambda pre, i, j: col(f"_R{pre}{i}{j}")  # noqa: E731
    t, et, ct = ("tx", "ty", "tz"), ("e_tx", "e_ty", "e_tz"), ("c_tx", "c_ty", "c_tz")
    # c = Re^T (center - ego_t);  rot1 = Re^T Rb
    df = df.with_columns({**{f"_ce{i}": sum(R("e", j, i) * (f(t[j]) - f(et[j])) for j in range(3)) for i in range(3)},
                          **{f"_re{i}{j}": sum(R("e", k, i) * R("b", k, j) for k in range(3))
                             for i in range(3) for j in range(3)}})
    # c = Rc^T (c - cs_t);  rot = Rc^T rot1
    df = df.with_columns({**{f"_cc{i}": sum(R("c", j, i) * (col(f"_ce{j}") - f(ct[j])) for j in range(3))
                             for i in range(3)},
                          **{f"_rot{i}{j}": sum(R("c", k, i) * col(f"_re{k}{j}") for k in range(3))
                             for i in range(3) for j in range(3)}})
    signs = ((1, 1, 1, 1, -1, -1, -1, -1), (1, -1, -1, 1, 1, -1, -1, 1), (1, 1, -1, -1, 1, 1, -1, -1))
    half = (f("l") / 2.0, f("w") / 2.0, f("h") / 2.0)
    df = df.with_columns({f"_v{i}_{n}": sum(col(f"_rot{i}{j}") * (half[j] * float(signs[j][n])) for j in range(3))
                          + col(f"_cc{i}") for i in range(3) for n in range(8)})
    v = lambda i, n: col(f"_v{i}_{n}")  # noqa: E731
    out = {f"_p1{a}": v(i, 0) for i, a in enumerate("xyz")}
    for name, n in (("_i", 4), ("_j", 1), ("_k", 3)):
        out.update({f"{name}{a}": v(i, n) - v(i, 0) for i, a in enumerate("xyz")})
    out.update({"_bx0": F.columns_min(*[v(0, n) for n in range(8)]), "_bx1": F.columns_max(*[v(0, n) for n in range(8)]),
                "_by0": F.columns_min(*[v(1, n) for n in range(8)]), "_by1": F.columns_max(*[v(1, n) for n in range(8)])})
    df = df.with_columns(out)
    df = df.with_columns({f"_{a}{a}": sum(col(f"_{a}{c}") * col(f"_{a}{c}") for c in "xyz") for a in "ijk"})
    scratch = [c for c in df.column_names if c.startswith(("_R", "_ce", "_re", "_cc", "_rot", "_v"))]
    return df.exclude(*scratch)


def lidar_support_native(okann, sc, vru_labels, write, back, cell: float = LIDAR_CELL_M,
                         boxes_per_chunk: int = LIDAR_BOXES_PER_CHUNK, uri=None, chunk_fragments: int = 2):
    """Same rows / columns as the lidar_box_stats path:
    sample_token, ann_token, lidar_pts_in_box, nearest_pt_range_m, lidarseg_vru_pts_in_box, lidar_n_points,
    lidar_read_error.  `write(df, name)` / `back(name)` are the pipeline's Lance work-table helpers.

    Samples are processed in hash chunks: every concurrent task builds its own copy of a broadcast side, so
    the cell / geometry tables broadcast per chunk must stay small (full trainval: ~6M cell rows overall).
    """
    import math

    from daft import DataType, col, functions as F, lit

    def compact(name: str, fragments: int) -> None:
        """Fewer, larger fragments for the per-chunk tables: each fragment becomes a task, and every task
        builds its own copy of the broadcast side (Ray runner); each actor still runs a task multi-threaded."""
        if uri is None:
            return
        if not uri(name).endswith(".lance"):     # parquet work tables: no Lance compaction
            return
        import lance
        ds = lance.dataset(uri(name))
        n = ds.count_rows()
        if n and len(ds.get_fragments()) > fragments:
            ds.optimize.compact_files(target_rows_per_fragment=math.ceil(n / fragments))

    from runner.ad_hardcase import _BOX, _CAL, _EGO
    boxes = okann.select("ann_token", "sample_token", *_BOX).join(
        sc.select("sample_token", "lidar_path", "lidarseg_path", *_EGO, *_CAL), on="sample_token")
    boxes = _with_box_sensor_geometry(boxes)
    boxes = boxes.with_columns({"_bid": F.monotonically_increasing_id(), "_sid": F.hash(col("sample_token"))})
    keep = ["_bid", "_sid", "sample_token", "ann_token", "lidar_path", "lidarseg_path",
            *[c for c in boxes.column_names if c.startswith(("_p1", "_i", "_j", "_k", "_b"))]]
    write(boxes.select(*[col(c) for c in dict.fromkeys(keep)]), "e_lidar_boxes")
    boxes = back("e_lidar_boxes")
    n_boxes = boxes.count_rows()
    import os
    boxes_per_chunk = int(os.environ.get("VOLC_HC_LIDAR_BOXES_PER_CHUNK", boxes_per_chunk))
    nc = max(1, math.ceil(n_boxes / boxes_per_chunk))
    chunk = lambda: (col("_sid") % lit(nc).cast(DataType.uint64())).cast(DataType.int64())  # noqa: E731

    samples = boxes.groupby("sample_token").agg(col("_sid").any_value().alias("_sid"),
                                                col("lidar_path").any_value().alias("lidar_path"),
                                                col("lidarseg_path").any_value().alias("lidarseg_path"))
    write(samples, "e_lidar_samples")          # grouped once, not once per chunk
    compact("e_lidar_samples", 1)
    samples = back("e_lidar_samples")
    chk = samples.agg(col("sample_token").count().alias("n"), col("_sid").count_distinct().alias("u")).to_pydict()
    if chk["n"][0] != chk["u"][0]:
        raise RuntimeError(f"sample hash collision: {chk}")
    sp = col("lidarseg_path")
    decode = make_lidar_decode_udf()
    for c in range(nc):
        dec = samples.where(chunk() == c).with_column("_d", decode(
            col("lidar_path"), F.when(sp == "", lit(None).cast(DataType.string())).otherwise(sp)))
        write(dec.select("sample_token", "_sid", *[col("_d")[k].alias(k) for k in
                                                   ("xs", "ys", "zs", "labels", "has_labels", "n", "err")]),
              f"e_lidar_points_{c}")
        compact(f"e_lidar_points_{c}", chunk_fragments)
    meta = None
    for c in range(nc):
        m = back(f"e_lidar_points_{c}").select("sample_token", "has_labels", "n", "err")
        meta = m if meta is None else meta.concat(m)
    has_any_labels = meta.where(col("has_labels")).count_rows() > 0

    lo = lambda e: ((e - LIDAR_MARGIN_M) / cell).floor().cast(DataType.int64())  # noqa: E731
    hi = lambda e: ((e + LIDAR_MARGIN_M) / cell).floor().cast(DataType.int64())  # noqa: E731
    # boxes with an exactly zero axis: the exact test is vacuous on that axis, so lidar_box_stats keeps the
    # whole 1 mm x-slab of the sample (no y bound).  They get a sample-level join instead of the grid
    # (none exist in nuScenes; the branch is skipped when empty so points are scanned once).
    degen = ((col("_ii") == 0.0) | (col("_jj") == 0.0) | (col("_kk") == 0.0)).fill_null(False)
    cells_all = boxes.where(~degen).select("_bid", "_sid", lo(col("_bx0")).alias("_cx0"), hi(col("_bx1")).alias("_cx1"),
                                           lo(col("_by0")).alias("_cy0"), hi(col("_by1")).alias("_cy1"))
    span = cells_all.agg((col("_cx1") - col("_cx0")).max().alias("x"),
                         (col("_cy1") - col("_cy0")).max().alias("y")).to_pydict()
    k = int(max(span["x"][0] or 0, span["y"][0] or 0)) + 1
    offs = lit(list(range(k)))
    n_degen = boxes.where(degen).count_rows()
    geom_cols = ["_bid", "_bx0", "_bx1", *[c for c in boxes.column_names if c.startswith(("_p1", "_i", "_j", "_k"))]]
    f32 = DataType.float32()
    rng = (col("xs") * col("xs") + col("ys") * col("ys")).sqrt()      # float32, like the original
    hits = None
    for c in range(nc):
        cells = (cells_all.where(chunk() == c)
                 .with_column("_ox", offs).explode("_ox").where(col("_ox") <= col("_cx1") - col("_cx0"))
                 .with_column("_oy", offs).explode("_oy").where(col("_oy") <= col("_cy1") - col("_cy0"))
                 .select("_sid", (col("_cx0") + col("_ox")).alias("_cx"), (col("_cy0") + col("_oy")).alias("_cy"), "_bid"))
        ex = [col("xs"), col("ys"), col("zs")] + ([col("labels")] if has_any_labels else [])
        pts = (back(f"e_lidar_points_{c}").select("_sid", "xs", "ys", "zs", *(["labels"] if has_any_labels else []))
               .explode(*ex).where(col("xs").not_null()))
        pts = pts.with_columns({"_cx": (col("xs").cast(DataType.float64()) / cell).floor().cast(DataType.int64()),
                                "_cy": (col("ys").cast(DataType.float64()) / cell).floor().cast(DataType.int64())})
        # a left join can only broadcast its right side -> the small cell table is the broadcast one.  The
        # match filter is spelled with when/otherwise: a plain not_null() is null-rejecting, the optimizer then
        # rewrites the join to inner and re-picks the broadcast side from Lance size estimates, which for the
        # list-typed point table are tiny (it would broadcast ~10^8 points to every cell task).
        matched = F.when(col("_bid").is_null(), lit(False)).otherwise(lit(True))
        cand = pts.join(cells, on=["_sid", "_cx", "_cy"], how="left", strategy="broadcast").where(matched)
        if n_degen:
            dg = boxes.where(degen & (chunk() == c)).select("_sid", "_bid")
            cand = cand.select(*pts.column_names, "_bid").concat(
                pts.join(dg, on="_sid", how="left", strategy="broadcast").where(matched)
                .select(*pts.column_names, "_bid"))
        # every candidate has its box; an outer/right join here trips a type bug in this Daft build's optimizer
        # ("Cannot subtract types: Null, Float64"), so this one stays inner.  An inner join picks its broadcast
        # side from size estimates, and estimates after explode are far too small (rows of the list table), so
        # the candidates are materialised first: Lance reports their real size and geometry gets broadcast.
        write(cand, f"e_lidar_cand_{c}")
        compact(f"e_lidar_cand_{c}", chunk_fragments)
        cand = back(f"e_lidar_cand_{c}").join(boxes.where(chunk() == c).select(*geom_cols), on="_bid",
                                              strategy="broadcast")
        px, py, pz = (col(a).cast(DataType.float64()) for a in ("xs", "ys", "zs"))
        vx, vy, vz = px - col("_p1x"), py - col("_p1y"), pz - col("_p1z")
        # lidar_box_stats first keeps points whose x lies in the corners' x range widened by 1 mm (searchsorted
        # prefilter, thresholds cast to the float32 point dtype as numpy 1.x does); it only changes the result
        # for degenerate boxes.  Then devkit points_in_box: 0 <= <axis, p - corner0> <= |axis|^2 for 3 axes.
        inside = ((col("xs") >= (col("_bx0") - LIDAR_MARGIN_M).cast(f32))
                  & (col("xs") <= (col("_bx1") + LIDAR_MARGIN_M).cast(f32)))
        for a in "ijk":
            d = col(f"_{a}x") * vx + col(f"_{a}y") * vy + col(f"_{a}z") * vz
            inside = inside & (d >= 0.0) & (d <= col(f"_{a}{a}"))
        aggs = [col("_bid").count().alias("_n"), rng.min().alias("_rmin")]
        if has_any_labels:
            aggs.append(col("labels").is_in(sorted(vru_labels)).cast(DataType.int64()).sum().alias("_vru"))
        write(cand.where(inside).groupby("_bid").agg(*aggs), f"e_lidar_hits_{c}")
        h = back(f"e_lidar_hits_{c}")
        hits = h if hits is None else hits.concat(h)

    out = (boxes.select("_bid", "sample_token", "ann_token").join(meta, on="sample_token", how="left")
           .join(hits, on="_bid", how="left"))
    ok = col("err").is_null()
    i64 = lambda e: e.cast(DataType.int64())  # noqa: E731
    if has_any_labels:
        vru = F.when(ok & col("has_labels"), i64(col("_vru")).fill_null(0)).otherwise(lit(None).cast(DataType.int64()))
    else:
        vru = lit(None).cast(DataType.int64())
    return out.select(
        "sample_token", "ann_token",
        F.when(ok, i64(col("_n")).fill_null(0)).otherwise(lit(None).cast(DataType.int64())).alias("lidar_pts_in_box"),
        F.when(ok, col("_rmin").cast(DataType.float64())).otherwise(lit(None).cast(DataType.float64())).alias("nearest_pt_range_m"),
        vru.alias("lidarseg_vru_pts_in_box"),
        F.when(ok, col("n")).otherwise(lit(None).cast(DataType.int64())).alias("lidar_n_points"),
        col("err").alias("lidar_read_error"))
