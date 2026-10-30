"""Native replacements vs the original UDF paths, row-for-row on the same inputs."""
import json
import os

import numpy as np
import pytest

daft = pytest.importorskip("daft")
from daft import col

from runner.ad_hardcase import _INDEX_KEEP, _make_udfs, point_in_polygon
from runner.ad_hardcase_native_ops import (F_COLS, associate_native, file_health_native,
                                            polygon_inside_native, resolve_native_ops)
from runner.pipeline_builder import _apply_join


def test_resolve_native_ops():
    assert resolve_native_ops(None) == frozenset({"assoc", "health", "polygon", "lidar"})   # default: all native
    assert resolve_native_ops("none") == frozenset()
    assert resolve_native_ops("") == frozenset()
    assert resolve_native_ops("all") == frozenset({"assoc", "health", "polygon", "lidar"})
    assert resolve_native_ops(" assoc ,health") == frozenset({"assoc", "health"})
    with pytest.raises(ValueError):
        resolve_native_ops("assoc,bogus")


def _index(tmp_path, root):
    import lance
    import pyarrow as pa
    files = ["samples/CAM_FRONT/a.jpg", "sweeps/LIDAR_TOP/b.bin", "samples/RADAR_FRONT/c.pcd", "x.bin"]
    n = len(files)
    cols = {"filename": files, "sample_token": ["s1", "s2", "", "s4"], "channel": ["CAM_FRONT", "LIDAR_TOP", None, "X"],
            "modality": ["camera", "lidar", "radar", None], "timestamp": [1, 2, None, 2**62]}
    for k in _INDEX_KEEP:
        if k not in cols:
            cols[k] = pa.array([None] * n, type=pa.string()) if k in ("sample_data_token", "fileformat", "scene_token") else \
                pa.array([None] * n, type=pa.float64())
    uri = str(tmp_path / "idx.lance")
    lance.write_dataset(pa.table(cols), uri)
    return uri


def test_associate_native_matches_udf(tmp_path):
    root = tmp_path / "nusc"
    for rel, data in (("samples/CAM_FRONT/a.jpg", b"\xff\xd8xx"), ("sweeps/LIDAR_TOP/b.bin", b""),
                      ("samples/RADAR_FRONT/c.pcd", b"# .PCD"), ("x.bin", b"1"), ("samples/ZZ/u.jpg", b"1")):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    paths = [str(root / r) for r in ("samples/CAM_FRONT/a.jpg", "sweeps/LIDAR_TOP/b.bin", "samples/RADAR_FRONT/c.pcd",
                                     "x.bin", "samples/ZZ/u.jpg", "samples/CAM_FRONT/missing.jpg", 'q"\\/x.bin')]
    left = daft.from_pydict({"rel_path": paths, "manifest_bytes": [1] * len(paths), "file_path": paths})
    uri = _index(tmp_path, root)
    step = {"dj_ops": "ad_index_lookup_join", "params": {"index_uri": uri, "keep_columns": list(_INDEX_KEEP)}}
    old, _ = _apply_join(left, "file_path", step)
    new = associate_native(left, "file_path", uri, list(_INDEX_KEEP))
    assert [c for c in new.column_names if c not in F_COLS] == old.column_names
    a = sorted(old.to_pylist(), key=lambda r: r["file_path"])
    b = sorted(new.exclude(*F_COLS).to_pylist(), key=lambda r: r["file_path"])
    assert a == b
    for r in b:  # strings are byte-identical json.dumps output
        assert json.loads(r["ad_index_json"])["file_path"] == r["file_path"]
    f = {r["file_path"]: r for r in new.to_pylist()}
    assert f[paths[0]]["_f_size"] == 4 and f[paths[0]]["_f_head"] == b"\xff\xd8xx" and f[paths[0]]["_f_exists"]
    assert f[paths[1]]["_f_size"] == 0 and f[paths[1]]["_f_exists"]
    assert f[paths[5]]["_f_exists"] is False and f[paths[5]]["_f_size"] is None


def test_file_health_native_matches_udf(tmp_path):
    cases = [("CAM_FRONT", b"\xff\xd8abcdef", None), ("CAM_FRONT", b"\xff\xd8abcdef", 8), ("CAM_FRONT", b"\xff\xd8abcdef", 9),
             ("CAM_BACK", b"\x00\xd8abcdef", None), ("CAM_BACK", b"\xff", None), ("LIDAR_TOP", b"x" * 40, 40),
             ("LIDAR_TOP", b"x" * 41, None), ("RADAR_FRONT", b"# .PCD v0.7", None), ("RADAR_FRONT", b"# .PC", None),
             ("RADAR_BACK_LEFT", b"#  PCD", None), ("CAM_FRONT", b"", None), ("OTHER", b"zz", 2), (None, b"zz", None)]
    paths, chans, mbs = [], [], []
    for i, (ch, data, mb) in enumerate(cases):
        p = tmp_path / f"f{i}"
        p.write_bytes(data)
        paths.append(str(p)); chans.append(ch); mbs.append(mb)
    paths.append(str(tmp_path / "missing")); chans.append("CAM_FRONT"); mbs.append(5)
    rec = daft.from_pydict({"file_path": paths, "channel": chans, "manifest_bytes": mbs})
    udfs = _make_udfs(frozenset())
    old = rec.with_column("_h", udfs["file_health"](col("file_path"), col("channel"), col("manifest_bytes")))
    from daft import functions as F
    fh = (rec.select("file_path").with_column("_b", F.download(col("file_path"), on_error="null"))
          .with_columns({"_f_exists": col("_b").not_null(), "_f_size": F.length(col("_b")).cast(daft.DataType.int64()),
                         "_f_head": F.slice(col("_b"), 0, 6)}).exclude("_b"))
    new = file_health_native(rec, fh)
    assert new.column_names == old.column_names
    a = sorted(old.to_pylist(), key=lambda r: r["file_path"])
    b = sorted(new.to_pylist(), key=lambda r: r["file_path"])
    assert a == b
    reasons = {r["_h"]["health_reason"] for r in a}
    assert {"missing", "empty", "size_mismatch", "bad_lidar_size", "bad_jpeg_header", "bad_pcd_header", None} <= reasons


def test_polygon_native_matches_udf():
    rng = np.random.default_rng(7)
    rows = []
    for i in range(400):
        n = int(rng.integers(0, 9))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        rad = rng.uniform(5, 20, n)
        xs, ys = (rad * np.cos(ang)).round(1).tolist(), (rad * np.sin(ang)).round(1).tolist()
        holes = None
        if i % 3 == 0:
            holes = [[-2., 2., 2., -2.], [10., 12., 12.]], [[-2., -2., 2., 2.], [0., 0., 3.]]
        x, y = float(rng.uniform(-20, 20)), float(rng.uniform(-20, 20))
        if i % 7 == 0 and n:
            y = ys[0]  # horizontal-edge / vertex-height cases
        if i % 11 == 0:
            x, y = 0., 0.
        rows.append({"sample_token": f"s{i}", "segment_token": f"g{i}", "e_tx": x, "e_ty": y, "xs": xs, "ys": ys,
                     "hole_xs": holes[0] if holes else None, "hole_ys": holes[1] if holes else None})
    df = daft.from_pylist(rows)
    got = {r["sample_token"]: r["inside"] for r in polygon_inside_native(df).to_pylist()}
    exp = {r["sample_token"]: point_in_polygon(r["e_tx"], r["e_ty"], r["xs"], r["ys"], r["hole_xs"], r["hole_ys"])
           for r in rows}
    assert got == exp
    assert any(exp.values()) and not all(exp.values())


def _lidar_inputs(tmp_path, n_samples=6, seed=3):
    rng = np.random.default_rng(seed)
    boxes, sc = [], []
    for s in range(n_samples):
        tok = f"S{s}"
        lp = tmp_path / f"{tok}.bin"
        ego = dict(e_tx=float(rng.uniform(-50, 50)), e_ty=float(rng.uniform(-50, 50)), e_tz=0.,
                   **dict(zip(("e_qw", "e_qx", "e_qy", "e_qz"), rng.normal(size=4).tolist())))
        cal = dict(c_tx=.9, c_ty=0., c_tz=1.8, **dict(zip(("c_qw", "c_qx", "c_qy", "c_qz"), (.707, 0., 0., .707))))
        if s == 0:
            lp = tmp_path / "missing.bin"
        elif s == 1:
            lp.write_bytes(np.zeros(7, np.float32).tobytes())        # not a multiple of 5 floats
        else:
            pts = np.zeros((int(rng.integers(500, 4000)), 5), np.float32)
            pts[:, :3] = rng.uniform(-25, 25, (len(pts), 3)).astype(np.float32)
            pts[:5, :3] = 0.
            lp.write_bytes(pts.tobytes())
        sc.append({"sample_token": tok, "lidar_path": str(lp), "lidarseg_path": None, **ego, **cal})
        for b in range(int(rng.integers(1, 12))):
            # boxes around the ego in global frame, some huge (> one grid cell), some degenerate
            l, w, h = (float(rng.uniform(.3, 30.)), float(rng.uniform(.3, 4.)), float(rng.uniform(.3, 4.)))
            if b == 0:
                l, w, h = 0., 0., 0.
            boxes.append({"ann_token": f"{tok}_{b}", "sample_token": tok,
                          "tx": ego["e_tx"] + float(rng.uniform(-20, 20)), "ty": ego["e_ty"] + float(rng.uniform(-20, 20)),
                          "tz": float(rng.uniform(-3, 3)), "w": w, "l": l, "h": h,
                          **dict(zip(("qw", "qx", "qy", "qz"), rng.normal(size=4).tolist()))})
    return boxes, sc


@pytest.mark.parametrize("seed,n_samples", [(3, 6), (11, 14), (29, 20)])
def test_lidar_native_matches_udf(tmp_path, seed, n_samples):
    from daft import functions as F
    from runner.ad_hardcase import _CAL, _EGO, _BOX
    from runner.ad_hardcase_native_ops import lidar_support_native
    boxes, sc = _lidar_inputs(tmp_path, n_samples, seed)
    okann, scd = daft.from_pylist(boxes), daft.from_pylist(sc)
    udfs = _make_udfs(frozenset())
    b = (okann.select("sample_token", F.to_struct(col("ann_token"), *[col(c) for c in _BOX]).alias("box"))
         .groupby("sample_token").agg(col("box").list_agg().alias("boxes")))
    grp = b.join(scd.select("sample_token", "lidar_path", "lidarseg_path", *_EGO, *_CAL), on="sample_token")
    ls = grp.with_column("ls", udfs["lidar_box_stats"](col("lidar_path"), col("lidarseg_path"),
                                                       *[col(c) for c in _EGO], *[col(c) for c in _CAL], col("boxes")))
    old = ls.select("sample_token", "ls").explode("ls").select("sample_token", col("ls").unnest())
    store = {}
    def write(d, n):
        store[n] = d.collect()
    new = lidar_support_native(okann, scd, frozenset(), write=write, back=lambda n: store[n], cell=2.0, boxes_per_chunk=17)
    assert new.column_names == old.column_names
    assert [f.dtype for f in new.schema()] == [f.dtype for f in old.schema()]
    a = sorted(old.to_pylist(), key=lambda r: r["ann_token"])
    z = sorted(new.to_pylist(), key=lambda r: r["ann_token"])
    assert len(a) == len(z) == len(boxes)
    assert a == z
    assert sum((r["lidar_pts_in_box"] or 0) for r in a) > 0
    assert any(r["lidar_read_error"] for r in a)
