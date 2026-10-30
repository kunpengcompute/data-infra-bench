"""Native camera expressions against the unchanged NumPy geometry oracle."""
import inspect

import numpy as np
import pytest

daft = pytest.importorskip("daft")
from runner.ad_hardcase import boxes_to_sensor, camera_visibility
from runner.ad_hardcase_native_geometry import project_camera_native


def row(**changes):
    r = dict(zip(("tx", "ty", "tz", "w", "l", "h"), (0., 0., 8., 2., 4., 2.)))
    for prefix in ("", "e_", "c_"):
        r.update({prefix + k: v for k, v in zip(("qw", "qx", "qy", "qz"), (1., 0., 0., 0.))})
    for prefix in ("e_", "c_"):
        r.update({prefix + k: 0. for k in ("tx", "ty", "tz")})
    r.update(camera_intrinsic=[[100., 0., 80.], [0., 100., 45.], [0., 0., 1.]], width=160., height=90.)
    r.update(changes)
    return r


def oracle(rows):
    def a(names):
        return np.array([[r[n] for n in names.split()] for r in rows], dtype=np.float64)
    with np.errstate(all="ignore"):
        corners = boxes_to_sensor(a("tx ty tz"), a("w l h"), a("qw qx qy qz"),
                                  a("e_tx e_ty e_tz"), a("e_qw e_qx e_qy e_qz"),
                                  a("c_tx c_ty c_tz"), a("c_qw c_qx c_qy c_qz"))
        return camera_visibility(corners, [r["camera_intrinsic"] for r in rows],
                                 [r["width"] for r in rows], [r["height"] for r in rows])


def check(rows):
    frame = daft.from_pylist(rows)
    result = project_camera_native(frame)
    assert result.column_names == frame.column_names + ["proj"]
    got = result.to_pydict()["proj"]
    expected = oracle(rows)
    for name, vals in expected.items():
        actual = [r[name] for r in got]
        if vals.dtype.kind == "f":
            assert [v is None for v in actual] == np.isnan(vals).tolist(), name
            np.testing.assert_allclose(np.array(actual, dtype=float), vals, atol=1e-7, rtol=1e-9)
        else:
            assert actual == vals.tolist(), name
    return result


def test_camera_identity_rotated_nonunit_and_general_intrinsic():
    check([row(), row(qw=2., e_qw=3., c_qw=4.),
           row(qw=.3, qx=.2, qy=-.8, qz=.5, e_qw=.7, e_qz=.4, c_qx=.3, c_ty=2.),
           row(camera_intrinsic=[[100., 8., 80.], [3., 100., 45.], [.02, -.01, 2.]])])


def test_camera_behind_partial_depth_and_image_boundaries():
    check([row(tz=-8.), row(tz=.2, h=4.), row(tz=1., h=0.), row(tz=.1, h=0.),
           row(tx=-8., w=0., l=0., h=0., tz=10.),
           row(tx=8., w=0., l=0., h=0., tz=10.),
           row(ty=-4.5, w=0., l=0., h=0., tz=10.),
           row(ty=4.5, w=0., l=0., h=0., tz=10.)])


def test_camera_zero_denominator_null_and_nan_patterns():
    check([row(camera_intrinsic=[[1., 0., 0.], [0., 1., 0.], [0., 0., 0.]]),
           row(l=0., camera_intrinsic=[[1., 0., 0.], [0., 1., 0.], [0., 0., 0.]]),
           row(tx=None), row(e_qw=float("nan")), row(width=None), row(height=float("nan")),
           row(camera_intrinsic=[[float("nan"), 0., 0.], [0., 1., 0.], [0., 0., 1.]])])


def test_random_valid_camera_inputs():
    rng = np.random.default_rng(516)
    rows = []
    for _ in range(150):
        r = row()
        for prefix in ("", "e_", "c_"):
            for name, value in zip(("qw", "qx", "qy", "qz"), rng.normal(size=4)):
                r[prefix + name] = float(value)
            for name, value in zip(("tx", "ty", "tz"), rng.uniform(-15., 15., 3)):
                r[prefix + name] = float(value)
        for name, value in zip(("w", "l", "h"), rng.uniform(.1, 6., 3)):
            r[name] = float(value)
        r["camera_intrinsic"][2] = [.02, -.01, 1.]
        rows.append(r)
    check(rows)


def test_empty_typed_and_scratch_collision():
    frame = daft.from_pylist([row()]).where(daft.lit(False))
    result = project_camera_native(frame)
    assert result.to_pydict()["proj"] == []
    check([row(__hc_camera_0=17., __hc_camera__0=19.)])


def test_native_projection_plan_contains_no_udf(capsys):
    project_camera_native(daft.from_pylist([row()])).select("proj").explain()
    plan = capsys.readouterr().out.lower()
    assert plan and "udf" not in plan and "python" not in plan
    source = inspect.getsource(__import__("runner.ad_hardcase_native_geometry", fromlist=["*"]))
    for forbidden in (".to_pylist(", ".to_pydict(", ".map(", ".apply(", "daft.func", "import numpy", "import pyarrow"):
        assert forbidden not in source
