"""Camera projection composed solely from existing Daft expressions.

Eight fixed corners stay on each input row. Named intermediate projections keep
the expression graph bounded; the final select removes every scratch column.
"""
from functools import reduce
from operator import and_, or_

from daft import DataType, col, functions as F, lit


def project_camera_native(df):
    """Retain input columns and append the legacy camera projection struct."""
    original = df.column_names
    prefix = "__hc_camera_"
    while any(name.startswith(prefix) for name in original):
        prefix += "_"

    def c(name):
        return col(prefix + name)

    def stage(expressions):
        nonlocal df
        df = df.with_columns({prefix + name: expression for name, expression in expressions.items()})

    def number(expression):
        # The batch oracle converts Arrow numeric nulls to floating NaNs.
        return expression.cast(DataType.float64()).fill_null(float("nan"))

    names = ["tx", "ty", "tz", "w", "l", "h"]
    names += [p + n for p in ("", "e_", "c_") for n in ("qw", "qx", "qy", "qz")]
    names += [p + n for p in ("e_", "c_") for n in ("tx", "ty", "tz")]
    names += ["width", "height"]
    stage({n: number(col(n)) for n in names} | {
        f"k{i}{j}": number(col("camera_intrinsic").get(i).get(j))
        for i in range(3) for j in range(3)})
    stage({p + "norm": sum(c(p + n) * c(p + n) for n in ("qw", "qx", "qy", "qz")).sqrt()
           for p in ("", "e_", "c_")})
    stage({p + n: c(p + n) / c(p + "norm")
           for p in ("", "e_", "c_") for n in ("qw", "qx", "qy", "qz")})
    matrices = {}
    for p in ("", "e_", "c_"):
        w, x, y, z = [c(p + n) for n in ("qw", "qx", "qy", "qz")]
        values = [[1. - 2. * (y*y + z*z), 2. * (x*y - z*w), 2. * (x*z + y*w)],
                  [2. * (x*y + z*w), 1. - 2. * (x*x + z*z), 2. * (y*z - x*w)],
                  [2. * (x*z - y*w), 2. * (y*z + x*w), 1. - 2. * (x*x + y*y)]]
        matrices.update({f"{p}r{i}{j}": values[i][j] for i in range(3) for j in range(3)})
    stage(matrices)
    axes = ("tx", "ty", "tz")
    stage({f"ce{i}": sum(c(f"e_r{j}{i}") * (c(axes[j]) - c("e_" + axes[j])) for j in range(3))
           for i in range(3)} | {
        f"re{i}{j}": sum(c(f"e_r{k}{i}") * c(f"r{k}{j}") for k in range(3))
        for i in range(3) for j in range(3)})
    stage({f"center{i}": sum(c(f"c_r{j}{i}") * (c(f"ce{j}") - c("c_" + axes[j])) for j in range(3))
           for i in range(3)} | {
        f"rot{i}{j}": sum(c(f"c_r{k}{i}") * c(f"re{k}{j}") for k in range(3))
        for i in range(3) for j in range(3)})
    signs = ((1, 1, 1, 1, -1, -1, -1, -1),
             (1, -1, -1, 1, 1, -1, -1, 1),
             (1, 1, -1, -1, 1, 1, -1, -1))
    dims = ("l", "w", "h")
    stage({f"v{i}_{n}": c(f"center{i}") + sum(
        c(f"rot{i}{j}") * (c(dims[j]) / 2. * signs[j][n]) for j in range(3))
        for i in range(3) for n in range(8)})
    stage({f"p{i}_{n}": sum(c(f"k{i}{j}") * c(f"v{j}_{n}") for j in range(3))
           for i in range(3) for n in range(8)})
    stage({f"{axis}{n}": c(f"p{i}_{n}") / c(f"p2_{n}")
           for axis, i in (("u", 0), ("v", 1)) for n in range(8)})
    # Daft's NaN ordering differs from NumPy comparisons: guard explicitly.
    stage({f"front{n}": c(f"v2_{n}").not_nan() & (c(f"v2_{n}") > .1) for n in range(8)} | {
        f"inside{n}": (c(f"u{n}").not_nan() & c(f"v{n}").not_nan()
                        & c("width").not_nan() & c("height").not_nan()
                        & c(f"v2_{n}").not_nan() & (c(f"v2_{n}") > 1.)
                        & (c(f"u{n}") > 0.) & (c(f"u{n}") < c("width"))
                        & (c(f"v{n}") > 0.) & (c(f"v{n}") < c("height")))
        for n in range(8)})
    # np.clip propagates NaNs, including NaN image dimensions.
    stage({f"clip{axis}{n}": F.when(c(f"{axis}{n}").is_nan() | c(bound).is_nan(), lit(float("nan")))
           .otherwise(F.when(c(f"{axis}{n}") < 0., 0.)
                      .otherwise(c(f"{axis}{n}"))).clip(max=c(bound))
           for axis, bound in (("u", "width"), ("v", "height")) for n in range(8)})
    all_front = reduce(and_, [c(f"front{n}") for n in range(8)])
    any_front = reduce(or_, [c(f"front{n}") for n in range(8)])
    fields = {"visible": reduce(or_, [c(f"inside{n}") for n in range(8)]) & all_front,
              "in_front": all_front,
              "n_corners_in_image": sum(c(f"inside{n}").cast(DataType.int64()) for n in range(8))}
    for field, axis, is_min in (("bbox_x0", "u", True), ("bbox_y0", "v", True),
                                ("bbox_x1", "u", False), ("bbox_y1", "v", False)):
        # Explicit NaN propagation matches np.min/max on the masked front corners.
        values = [F.when(c(f"front{n}"), c(f"clip{axis}{n}"))
                  .otherwise(float("inf") if is_min else -float("inf")) for n in range(8)]
        def extremum(a, b):
            comparison = a < b if is_min else a > b
            return F.when(a.is_nan() | b.is_nan(), lit(float("nan"))).otherwise(F.when(comparison, a).otherwise(b))
        # Stage pairwise reductions to prevent repeatedly embedding the entire tree.
        level = 0
        while len(values) > 1:
            stage({f"{field}_{level}_{i//2}": extremum(values[i], values[i+1])
                   for i in range(0, len(values), 2)})
            values = [c(f"{field}_{level}_{i}") for i in range(len(values)//2)]
            level += 1
        value = values[0]
        fields[field] = F.when(any_front & value.not_nan(), value).otherwise(lit(None).cast(DataType.float64()))
    return df.select(*[col(n) for n in original if n != "proj"], F.to_struct(
        *[expression.alias(name) for name, expression in fields.items()]).alias("proj"))
