#!/usr/bin/env python3
"""环境冒烟：Ray + Daft + Lance 的写入、压缩、过滤、聚合和向量索引。成功时最后一行是 ENV SMOKE OK。"""
import os, shutil, sys, tempfile, importlib.metadata as m
import numpy as np, pyarrow as pa, lance, ray, daft
print("python", sys.version.split()[0], "| " + " ".join(f"{k}={m.version(k)}" for k in ("daft", "ray", "pylance", "lance-namespace", "pyarrow", "numpy", "av", "torch")))
assert hasattr(__import__("av"), "open")
d = tempfile.mkdtemp(prefix="envsmoke", dir=os.environ.get("SMOKE_DIR", "/tmp"))
ray.init(address="local", num_cpus=8, include_dashboard=False, log_to_driver=False, _temp_dir=d + "/r")
daft.set_runner_ray()
n = 20000
vec = np.random.default_rng(0).random((n, 16), dtype=np.float32)
t = pa.table({"id": pa.array(range(n)), "k": pa.array([i % 100 for i in range(n)]), "v": pa.FixedSizeListArray.from_arrays(pa.array(vec.ravel()), 16)})
lance.write_dataset(t, d + "/a.lance", data_storage_version="2.2")
@daft.func(return_dtype=daft.DataType.int64())
def plus1(x: int) -> int:
    return x + 1
df = daft.read_lance(d + "/a.lance").into_partitions(8).with_column("y", plus1(daft.col("id")))
df.write_lance(d + "/b.lance", mode="create")
b = lance.dataset(d + "/b.lance")
assert b.count_rows() == n
b.optimize.compact_files(target_rows_per_fragment=n)
assert daft.read_lance(d + "/b.lance").where(daft.col("y") == 5).count_rows() == 1
assert lance.dataset(d + "/b.lance").to_table(filter="id < 3").num_rows == 3
g = daft.read_lance(d + "/b.lance").groupby("k").agg(daft.col("y").sum().alias("s")).sort("k").collect().to_pydict()
assert len(g["k"]) == 100
a = lance.dataset(d + "/a.lance")
a.create_index("v", index_type="IVF_PQ", num_partitions=4, num_sub_vectors=4)
assert lance.dataset(d + "/a.lance").to_table(nearest={"column": "v", "q": vec[7], "k": 3, "nprobes": 4, "refine_factor": 5}).column("id")[0].as_py() == 7
ray.shutdown(); shutil.rmtree(d, ignore_errors=True)
print("ENV SMOKE OK")
