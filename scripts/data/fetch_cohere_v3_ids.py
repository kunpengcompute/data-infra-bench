#!/usr/bin/env python3
"""从 HF 固定版本只读 Cohere v3 的 `_id` 列，写出与 base.fbin / query.fbin 同序的附带文件。

存储机上的 fbin 只有向量；向量检索的库表还需要 `_id`（解析出 `article_id`、`para_idx`，过滤条件建在其上）。
本脚本按 `configs/vector/cohere_v3_fbin_rowmap.json` 列出的源分片（顺序、版本与 fbin 写出时相同），
逐个分片只读 `_id` 一列（按字节范围读取，不下载向量与正文），写成 `<out>/<语言>/<NNNN>.parquet`，
并核对：行数等于对照表；每行 `_id` 的语种等于分片目录名。全部完成后写 `<out>/ids_manifest.json`。

可断点续跑：已存在且行数正确的分片跳过。写出约 0.56 GB（2178 个分片，200,092,169 行）。

用法：
  python scripts/data/fetch_cohere_v3_ids.py --out <cohere_v3 目录>/ids [--workers 16]

须能访问 huggingface.co（或设 HF_ENDPOINT 指向镜像）；依赖 pyarrow、huggingface_hub。
产物与 base.fbin、query.fbin 放在同一目录（`ids/` 子目录），随之导入存储。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROWMAP = ROOT / "configs/vector/cohere_v3_fbin_rowmap.json"
MANIFEST = "ids_manifest.json"
ATTEMPTS = 5


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rows(path: Path) -> int | None:
    import pyarrow.parquet as pq
    try:
        return pq.ParquetFile(path).metadata.num_rows
    except Exception:          # 不完整或损坏：重取
        return None


def check_ids(ids, lang: str, expected_rows: int, label: str) -> None:
    """行数与每行语种（`<日期>.<语言>_<文章号>_<段落序号>`）。"""
    import pyarrow.compute as pc
    if len(ids) != expected_rows:
        raise ValueError(f"{label}: {len(ids)} 行，对照表为 {expected_rows}")
    if ids.null_count:
        raise ValueError(f"{label}: 有空 _id")
    ok = pc.match_substring_regex(ids, f"^[^.]+\\.{re.escape(lang)}_[0-9]+_[0-9]+$")
    bad = len(ids) - pc.sum(ok).as_py()
    if bad:
        first = ids.filter(pc.invert(ok))[0].as_py()
        raise ValueError(f"{label}: {bad} 行 _id 的语种不是 {lang}（如 {first}）")


def fetch_one(fs, repo: str, revision: str, file: str, rows: int, out: Path) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    dest = out / file
    if dest.is_file() and _rows(dest) == rows:
        return "skip"
    lang = file.split("/")[0]
    err = None
    for attempt in range(ATTEMPTS):
        try:
            with fs.open(f"datasets/{repo}@{revision}/{file}", "rb", block_size=1 << 20) as h:
                ids = pq.ParquetFile(h).read(columns=["_id"]).column("_id").combine_chunks()
            break
        except Exception as exc:       # 网络错误重试
            err = exc
            time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"{file}: 读取失败 {err}")
    check_ids(ids, lang, rows, file)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".parquet.part")
    pq.write_table(pa.table({"_id": ids}), part, compression="zstd")
    part.replace(dest)
    return "fetched"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="输出目录（cohere_v3 目录下的 ids/）")
    ap.add_argument("--rowmap", type=Path, default=ROWMAP)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit-files", type=int, default=None, help="只取前 N 个分片（试运行）")
    a = ap.parse_args(argv)

    from huggingface_hub import HfFileSystem

    rowmap = json.loads(a.rowmap.read_text(encoding="utf-8"))
    files = rowmap["files"][: a.limit_files] if a.limit_files else rowmap["files"]
    a.out.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    done = {"skip": 0, "fetched": 0}
    failed = []
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        futures = {pool.submit(fetch_one, fs, rowmap["repo"], rowmap["revision"], f, r, a.out): f for f, r in files}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                done[fut.result()] += 1
            except Exception as exc:
                failed.append(f"{futures[fut]}: {exc}")
            if i % 100 == 0 or i == len(files):
                print(f"[{i}/{len(files)}] 取得 {done['fetched']}，已有 {done['skip']}，失败 {len(failed)}，"
                      f"{time.time() - t0:.0f} s", flush=True)
    if failed:
        print("失败分片：\n" + "\n".join(failed), file=sys.stderr)
        return 1
    if a.limit_files:
        print("试运行完成（未写 ids_manifest.json）")
        return 0
    manifest = {
        "_doc": "Cohere v3 _id 附带文件：与 base.fbin、query.fbin 同序，按源分片存 <语言>/<NNNN>.parquet，只含 _id。"
                "由 scripts/data/fetch_cohere_v3_ids.py 从下列版本只读 _id 列写出。",
        "repo": rowmap["repo"], "revision": rowmap["revision"],
        "rowmap_sha256": _sha256(a.rowmap),
        "rows_total": sum(r for _, r in files),
        "files": [[f, r, _sha256(a.out / f)] for f, r in files],
    }
    (a.out / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成：{len(files)} 个分片，{manifest['rows_total']} 行，{a.out / MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
