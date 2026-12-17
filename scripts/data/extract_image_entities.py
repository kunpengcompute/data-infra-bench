#!/usr/bin/env python3
"""
确认 / 抽取真实图片实体 -> image_manifest.jsonl。

业务口径：image CPU 算子（shape/aspect/blur/dedup/face）需要**可解码的真实图片字节**，
不是 URL。普通 LAION / COCO parquet 多为 URL 型（无 inline bytes），真实 inline JPEG
bytes 主要在 `lance-format/laion-1m`（Lance 数据集）。本脚本按优先级探测多个候选源，
用 cv2 解码校验确为真图后：

- `--probe-only`：只报告每个源是否有可解码的 inline 图片 bytes、可用张数、样本尺寸（不写盘）。
  对应 P1.5「图像先确认真实图片实体」——先确认有没有实体，再决定是否并入两机矩阵。
- 默认：抽取 `--limit` 张写入 `--out-dir` + 生成 `--manifest`
  （file_path / images / source_file），供 image task 当真实数据跑。

源优先级：laion1m_lance(lance) > coco2017(parquet) > laion_subset(parquet)。
任一源给出 >0 可解码图片即视为「确认到真实图片实体」。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterator

# 候选「图片字节列」名（优先按名取；取不到再扫所有列兜底）。
_PREFERRED_KEYS = ("image", "jpg", "jpeg", "png", "img", "image_bytes", "bytes", "content", "data")

# (子目录, 类型, glob 列表)；按列表顺序优先。
_SOURCES = [
    ("laion1m_lance", "lance", ["**/*.lance"]),
    ("coco2017", "parquet", ["**/*.parquet"]),
    ("laion_subset", "parquet", ["**/*.parquet"]),
]


def _as_bytes(v: object) -> bytes | None:
    """从单元格值里掏出原始字节：bytes / bytearray / memoryview / {'bytes': ...} 结构。"""
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    if isinstance(v, memoryview):
        return v.tobytes()
    if isinstance(v, dict):
        for k in ("bytes", "data", "content"):
            b = v.get(k)
            if isinstance(b, (bytes, bytearray, memoryview)):
                return bytes(b)
    return None


def _candidate_bytes(row: dict) -> Iterator[bytes]:
    """产出该行里所有候选图片字节：优先命名列，再兜底扫全列。"""
    seen_keys = []
    for k in _PREFERRED_KEYS:
        if k in row:
            b = _as_bytes(row[k])
            if b is not None:
                seen_keys.append(k)
                yield b
    for k, v in row.items():
        if k in seen_keys:
            continue
        b = _as_bytes(v)
        if b is not None:
            yield b


def _decode_dims(b: bytes):
    """cv2 解码校验：成功返回 (h, w)，失败/非图返回 None。"""
    if not b or len(b) < 64:
        return None
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(b, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
        return (int(img.shape[0]), int(img.shape[1]))
    except Exception:
        return None


def _iter_parquet_rows(files: list[Path], batch: int = 64) -> Iterator[dict]:
    import pyarrow.parquet as pq

    for pf_path in files:
        try:
            pf = pq.ParquetFile(pf_path)
        except Exception:
            continue
        for rb in pf.iter_batches(batch_size=batch):
            cols = rb.schema.names
            data = {name: rb.column(i).to_pylist() for i, name in enumerate(cols)}
            for idx in range(rb.num_rows):
                yield {k: v[idx] for k, v in data.items()}


def _find_lance_datasets(root: Path) -> list[Path]:
    """*.lance 是数据集目录（非内部 data 文件）；找不到目录则退回 root 本身试开。"""
    dirs = sorted({p for p in root.rglob("*.lance") if p.is_dir()})
    if dirs:
        return dirs
    return [root] if root.exists() else []


def _iter_lance_rows(ds_path: Path, batch: int = 64) -> Iterator[dict]:
    import lance

    ds = lance.dataset(str(ds_path))
    try:
        batches = ds.to_batches(batch_size=batch)
    except TypeError:
        batches = ds.scanner(batch_size=batch).to_batches()
    for rb in batches:
        cols = rb.schema.names
        data = {name: rb.column(i).to_pylist() for i, name in enumerate(cols)}
        for idx in range(rb.num_rows):
            yield {k: v[idx] for k, v in data.items()}


def _iter_source_rows(raw: Path, subdir: str, kind: str, globs: list[str]) -> Iterator[dict]:
    root = raw / subdir
    if not root.exists():
        return
    if kind == "lance":
        for ds_path in _find_lance_datasets(root):
            yield from _iter_lance_rows(ds_path)
    else:
        files: list[Path] = []
        for g in globs:
            files.extend(sorted(root.rglob(g.split("/")[-1])))
        files = sorted(set(p for p in files if p.is_file()))
        yield from _iter_parquet_rows(files)


def probe_source(raw: Path, subdir: str, kind: str, globs: list[str], scan_limit: int) -> dict:
    """扫一个源最多 scan_limit 行，统计可解码图片数 + 样本尺寸。"""
    root = raw / subdir
    decoded = 0
    sample_dims: list[tuple[int, int]] = []
    scanned = 0
    for row in _iter_source_rows(raw, subdir, kind, globs):
        scanned += 1
        for b in _candidate_bytes(row):
            dims = _decode_dims(b)
            if dims is not None:
                decoded += 1
                if len(sample_dims) < 3:
                    sample_dims.append(dims)
                break
        if scanned >= scan_limit:
            break
    return {
        "source": subdir,
        "kind": kind,
        "present": root.exists(),
        "scanned_rows": scanned,
        "decodable_images": decoded,
        "sample_dims": sample_dims,
    }


def extract(raw: Path, out_dir: Path, manifest: Path, limit: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[Path] = []
    for subdir, kind, globs in _SOURCES:
        if len(records) >= limit:
            break
        for row in _iter_source_rows(raw, subdir, kind, globs):
            for b in _candidate_bytes(row):
                if _decode_dims(b) is None:
                    continue
                p = out_dir / f"img_{len(records):06d}.jpg"
                p.write_bytes(b)
                records.append(p)
                break
            if len(records) >= limit:
                break
    if not records:
        if manifest.exists():
            manifest.unlink()
        print("NO_IMAGE_ENTITIES: 候选源均无可解码 inline 图片字节（多半 URL 型）；image 任务跳过。")
        return 0
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8") as f:
        for i, p in enumerate(records):
            f.write(json.dumps({
                "sample_id": f"image_real_{i:08d}",
                "file_path": str(p),
                "images": [str(p)],
                "source_file": [str(p)],
                "text": "",
            }, ensure_ascii=False) + "\n")
    print(f"IMAGE_ENTITIES_OK: {len(records)} 张真实图片 -> {manifest}")
    return len(records)


def main() -> None:
    ap = argparse.ArgumentParser(description="确认/抽取真实图片实体 -> image_manifest.jsonl")
    ap.add_argument("--raw", required=True, help="RAW_ROOT（含 laion1m_lance/coco2017/laion_subset 子目录）")
    ap.add_argument("--out-dir", help="抽取的图片落盘目录（非 probe-only 必填）")
    ap.add_argument("--manifest", help="输出 image_manifest.jsonl（非 probe-only 必填）")
    ap.add_argument("--limit", type=int, default=20, help="最多抽取张数；0 表示全部")
    ap.add_argument("--scan-limit", type=int, default=512, help="probe 每源最多扫描行数")
    ap.add_argument("--probe-only", action="store_true", help="只确认实体、不写盘")
    args = ap.parse_args()

    raw = Path(args.raw).expanduser().resolve()

    reports = [probe_source(raw, sub, kind, globs, args.scan_limit) for sub, kind, globs in _SOURCES]
    print("== image entity probe ==")
    any_real = False
    for r in reports:
        any_real = any_real or r["decodable_images"] > 0
        print(
            f"  [{r['source']}/{r['kind']}] present={r['present']} "
            f"scanned={r['scanned_rows']} decodable={r['decodable_images']} dims={r['sample_dims']}"
        )
    verdict = "CONFIRMED" if any_real else "NONE"
    print(f"== verdict: image real entities = {verdict} ==")

    if args.probe_only:
        sys.exit(0 if any_real else 2)

    if not args.out_dir or not args.manifest:
        sys.exit("非 --probe-only 模式需 --out-dir 与 --manifest")
    n = extract(raw, Path(args.out_dir).expanduser().resolve(), Path(args.manifest).expanduser().resolve(),
                args.limit if args.limit > 0 else 10**9)
    sys.exit(0 if n > 0 else 2)


if __name__ == "__main__":
    main()
