#!/usr/bin/env python3
"""
建 canonical media Lance 表 + DJ JSONL mirror + mirror sidecar（T2/T3）。

阶段1 = **路径进 Lance**：Lance 存 file_path/rel_path + 元数据，媒体字节仍在磁盘，
算子按 file_path 打开真实文件（ffmpeg/cv2/DJ 硬约束，见
configs/ 下的验收配置）。
两条消费路径必须同源：
  - Daft 读 canonical Lance（read_lance）
  - DJ 读从**同一 Lance 行集合**导出的 JSONL mirror（dataset_path）
同源锚：同 input_fingerprint / row_count / checksum_rollup（mirror sidecar 记录并可校验）。

分层：
  - 纯行组装（discover_files / assemble_canonical_rows / stamp_input_fingerprint /
    build_mirror_rows）**不依赖 daft/lance/pyarrow**，用已单测的 runner.canonical_contract
    原语，可本地单测（tests/test_build_media_lance.py）。
  - Lance/JSONL 写盘（write_canonical_lance / write_jsonl_mirror）是 **I/O 边界**，
    lance/pyarrow 在函数内延迟 import；单测不覆盖，验收走
    canonical/media regression 与 golden full。

用法::

    # 推荐:从现有 file_manifest promote(复用 sha256/bytes,与 manifest 构造上同源)
    python scripts/data/build_media_lance.py \\
        --kind image --from-manifest $DE/fixtures/media/image_manifest.jsonl \\
        --fixture-root $DE --source-dataset laion_subset --split all \\
        --out-dir $DE/fixtures/canonical

    # 或:无现成 manifest 时从 raw 目录重新发现并哈希
    python scripts/data/build_media_lance.py \\
        --kind image --source $DE/raw/laion_subset \\
        --fixture-root $DE --source-dataset laion_subset --out-dir $DE/fixtures/canonical

输出::

    {out}/{source_dataset}_{kind}.lance/      # canonical Lance（Daft read_lance）
    {out}/{source_dataset}_{kind}.mirror.jsonl # DJ dataset_path
    {out}/{source_dataset}_{kind}.mirror.meta.json # 同源 sidecar（T14）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

# repo 根 = scripts/data/<this>.parents[2]（runner/ 与 scripts/ 都挂在根下）。
# 注意：不能用 parents[1]（那是 scripts/），否则脚本方式运行时 `from runner import` 找不到。
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from runner import canonical_contract as cc  # noqa: E402
# 复用现有 media 发现口径（扩展名 / 派生产物过滤 / 逐文件 sha256），保持与 file_manifest 一致
from scripts.data.build_file_manifest_dataset import (  # noqa: E402
    EXTS,
    MM_KEY,
    _is_derived,
    _sha256_file,
)


def discover_files(source: Path, kind: str, limit: int = 0) -> list[Path]:
    """按 kind 扩展名枚举源目录/文件，跳过派生产物，排序保证 sample_id 稳定。

    与 build_file_manifest_dataset.py 同口径（EXTS / _is_derived），使 canonical Lance
    与 file_manifest 从同一 raw 建出的行集合一致。
    """
    exts = EXTS[kind]
    if source.is_file():
        files = [source] if source.suffix.lower() in exts else []
    else:
        files = sorted(
            p for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in exts and not _is_derived(p)
        )
    if limit > 0:
        files = files[:limit]
    return files


def rows_from_manifest(
    manifest_rows: list[Mapping[str, Any]],
    *,
    kind: str,
    fixture_root: str | os.PathLike,
    source_dataset: str,
    split: str = "all",
) -> list[dict]:
    """现有 file_manifest 行 → canonical 契约行（promote，不重新哈希）。

    直接复用 manifest 已有的 file_path/sha256/bytes（build_file_manifest_dataset.py 产出），
    这样 canonical Lance 与现有 manifest **构造上同源**：canonical checksum_rollup 应与
    `check_media_parity.py --manifest <同一文件>` 打印的 rollup **逐字节相等**（全量）。
    保持 manifest 原始行序（sample_id 按序生成，稳定）。
    """
    root = os.path.abspath(os.fspath(fixture_root))
    rows: list[dict] = []
    for idx, m in enumerate(manifest_rows):
        fp = m.get("file_path")
        if not fp:
            continue
        abs_path = os.path.abspath(os.fspath(fp))
        path = Path(abs_path)
        sha = str(m.get("sha256") or "")
        if not sha:
            sha = _sha256_file(path) or ""
        if not sha:
            raise ValueError(f"missing sha256 and cannot hash file_path: {abs_path}")
        size_raw = m.get("bytes")
        if size_raw in (None, ""):
            try:
                size_raw = path.stat().st_size
            except OSError as e:
                raise ValueError(f"missing bytes and cannot stat file_path: {abs_path}") from e
        rows.append({
            "sample_id": f"{source_dataset}_{kind}_{idx:08d}",
            "source_dataset": source_dataset,
            "modality": kind,
            "file_path": abs_path,
            "rel_path": os.path.relpath(abs_path, root),
            "sha256": sha,
            "bytes": int(size_raw or 0),
            "split": split,
        })
    return rows


def assemble_canonical_rows(
    files: list[Path],
    *,
    kind: str,
    fixture_root: str | os.PathLike,
    source_dataset: str,
    split: str = "all",
    do_hash: bool = True,
) -> list[dict]:
    """文件列表 → canonical 契约行（**不含 input_fingerprint**，由 stamp 盖章）。

    每行满足 configs/input_contracts/canonical_lance_media.schema.json 的固定字段：
    sample_id / source_dataset / modality / file_path / rel_path / sha256 / bytes / split。
    rel_path = 相对 fixture_root（跨机只换 root，见 T13）；file_path = 入库时的解析绝对路径。
    """
    root = os.path.abspath(os.fspath(fixture_root))
    rows: list[dict] = []
    for idx, path in enumerate(files):
        abs_path = os.path.abspath(os.fspath(path))
        rel_path = os.path.relpath(abs_path, root)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        sha = (_sha256_file(path) if do_hash else None) or ""
        rows.append({
            "sample_id": f"{source_dataset}_{kind}_{idx:08d}",
            "source_dataset": source_dataset,
            "modality": kind,
            "file_path": abs_path,
            "rel_path": rel_path,
            "sha256": sha,
            "bytes": int(size),
            "split": split,
        })
    return rows


def stamp_input_fingerprint(rows: list[dict]) -> str:
    """整表指纹盖章（T12）：算一次 content_fingerprint，写到每行 input_fingerprint。

    返回指纹供 mirror sidecar / 日志使用。Daft 表与 DJ mirror 用同一行集合 → 同指纹。
    """
    fp = cc.content_fingerprint(rows)
    for r in rows:
        r["input_fingerprint"] = fp
    return fp


def build_mirror_rows(rows: list[dict], kind: str) -> list[dict]:
    """canonical 行 → DJ JSONL mirror 行。

    DJ 媒体 op 读多模态列表键（images/audios/videos/docs，见 build_file_manifest MM_KEY）。
    mirror 行 = canonical 全字段（保同源可追溯）+ DJ 消费所需的 mm_key 列表 + text 占位。
    """
    mm_key = MM_KEY[kind]
    mirror: list[dict] = []
    for r in rows:
        obj = {k: v for k, v in r.items() if k != "image_bytes"}  # blob 不进 JSONL mirror（DJ 按路径读）
        obj[mm_key] = [r["file_path"]]
        obj["source_file"] = [r["file_path"]]
        obj.setdefault("text", "")
        mirror.append(obj)
    return mirror


def attach_blob_bytes(rows: list[dict], *, byte_key: str = "image_bytes") -> list[dict]:
    """C1：把 file_path 的原始字节读进 `image_bytes` 列（image blob-in-Lance）。

    仅 image 用（小对象）；音视频不嵌 bytes（URI-in-Lance，见设计契约）。fingerprint/rollup
    仍锚 sha256/rel_path/bytes，不受 blob 列影响（同源锚不变）。
    """
    for r in rows:
        with open(r["file_path"], "rb") as f:
            r[byte_key] = f.read()
    return rows


def write_canonical_lance(lance_path: Path, rows: list[dict]) -> None:
    """写 canonical Lance（I/O 边界，lance/pyarrow 延迟 import；覆盖已有 dataset）。

    建库脚本只负责 materialize 输入契约，直接用 Lance 原生 writer，避免依赖
    Daft 执行层和 Daft 0.7.x 写 Lance API 的版本差异。
    """
    import lance
    import pyarrow as pa

    lance_path.parent.mkdir(parents=True, exist_ok=True)
    if lance_path.exists():
        import shutil
        shutil.rmtree(lance_path)
    lance.write_dataset(pa.Table.from_pylist(rows), str(lance_path), mode="overwrite")


def write_jsonl_mirror(jsonl_path: Path, mirror_rows: list[dict]) -> None:
    """写 DJ JSONL mirror（每行一个 JSON 对象，供 DJ dataset_path 读取）。"""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for o in mirror_rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _manifest_rollup(manifest_rows: list[Mapping[str, Any]]) -> tuple[str | None, int, int, int]:
    shas: list[str] = []
    existing = 0
    computed = 0
    missing = 0
    for r in manifest_rows:
        sha = r.get("sha256")
        if sha:
            shas.append(str(sha))
            existing += 1
            continue
        fp = r.get("file_path")
        if fp:
            sha = _sha256_file(Path(os.fspath(fp)))
            if sha:
                shas.append(sha)
                computed += 1
                continue
        missing += 1
    h = hashlib.sha256()
    for s in sorted(shas):
        h.update(s.encode())
    return (h.hexdigest() if shas else None), existing, computed, missing


def verify_written_outputs(
    *,
    lance_path: Path,
    jsonl_path: Path,
    meta_path: Path,
    manifest_path: Path | None = None,
) -> None:
    """读回 canonical Lance / mirror / sidecar，并验证同源锚。

    这是验收入口，避免在 shell 里粘贴 heredoc。失败时直接 SystemExit 非零。
    """
    import lance

    lance_rows = lance.dataset(str(lance_path)).to_table().to_pylist()
    mirror_rows = _read_jsonl(jsonl_path)
    with open(meta_path, encoding="utf-8") as f:
        sidecar = json.load(f)

    lance_fp = cc.content_fingerprint(lance_rows)
    lance_rollup = cc.checksum_rollup(lance_rows)
    errors = cc.check_lance_mirror_parity(lance_rows, mirror_rows, sidecar)

    print(f"[verify] lance_path={lance_path}", flush=True)
    print(f"[verify] mirror_path={jsonl_path}", flush=True)
    print(f"[verify] sidecar_path={meta_path}", flush=True)
    print(f"[verify] lance_rows={len(lance_rows)} mirror_rows={len(mirror_rows)}", flush=True)
    print(f"[verify] columns={sorted(lance_rows[0].keys()) if lance_rows else []}", flush=True)
    print(f"[verify] input_fingerprint={lance_fp}", flush=True)
    print(f"[verify] checksum_rollup={lance_rollup}", flush=True)
    print(f"[verify] parity_errors={errors}", flush=True)

    if not lance_rows:
        raise SystemExit("[verify][FAIL] no rows in Lance dataset")
    if errors:
        raise SystemExit("[verify][FAIL] Lance/mirror parity failed")

    if manifest_path is not None:
        manifest_rows = _read_jsonl(manifest_path)
        manifest_rollup, existing, computed, missing = _manifest_rollup(manifest_rows)
        print(f"[verify] manifest_path={manifest_path}", flush=True)
        print(f"[verify] manifest_rows={len(manifest_rows)} "
              f"manifest_hash_existing={existing} manifest_hash_computed={computed} "
              f"manifest_hash_missing={missing}", flush=True)
        print(f"[verify] manifest_rollup={manifest_rollup}", flush=True)
        print(f"[verify] rollup_equal={lance_rollup == manifest_rollup}", flush=True)
        if missing:
            raise SystemExit("[verify][FAIL] manifest has rows without sha256 and file_path could not be hashed")
        if lance_rollup != manifest_rollup:
            raise SystemExit("[verify][FAIL] canonical rollup != manifest rollup")

    print("[verify][PASS] canonical Lance + mirror are same-source", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build canonical media Lance + DJ JSONL mirror")
    ap.add_argument("--kind", required=True, choices=sorted(EXTS))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-manifest", help="从现有 file_manifest JSONL promote(复用其 sha256/bytes,"
                     "与 manifest 构造上同源;推荐)")
    src.add_argument("--source", help="从 raw 目录/文件重新发现并哈希(无现成 manifest 时用)")
    ap.add_argument("--fixture-root", required=True,
                    help="canonical fixture root（rel_path 相对它；跨机只换此值）")
    ap.add_argument("--source-dataset", required=True, help="来源数据集名，如 laion_subset")
    ap.add_argument("--split", default="all")
    ap.add_argument("--out-dir", required=True, help="输出目录（写 .lance/.mirror.jsonl/.meta.json）")
    ap.add_argument("--limit", type=int, default=0, help="最多文件数；0=全部（仅 --source 生效）")
    ap.add_argument("--no-hash", action="store_true", help="跳过逐文件 sha256（仅 --source；会削弱同源校验）")
    ap.add_argument("--verify", action="store_true",
                    help="写完后读回 Lance/mirror/sidecar 并验证同源；--from-manifest 时额外比对 manifest rollup")
    ap.add_argument("--blob", action="store_true",
                    help="C1 image blob-in-Lance：把图像字节嵌入 image_bytes 列（仅 image；音视频用 URI 不嵌）")
    args = ap.parse_args()
    if args.blob and args.kind != "image":
        raise SystemExit("--blob 仅支持 image（音视频按设计走 URI-in-Lance，不嵌 bytes）")

    if args.from_manifest:
        mp = Path(args.from_manifest).expanduser().resolve()
        if not mp.is_file():
            raise SystemExit(f"manifest not found: {mp}")
        manifest_rows = [json.loads(ln) for ln in open(mp, encoding="utf-8") if ln.strip()]
        rows = rows_from_manifest(
            manifest_rows, kind=args.kind, fixture_root=args.fixture_root,
            source_dataset=args.source_dataset, split=args.split,
        )
        if not rows:
            raise SystemExit(f"no usable rows (with file_path) in {mp}")
    else:
        source = Path(args.source).expanduser().resolve()
        files = discover_files(source, args.kind, args.limit)
        if not files:
            raise SystemExit(f"No {args.kind} files found under {source}")
        rows = assemble_canonical_rows(
            files, kind=args.kind, fixture_root=args.fixture_root,
            source_dataset=args.source_dataset, split=args.split, do_hash=not args.no_hash,
        )
    fp = stamp_input_fingerprint(rows)
    rollup = cc.checksum_rollup(rows)
    mirror_rows = build_mirror_rows(rows, args.kind)  # mirror 先建（不含 image_bytes）
    if args.blob:
        rows = attach_blob_bytes(rows)  # 仅 canonical Lance 侧嵌 bytes；fingerprint/rollup/mirror 不受影响

    out = Path(args.out_dir).expanduser().resolve()
    base = f"{args.source_dataset}_{args.kind}"
    lance_path = out / f"{base}.lance"
    jsonl_path = out / f"{base}.mirror.jsonl"
    meta_path = out / f"{base}.mirror.meta.json"

    write_canonical_lance(lance_path, rows)
    print(f"[canonical] wrote Lance {lance_path} rows={len(rows)}", flush=True)
    write_jsonl_mirror(jsonl_path, mirror_rows)
    print(f"[canonical] wrote JSONL mirror {jsonl_path}", flush=True)

    meta = cc.build_mirror_metadata(
        source_lance_path=lance_path, dataset_fingerprint=fp,
        row_count=len(rows), rollup=rollup,
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[canonical] wrote mirror sidecar {meta_path}", flush=True)
    print(f"[fingerprint] kind={args.kind} rows={len(rows)} "
          f"input_fingerprint={fp} checksum_rollup={rollup}", flush=True)

    if args.verify:
        verify_written_outputs(
            lance_path=lance_path,
            jsonl_path=jsonl_path,
            meta_path=meta_path,
            manifest_path=(Path(args.from_manifest).expanduser().resolve() if args.from_manifest else None),
        )


if __name__ == "__main__":
    main()
