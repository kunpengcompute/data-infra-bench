#!/usr/bin/env python3
"""Export/import portable media fixture bundles.

Use this to align media inputs across machines when existing manifests point to
different local files. The bundle contains the selected media bytes plus a
portable manifest template. Importing rewrites absolute file_path values for the
target VOLC_DE_BENCH_ROOT, then optionally rebuilds canonical Lance with
build_media_lance.py.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.data.build_file_manifest_dataset import MM_KEY, _sha256_file  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _safe_name(idx: int, path: Path, kind: str) -> str:
    return f"{kind}_{idx:08d}__{path.name}"


def _safe_extract(tf: tarfile.TarFile, dest: Path) -> None:
    root = dest.resolve()
    for member in tf.getmembers():
        target = (dest / member.name).resolve()
        if target != root and root not in target.parents:
            raise SystemExit(f"unsafe tar member path: {member.name}")
    tf.extractall(dest)


def export_bundle(args: argparse.Namespace) -> None:
    manifest = Path(args.manifest).expanduser().resolve()
    rows = _read_jsonl(manifest)
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"empty manifest: {manifest}")

    with tempfile.TemporaryDirectory(prefix="media_bundle_") as td:
        root = Path(td) / "bundle"
        files_dir = root / "files"
        files_dir.mkdir(parents=True)
        bundle_rows: list[dict] = []
        total_bytes = 0

        for idx, row in enumerate(rows):
            fp = row.get("file_path")
            if not fp:
                raise SystemExit(f"row {idx} missing file_path")
            src = Path(os.fspath(fp)).expanduser().resolve()
            if not src.is_file():
                raise SystemExit(f"row {idx} file_path not found: {src}")
            dst_name = _safe_name(idx, src, args.kind)
            dst = files_dir / dst_name
            shutil.copy2(src, dst)
            size = dst.stat().st_size
            sha = _sha256_file(dst)
            if not sha:
                raise SystemExit(f"cannot sha256 copied file: {dst}")
            total_bytes += size
            bundle_rows.append({
                "sample_id": f"{args.kind}_{idx:08d}",
                "bundle_rel_path": f"files/{dst_name}",
                "basename": src.name,
                "bytes": size,
                "sha256": sha,
                "text": row.get("text", ""),
            })

        meta = {
            "kind": args.kind,
            "source_dataset": args.source_dataset,
            "rows": len(bundle_rows),
            "total_bytes": total_bytes,
        }
        _write_jsonl(root / "manifest.bundle.jsonl", bundle_rows)
        with open(root / "bundle.meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        out = Path(args.out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w:gz") as tf:
            tf.add(root, arcname=".")
        print(f"[bundle] exported {len(bundle_rows)} {args.kind} files -> {out}")
        print(f"[bundle] source_dataset={args.source_dataset} bytes={total_bytes}")


def import_bundle(args: argparse.Namespace) -> None:
    bundle = Path(args.bundle).expanduser().resolve()
    fixture_root = Path(args.fixture_root).expanduser().resolve()
    out_dir = fixture_root / "fixtures" / "media" / args.kind / "aligned"
    files_dir = out_dir / "files"
    manifest_out = Path(args.manifest_out).expanduser().resolve() if args.manifest_out else (
        fixture_root / "fixtures" / "media" / f"{args.kind}_manifest.jsonl"
    )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    files_dir.mkdir(parents=True)

    with tempfile.TemporaryDirectory(prefix="media_bundle_import_") as td:
        unpack = Path(td)
        with tarfile.open(bundle, "r:gz") as tf:
            _safe_extract(tf, unpack)
        meta = json.load(open(unpack / "bundle.meta.json", encoding="utf-8"))
        if meta.get("kind") != args.kind:
            raise SystemExit(f"bundle kind={meta.get('kind')} does not match --kind {args.kind}")
        bundle_rows = _read_jsonl(unpack / "manifest.bundle.jsonl")
        mm_key = MM_KEY[args.kind]
        manifest_rows: list[dict] = []
        for idx, row in enumerate(bundle_rows):
            src = unpack / row["bundle_rel_path"]
            dst = files_dir / Path(row["bundle_rel_path"]).name
            shutil.copy2(src, dst)
            sha = _sha256_file(dst)
            if sha != row.get("sha256"):
                raise SystemExit(f"sha mismatch after import: {dst}")
            abs_path = str(dst)
            manifest_rows.append({
                "sample_id": row.get("sample_id") or f"{args.kind}_{idx:08d}",
                "file_path": abs_path,
                "basename": row.get("basename") or dst.name,
                "bytes": int(row["bytes"]),
                "sha256": sha,
                mm_key: [abs_path],
                "source_file": [abs_path],
                "text": row.get("text", ""),
            })

    _write_jsonl(manifest_out, manifest_rows)
    print(f"[bundle] imported files -> {files_dir}")
    print(f"[bundle] manifest -> {manifest_out}")
    print(f"[bundle] rows={len(manifest_rows)} source_dataset={meta.get('source_dataset')}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export/import portable media fixture bundles")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("export", help="export files referenced by a manifest into a portable tar.gz")
    ex.add_argument("--kind", required=True, choices=sorted(MM_KEY))
    ex.add_argument("--source-dataset", required=True)
    ex.add_argument("--manifest", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--limit", type=int, default=0)
    ex.set_defaults(func=export_bundle)

    im = sub.add_parser("import", help="import a portable bundle and rewrite a local manifest")
    im.add_argument("--kind", required=True, choices=sorted(MM_KEY))
    im.add_argument("--bundle", required=True)
    im.add_argument("--fixture-root", required=True)
    im.add_argument("--manifest-out")
    im.set_defaults(func=import_bundle)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
