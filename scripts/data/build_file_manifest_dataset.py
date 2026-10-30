#!/usr/bin/env python3
"""
Build a file_manifest JSONL from a downloaded raw media directory.

Metadata/path rows live in JSONL for file_manifest tasks and can be promoted to
canonical Lance with scripts/data/build_media_lance.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from paths import portable_data_path  # noqa: E402


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str | None:
    """文件内容 sha256(分块读,容忍大文件)。读失败返回 None。"""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for buf in iter(lambda: f.read(chunk), b""):
                h.update(buf)
        return h.hexdigest()
    except OSError:
        return None


EXTS = {
    "image": {".jpg", ".jpeg", ".png", ".bmp", ".webp"},
    "audio": {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"},
    "video": {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"},
    "pdf": {".pdf"},
}

MM_KEY = {
    "image": "images",
    "audio": "audios",
    "video": "videos",
    "pdf": "docs",
}


def _is_derived(p: Path) -> bool:
    """跳过媒体算子派生产物，避免把上一轮处理结果当新输入（污染输入集 + 文件名累加）。

    新版派生产物落在 .dj_derived/ 目录；旧版（已废弃）写回源目录、名字含 __audio_/__video_。
    """
    if ".dj_derived" in p.parts:
        return True
    name = p.name
    return "__audio_" in name or "__video_" in name


def main() -> None:
    ap = argparse.ArgumentParser(description="Build file_manifest JSONL from raw files")
    ap.add_argument("--kind", required=True, choices=sorted(EXTS))
    ap.add_argument("--source", required=True, help="Raw file or directory")
    ap.add_argument("--manifest", required=True, help="Output JSONL path")
    ap.add_argument("--limit", type=int, default=0, help="Max files; 0 means all")
    ap.add_argument("--no-hash", action="store_true",
                    help="不计算每文件 sha256(默认计算,用于跨机同源校验;超大数据集可关)")
    args = ap.parse_args()

    source = Path(args.source).expanduser().resolve()
    exts = EXTS[args.kind]
    if source.is_file():
        files = [source] if source.suffix.lower() in exts else []
    else:
        files = sorted(
            p for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in exts and not _is_derived(p)
        )
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"No {args.kind} files found under {source}")

    manifest = Path(args.manifest).expanduser().resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    mm_key = MM_KEY[args.kind]
    # 跨机同源指纹:记录每文件 bytes+sha256;rollup = sorted(sha256) 再 sha256(与文件顺序/路径无关,
    # 只反映内容集合)。两机各建后比 rollup 一眼看出是否同源,不同则按 basename/sha256 定位分歧。
    total_bytes = 0
    file_shas: list[str] = []
    with open(manifest, "w", encoding="utf-8") as f:
        for idx, path in enumerate(files):
            try:
                size = path.stat().st_size
            except OSError:
                size = None
            sha = None if args.no_hash else _sha256_file(path)
            if size:
                total_bytes += size
            if sha:
                file_shas.append(sha)
            obj = {
                "sample_id": f"{args.kind}_{idx:08d}",
                # 可移植：数据根下 → 相对路径(跨机通用,读取端 resolve_data_path 还原);根外保持绝对。
                "file_path": portable_data_path(path),
                "basename": path.name,
                "bytes": size,
                "sha256": sha,
                mm_key: [str(path)],
                "source_file": [str(path)],
                "text": "",
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    rollup = hashlib.sha256()
    for s in sorted(file_shas):
        rollup.update(s.encode())
    rollup_hex = rollup.hexdigest() if file_shas else None
    print(f"wrote {len(files)} rows -> {manifest}")
    print(f"[fingerprint] kind={args.kind} rows={len(files)} bytes={total_bytes} "
          f"hashed={len(file_shas)} content_rollup_sha256={rollup_hex}")


if __name__ == "__main__":
    main()
