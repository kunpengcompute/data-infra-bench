#!/usr/bin/env python3
"""
生成可复现的媒体 fixture（短视频 / 短音频）+ manifest JSONL。

manifest 每行同时含：
- "file_path": **相对数据根**路径（可移植，跨机通用；根外文件保持绝对）—— 供 Daft file_manifest 读取，
  读取端 input_loader 按各机 $VOLC_DE_BENCH_ROOT 还原
- "videos"/"audios": [绝对路径] —— 供 DataJuicer 多模态（video_key/audio_key）读取
- "source_file": [绝对路径] —— 与 DJ 媒体 mapper 的 source_file 更新逻辑对齐
- "text": ""              —— DJ text_keys 占位，避免缺字段

用法：
    python scripts/data/build_media_fixture.py --kind video --count 20 \
        --out-dir fixtures/media/videos --manifest fixtures/media/video_manifest.jsonl
    python scripts/data/build_media_fixture.py --kind audio --count 20 \
        --out-dir fixtures/media/audios --manifest fixtures/media/audio_manifest.jsonl

依赖：PATH 中的 ffmpeg（静态包亦可，见 docs/ops/INSTALL_DEPLOY.md）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from paths import portable_data_path  # noqa: E402


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        sys.exit("ffmpeg not found on PATH; install static ffmpeg first (see BENCHMARK_FULL §5).")
    return exe


def _gen_video(ffmpeg: str, out: Path, idx: int, seconds: float) -> None:
    # testsrc 视频 + sine 音轨，便于 resize/extract_frames/split_scene/去音轨等算子有真实负载
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=640x480:rate=15",
        "-f", "lavfi", "-i", f"sine=frequency={220 + idx % 6 * 110}:duration={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _gen_audio(ffmpeg: str, out: Path, idx: int, seconds: float) -> None:
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"sine=frequency={220 + idx % 6 * 110}:duration={seconds}",
        "-ac", "1", "-ar", "16000", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate reproducible media fixtures + manifest")
    ap.add_argument("--kind", required=True, choices=["video", "audio"])
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()

    ffmpeg = _ffmpeg()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest).resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)

    ext = "mp4" if args.kind == "video" else "wav"
    mm_key = "videos" if args.kind == "video" else "audios"

    rows = []
    for i in range(args.count):
        path = out_dir / f"sample_{i:03d}.{ext}"
        if not path.exists():
            if args.kind == "video":
                _gen_video(ffmpeg, path, i, args.seconds)
            else:
                _gen_audio(ffmpeg, path, i, args.seconds)
        rows.append(
            {
                "file_path": portable_data_path(path),  # 可移植:数据根下→相对(跨机),根外→绝对
                mm_key: [str(path)],
                "source_file": [str(path)],
                "text": "",
            }
        )

    with open(manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"generated {len(rows)} {args.kind} files -> {out_dir}")
    print(f"manifest -> {manifest}")


if __name__ == "__main__":
    main()
