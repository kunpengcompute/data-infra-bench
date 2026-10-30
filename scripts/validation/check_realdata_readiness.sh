#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
export VOLC_DE_BENCH_ROOT="${VOLC_DE_BENCH_ROOT:?set VOLC_DE_BENCH_ROOT to the de_bench data root}"
RAW="${RAW:-$VOLC_DE_BENCH_ROOT/raw}"
OUT="${OUT:-$VOLC_DE_BENCH_ROOT/outputs/realdata_readiness/$(uname -m)}"

mkdir -p "$OUT"

"$PYTHON" - "$RAW" "$OUT" <<'PY'
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

raw = Path(sys.argv[1])
out = Path(sys.argv[2])

expected = [
    ("FineWeb-Edu", "fineweb_edu", ["*.parquet"]),
    ("C4", "c4", ["*.json.gz"]),
    ("RedPajama-V2", "redpajama_v2", ["*.parquet"]),
    ("LibriSpeech", "librispeech", ["*.tar.gz"]),
    ("WenetSpeech4TTS", "wenetspeech4tts", ["*.tar.gz"]),
    ("MSR-VTT", "msrvtt", ["*.zip"]),
    ("Mercity-LAION", "laion_subset", ["*.parquet"]),
    ("MS-COCO", "coco2017", ["*.parquet"]),
    ("FinePDFs", "finepdfs_eng_Latn_10", ["*.parquet"]),
]


def files_for(root: Path, patterns: list[str]) -> list[Path]:
    if not root.exists():
        return []
    found: list[Path] = []
    for pat in patterns:
        found.extend(p for p in root.rglob(pat) if p.is_file() and not p.name.endswith(".part"))
    return sorted(set(found))


rows = []
for label, subdir, patterns in expected:
    root = raw / subdir
    files = files_for(root, patterns)
    nbytes = sum(p.stat().st_size for p in files)
    rows.append(
        {
            "dataset": label,
            "subdir": subdir,
            "status": "ok" if files else "missing",
            "files": len(files),
            "gb": nbytes / 1e9,
            "examples": [str(p.relative_to(raw)) for p in files[:3]],
        }
    )

download_reports = []
for p in sorted((raw.parent / "outputs").glob("download*/download.json")):
    try:
        download_reports.append({"path": str(p), "records": json.load(open(p, encoding="utf-8"))})
    except Exception as exc:
        download_reports.append({"path": str(p), "error": f"{type(exc).__name__}: {exc}"})

ready_text = bool(files_for(raw / "fineweb_edu", ["*.parquet"]))
ready_video = bool(files_for(raw / "msrvtt", ["*.zip"]))
ready_audio = bool(files_for(raw / "librispeech", ["*.tar.gz"]) or files_for(raw / "wenetspeech4tts", ["*.tar.gz"]))
ready_image = bool(files_for(raw / "laion_subset", ["*.parquet"]) or files_for(raw / "coco2017", ["*.parquet"]))

summary = {
    "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "host": os.uname().nodename,
    "arch": os.uname().machine,
    "raw": str(raw),
    "ready": {
        "text": ready_text,
        "audio": ready_audio,
        "video": ready_video,
        "image": ready_image,
        "cpu_min_matrix": ready_text and ready_audio and ready_video and ready_image,
    },
    "datasets": rows,
    "download_reports": download_reports,
}

out.mkdir(parents=True, exist_ok=True)
(out / "readiness.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

lines = [
    "# Real Data Readiness",
    "",
    f"- host: `{summary['host']}`",
    f"- arch: `{summary['arch']}`",
    f"- raw: `{raw}`",
    f"- cpu_min_matrix_ready: `{summary['ready']['cpu_min_matrix']}`",
    "",
    "| Dataset | Status | Files | GB | Examples |",
    "|---|---|---:|---:|---|",
]
for r in rows:
    examples = "<br>".join(f"`{x}`" for x in r["examples"]) if r["examples"] else "-"
    lines.append(f"| {r['dataset']} | {r['status']} | {r['files']} | {r['gb']:.2f} | {examples} |")

lines.extend(
    [
        "",
        "## Next Commands",
        "",
        "If text is ready:",
        "",
        "```bash",
        "export VOLC_DE_BENCH_ROOT=${VOLC_DE_BENCH_ROOT:?set VOLC_DE_BENCH_ROOT to the de_bench data root}",
        "export HF_ENDPOINT=https://hf-mirror.com",
        "TASK=pipeline_text_fineweb_full_min PROFILE_NAME=smoke ROUNDS=3 \\",
        "  bash scripts/pipelines/run_pipeline.sh",
        "```",
        "",
        "If `cpu_min_matrix_ready` is false, continue/resume dataset download first.",
        "",
    ]
)
(out / "README.md").write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
if not ready_text:
    raise SystemExit(1)
PY

echo "[readiness] report: $OUT/README.md"
