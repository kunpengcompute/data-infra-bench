#!/usr/bin/env bash
set -euo pipefail

# User-selected real dataset downloader.
#
# Intended terminal:
#   cd <repo> && git pull origin master && conda activate xarch
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
#   export HF_ENDPOINT=https://hf-mirror.com
#   bash scripts/data/download_user_selected_datasets.sh
#
# Estimate only:
#   bash scripts/data/download_user_selected_datasets.sh --estimate-only
# Smaller first-pass profile: shrink large groups to about 1/10-1/5 by file/split unit.
#   bash scripts/data/download_user_selected_datasets.sh --small24

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
export VOLC_DE_BENCH_ROOT="${VOLC_DE_BENCH_ROOT:?set VOLC_DE_BENCH_ROOT to the de_bench data root}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export RAW="${RAW:-$VOLC_DE_BENCH_ROOT/raw}"
export HF_CURL_MAX_TIME="${HF_CURL_MAX_TIME:-14400}"
export HF_CURL_RETRIES="${HF_CURL_RETRIES:-20}"
export USER_SELECTED_MAX_ATTEMPTS="${USER_SELECTED_MAX_ATTEMPTS:-3}"
export USER_SELECTED_HEAD_WORKERS="${USER_SELECTED_HEAD_WORKERS:-8}"

MODE="download"
PROFILE="user_selected"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --estimate-only)
      MODE="estimate"
      shift
      ;;
    --small24)
      PROFILE="small24"
      shift
      ;;
    --profile)
      PROFILE="${2:-}"
      shift 2
      ;;
    -h|--help)
      sed -n '1,32p' "$0"
      echo
      echo "usage: bash scripts/data/download_user_selected_datasets.sh [--small24] [--estimate-only]"
      exit 0
      ;;
    *)
      echo "usage: bash scripts/data/download_user_selected_datasets.sh [--small24] [--estimate-only]" >&2
      exit 2
      ;;
  esac
done

case "$PROFILE" in
  user_selected|small24) ;;
  *)
    echo "unsupported profile: $PROFILE (expected user_selected or small24)" >&2
    exit 2
    ;;
esac

if [[ -z "${OUT:-}" ]]; then
  if [[ "$PROFILE" == "small24" ]]; then
    export OUT="$VOLC_DE_BENCH_ROOT/outputs/download_small24"
  else
    export OUT="$VOLC_DE_BENCH_ROOT/outputs/download_user_selected"
  fi
else
  export OUT
fi
export USER_SELECTED_PROFILE="$PROFILE"

mkdir -p "$RAW" "$OUT"
echo "[user-selected] repo=$REPO_ROOT"
echo "[user-selected] profile=$PROFILE mode=$MODE raw=$RAW out=$OUT hf=$HF_ENDPOINT"
echo "[user-selected] group_attempts=$USER_SELECTED_MAX_ATTEMPTS hf_retries=$HF_CURL_RETRIES head_workers=$USER_SELECTED_HEAD_WORKERS"

"$PYTHON" - "$MODE" <<'PY'
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from fnmatch import fnmatch
from pathlib import Path

repo_root = Path.cwd()
sys.path.insert(0, str(repo_root / "scripts"))

from hf_snapshot_download import _PREFIX, _remote_size, download_one, list_repo_files  # noqa: E402
from download_datasets import _ms_list, url_download  # noqa: E402

MODE = sys.argv[1]
ESTIMATE_ONLY = MODE == "estimate"
PROFILE = os.environ.get("USER_SELECTED_PROFILE", "user_selected")
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
RAW = Path(os.environ["RAW"])
OUT = Path(os.environ["OUT"])
TIMEOUT = int(os.environ.get("HF_CURL_MAX_TIME", "14400"))
SPEED_MBPS = float(os.environ.get("DL_EST_MBPS", "0.6"))
MAX_ATTEMPTS = int(os.environ.get("USER_SELECTED_MAX_ATTEMPTS", "3"))
HEAD_WORKERS = int(os.environ.get("USER_SELECTED_HEAD_WORKERS", "8"))
META = {"README.md", ".gitattributes", "dataset_infos.json", "dataset_info.json"}

STATIC_HF_LISTS: dict[tuple[str, str], list[str]] = {
    (
        "HuggingFaceFW/fineweb-edu",
        "sample/10BT/*.parquet",
    ): [f"sample/10BT/{i:03d}_00000.parquet" for i in range(14)],
    (
        "togethercomputer/RedPajama-Data-V2",
        "sample/**/*.parquet",
    ): [
        f"sample/minhash/2023-06/{bucket:04d}/{lang}_{part}.minhash.parquet"
        for bucket in range(10)
        for lang in ("de", "en", "es", "fr", "it")
        for part in ("head", "middle")
    ],
    (
        "Mercity/laion-subset",
        "data/*.parquet",
    ): [f"data/train-{i:05d}-of-00009.parquet" for i in range(9)],
}


def hf_url(repo: str, path: str) -> str:
    return f"{HF_ENDPOINT}/{_PREFIX['dataset']}{repo}/resolve/main/{path}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def eta(nbytes: int) -> str:
    if nbytes <= 0:
        return "-"
    sec = nbytes / (SPEED_MBPS * 1e6)
    if sec < 3600:
        return f"{sec / 60:.0f}min"
    if sec < 86400:
        return f"{sec / 3600:.1f}h"
    return f"{sec / 86400:.1f}d"


def hf_list(repo: str, pattern: str) -> list[str]:
    static = STATIC_HF_LISTS.get((repo, pattern))
    if static:
        print(f"[select] static hf repo={repo} pattern={pattern} files={len(static)}", flush=True)
        return static
    print(f"[select] list hf repo={repo} pattern={pattern}", flush=True)
    files = list_repo_files(repo, "dataset", "main", HF_ENDPOINT)
    selected = sorted(
        f for f in files
        if fnmatch(f, pattern)
        and Path(f).name not in META
        and not f.lower().endswith(".md")
    )
    print(f"[select] matched {len(selected)} files for {repo} {pattern}", flush=True)
    return selected


def sizes_for(repo: str, files: list[str]) -> dict[str, int]:
    out = {}
    if not files:
        return out
    print(f"[estimate] HEAD {repo}: {len(files)} files with {HEAD_WORKERS} workers", flush=True)
    with ThreadPoolExecutor(max_workers=HEAD_WORKERS) as ex:
        futs = {ex.submit(_remote_size, hf_url(repo, f)): f for f in files}
        for idx, fut in enumerate(as_completed(futs), 1):
            f = futs[fut]
            try:
                out[f] = fut.result() or 0
            except Exception:
                out[f] = 0
            if idx == 1 or idx % 20 == 0 or idx == len(files):
                print(f"[estimate] HEAD done {repo}: {idx}/{len(files)}", flush=True)
    return out


def download_hf_group(label: str, repo: str, files: list[str], subdir: str) -> dict:
    rec = {"label": label, "source": repo, "subdir": subdir, "files": [], "status": "ok"}
    if not files:
        rec["status"] = "no_file"
        return rec
    out_dir = RAW / subdir
    for path in files:
        p, st, sz = download_one(repo, "dataset", "main", path, str(out_dir), HF_ENDPOINT, TIMEOUT)
        entry = {"file": p, "status": st, "bytes": sz}
        if st in ("ok", "exists"):
            entry["sha256"] = sha256_file(out_dir / p)
        else:
            rec["status"] = "partial"
        rec["files"].append(entry)
        print(f"[user-selected] {label}: {st} {p} {sz / 1e9:.2f}GB", flush=True)
    return rec


def download_url_group(label: str, urls: list[str], subdir: str) -> dict:
    rec = {"label": label, "source": "url", "subdir": subdir, "files": [], "status": "ok"}
    out_dir = RAW / subdir
    for url in urls:
        dst = out_dir / Path(url).name
        st, sz = url_download(url, dst, TIMEOUT)
        entry = {"file": url, "status": st, "bytes": sz}
        if st in ("ok", "exists"):
            entry["sha256"] = sha256_file(dst)
        else:
            rec["status"] = "partial"
        rec["files"].append(entry)
        print(f"[user-selected] {label}: {st} {url} {sz / 1e9:.2f}GB", flush=True)
    return rec


def ms_files(owner: str, name: str, prefix: str, limit: int) -> list[tuple[str, int]]:
    print(f"[select] list ModelScope dataset={owner}/{name} prefix={prefix}", flush=True)
    files = _ms_list(owner, name, TIMEOUT)
    picked = [
        (p, s) for p, s in files
        if p.startswith(prefix)
        and p.lower().endswith(".tar.gz")
        and Path(p).name not in META
    ]
    picked.sort()
    selected = picked[:limit]
    print(f"[select] matched {len(picked)} ModelScope files, selected {len(selected)}", flush=True)
    return selected


def download_ms_group(label: str, dataset: str, files: list[tuple[str, int]], subdir: str) -> dict:
    owner, name = dataset.split("/", 1)
    rec = {"label": label, "source": dataset, "subdir": subdir, "files": [], "status": "ok"}
    if not files:
        rec["status"] = "no_file"
        return rec
    out_dir = RAW / subdir
    for path, listed_size in files:
        url = (
            f"https://modelscope.cn/api/v1/datasets/{owner}/{name}/repo"
            f"?Revision=master&FilePath={path}"
        )
        dst = out_dir / Path(path).name
        st, sz = url_download(url, dst, TIMEOUT)
        entry = {"file": path, "status": st, "bytes": sz, "listed_bytes": listed_size}
        if st in ("ok", "exists"):
            entry["sha256"] = sha256_file(dst)
        else:
            rec["status"] = "partial"
        rec["files"].append(entry)
        print(f"[user-selected] {label}: {st} {path} {sz / 1e9:.2f}GB", flush=True)
    return rec


def build_selection() -> list[dict]:
    selection: list[dict] = []

    print(f"[select] building profile={PROFILE} file list", flush=True)
    small24 = PROFILE == "small24"

    fineweb_files = hf_list("HuggingFaceFW/fineweb-edu", "sample/10BT/*.parquet")
    selection.append({
        "kind": "hf",
        "label": "FineWeb-Edu 10BT 2 shards" if small24 else "FineWeb-Edu 10BT 14 shards",
        "repo": "HuggingFaceFW/fineweb-edu",
        "files": fineweb_files[:2] if small24 else fineweb_files,
        "subdir": "fineweb_edu",
    })

    selection.append({
        "kind": "hf",
        "label": "C4 en first 10 shards" if small24 else "C4 en first 100 shards",
        "repo": "allenai/c4",
        "files": [f"en/c4-train.{i:05d}-of-01024.json.gz" for i in range(10 if small24 else 100)],
        "subdir": "c4",
    })

    rp_repo = "togethercomputer/RedPajama-Data-V2"
    rp_files = [f for f in hf_list(rp_repo, "sample/**/*.parquet") if "/duplicates/" not in f]
    rp_candidates = rp_files[:40] if small24 else rp_files
    rp_sizes = sizes_for(rp_repo, rp_candidates)
    rp_picked, rp_total = [], 0
    if small24:
        for f in rp_candidates:
            sz = rp_sizes.get(f, 0)
            if sz > 0:
                rp_picked.append(f)
                rp_total += sz
    else:
        for f in rp_files:
            sz = rp_sizes.get(f, 0)
            if sz <= 0:
                continue
            if rp_picked and rp_total + sz > 10 * 1024**3:
                break
            rp_picked.append(f)
            rp_total += sz
    print(f"[select] RedPajama picked {len(rp_picked)} files {rp_total / 1e9:.2f}GB", flush=True)
    selection.append({
        "kind": "hf",
        "label": "RedPajama-V2 sample first 40 shards" if small24 else "RedPajama-V2 sample available up to 10GB target",
        "repo": rp_repo,
        "files": rp_picked,
        "sizes": {f: rp_sizes.get(f, 0) for f in rp_picked},
        "subdir": "redpajama_v2",
    })

    selection.append({
        "kind": "url",
        "label": "LibriSpeech test-clean" if small24 else "LibriSpeech train-clean-360",
        "urls": [
            "https://www.openslr.org/resources/12/test-clean.tar.gz"
            if small24 else
            "https://www.openslr.org/resources/12/train-clean-360.tar.gz"
        ],
        "subdir": "librispeech",
    })

    wenet_files = ms_files("dukguo", "WenetSpeech4TTS", "Premium/", 10)
    selection.append({
        "kind": "ms",
        "label": "WenetSpeech4TTS Premium 2 shards" if small24 else "WenetSpeech4TTS Premium 10 shards",
        "dataset": "dukguo/WenetSpeech4TTS",
        "files": wenet_files[:2] if small24 else wenet_files,
        "subdir": "wenetspeech4tts",
    })

    msrvtt_files = hf_list("AlexZigma/msr-vtt", "data/*")
    selection.append({
        "kind": "hf",
        "label": "MSR-VTT test videos" if small24 else "MSR-VTT data full",
        "repo": "AlexZigma/msr-vtt",
        "files": [f for f in msrvtt_files if f == "data/test_videos.zip"] if small24 else msrvtt_files,
        "subdir": "msrvtt",
    })

    laion_files = hf_list("Mercity/laion-subset", "data/*.parquet")
    selection.append({
        "kind": "hf",
        "label": "Mercity-LAION 2 shards" if small24 else "Mercity-LAION all 9 shards",
        "repo": "Mercity/laion-subset",
        "files": laion_files[:2] if small24 else laion_files,
        "subdir": "laion_subset",
    })

    selection.append({
        "kind": "hf",
        "label": "MS-COCO phiyodr all parquet",
        "repo": "phiyodr/coco2017",
        "files": hf_list("phiyodr/coco2017", "**/*.parquet"),
        "subdir": "coco2017",
    })

    pdf_repo = "HuggingFaceFW/finepdfs"
    pdf_all = list_repo_files(pdf_repo, "dataset", "main", HF_ENDPOINT)
    pdf_files = []
    for pattern in ("**/eng_Latn/**/*.parquet", "**/eng_Latn*.parquet", "eng_Latn/**/*.parquet", "data/eng_Latn/*.parquet"):
        pdf_files = sorted(f for f in pdf_all if fnmatch(f, pattern))
        if pdf_files:
            break
    selection.append({
        "kind": "hf",
        "label": "FinePDFs eng_Latn first 2 shards" if small24 else "FinePDFs eng_Latn first 10 shards",
        "repo": pdf_repo,
        "files": pdf_files[:2] if small24 else pdf_files[:10],
        "subdir": "finepdfs_eng_Latn_10",
    })

    return selection


def estimate_selection(selection: list[dict]) -> list[dict]:
    rows = []
    for item in selection:
        if item["kind"] == "hf":
            sizes = item.get("sizes") or sizes_for(item["repo"], item["files"])
            total = sum(sizes.values())
            rows.append({**item, "count": len(item["files"]), "bytes": total, "eta": eta(total)})
        elif item["kind"] == "url":
            total = sum(_remote_size(u) or 0 for u in item["urls"])
            rows.append({**item, "count": len(item["urls"]), "bytes": total, "eta": eta(total)})
        else:
            total = sum(s for _, s in item["files"])
            rows.append({**item, "count": len(item["files"]), "bytes": total, "eta": eta(total)})
    return rows


def write_estimate(rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    total = sum(r["bytes"] for r in rows)
    lines = [
        "# User Selected Dataset Estimate",
        "",
        f"- profile: `{PROFILE}`",
        f"- HF endpoint: `{HF_ENDPOINT}`",
        f"- raw: `{RAW}`",
        f"- assumed speed: `{SPEED_MBPS} MB/s`",
        "",
        "| Dataset | Files | GB | ETA |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['label']} | {r['count']} | {r['bytes'] / 1e9:.2f} | {r['eta']} |")
        print(f"[estimate] {r['label']}: {r['count']} files {r['bytes'] / 1e9:.2f}GB ETA {r['eta']}", flush=True)
    lines.append(f"| **TOTAL** |  | **{total / 1e9:.2f}** | **{eta(total)}** |")
    (OUT / "ESTIMATE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "estimate.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[estimate] total {total / 1e9:.2f}GB ETA {eta(total)}")
    print(f"[estimate] report {OUT / 'ESTIMATE.md'}")


def write_download_report(records: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    host = os.environ.get("VOLC_BENCH_HOST") or os.uname().machine
    total = sum(f.get("bytes", 0) for r in records for f in r.get("files", []))
    lines = [
        f"# User Selected Dataset Download — {host}",
        "",
        f"- profile: `{PROFILE}`",
        f"- HF endpoint: `{HF_ENDPOINT}`",
        f"- raw: `{RAW}`",
        f"- time UTC: `{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}`",
        "",
        "| Dataset | Status | Files | GB | First sha256[:12] |",
        "|---|---|---:|---:|---|",
    ]
    sha_lines = []
    for r in records:
        files = r.get("files", [])
        gb = sum(f.get("bytes", 0) for f in files) / 1e9
        first_sha = next((f.get("sha256", "")[:12] for f in files if f.get("sha256")), "")
        lines.append(f"| {r['label']} | {r['status']} | {len(files)} | {gb:.2f} | `{first_sha}` |")
        for f in files:
            if f.get("sha256"):
                sha_lines.append(f"{f['sha256']}  {r['subdir']}/{f['file']}")
    lines.append(f"| **TOTAL** |  |  | **{total / 1e9:.2f}** |  |")
    (OUT / "DOWNLOAD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "download.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(sorted(sha_lines)) + "\n", encoding="utf-8")
    with (OUT / "DU_SUMMARY.txt").open("w", encoding="utf-8") as f:
        subprocess.run(["bash", "-lc", f"du -sh {RAW}/*"], stdout=f, stderr=subprocess.STDOUT)
    print(f"[user-selected] report {OUT / 'DOWNLOAD.md'}")
    print(f"[user-selected] checksum {OUT / 'SHA256SUMS.txt'}")


def validate_selection(selection: list[dict]) -> None:
    missing = [item["label"] for item in selection if not (item.get("files") or item.get("urls"))]
    if missing:
        raise SystemExit("[user-selected] no files selected for: " + ", ".join(missing))
    fw = next(i for i in selection if i["label"].startswith("FineWeb"))
    expected_fw = 2 if PROFILE == "small24" else 14
    if len(fw["files"]) != expected_fw:
        raise SystemExit(f"[user-selected] FineWeb expected {expected_fw} shards, got {len(fw['files'])}")
    c4 = next(i for i in selection if i["label"].startswith("C4"))
    expected_c4 = 10 if PROFILE == "small24" else 100
    if len(c4["files"]) != expected_c4:
        raise SystemExit(f"[user-selected] C4 expected {expected_c4} shards, got {len(c4['files'])}")
    ws = next(i for i in selection if i["label"].startswith("WenetSpeech4TTS"))
    expected_ws = 2 if PROFILE == "small24" else 10
    if len(ws["files"]) != expected_ws:
        raise SystemExit(f"[user-selected] WenetSpeech4TTS Premium expected {expected_ws} shards, got {len(ws['files'])}")
    pdf = next(i for i in selection if i["label"].startswith("FinePDFs"))
    expected_pdf = 2 if PROFILE == "small24" else 10
    if len(pdf["files"]) != expected_pdf:
        raise SystemExit(f"[user-selected] FinePDFs eng_Latn expected {expected_pdf} shards, got {len(pdf['files'])}")


def run_download_item(item: dict, attempt: int) -> dict:
    print(f"\n[user-selected] START attempt={attempt}/{MAX_ATTEMPTS} {item['label']}", flush=True)
    try:
        if item["kind"] == "hf":
            rec = download_hf_group(item["label"], item["repo"], item["files"], item["subdir"])
        elif item["kind"] == "url":
            rec = download_url_group(item["label"], item["urls"], item["subdir"])
        else:
            rec = download_ms_group(item["label"], item["dataset"], item["files"], item["subdir"])
        rec["attempt"] = attempt
        return rec
    except Exception as exc:
        print(f"[user-selected] ERROR {item['label']}: {type(exc).__name__}: {exc}", flush=True)
        return {
            "label": item["label"],
            "source": item.get("repo") or item.get("dataset") or "url",
            "subdir": item.get("subdir", ""),
            "files": [],
            "status": "error",
            "attempt": attempt,
            "error": f"{type(exc).__name__}: {exc}",
        }


selection = build_selection()
validate_selection(selection)
if ESTIMATE_ONLY:
    write_estimate(estimate_selection(selection))
    raise SystemExit(0)

latest: dict[str, dict] = {}
remaining = list(selection)
for attempt in range(1, MAX_ATTEMPTS + 1):
    if not remaining:
        break
    print(f"\n[user-selected] attempt {attempt}/{MAX_ATTEMPTS}: {len(remaining)} dataset groups", flush=True)
    next_remaining = []
    for item in remaining:
        rec = run_download_item(item, attempt)
        latest[item["label"]] = rec
        if rec.get("status") == "ok":
            continue
        print(f"[user-selected] will retry later: {item['label']} status={rec.get('status')}", flush=True)
        next_remaining.append(item)
    remaining = next_remaining

records = [latest[item["label"]] for item in selection if item["label"] in latest]

bad = [r for r in records if r.get("status") not in ("ok",)]
write_download_report(records)
if bad:
    (OUT / "FAILED_DATASETS.txt").write_text(
        "\n".join(f"{r['label']}\t{r.get('status')}\t{r.get('error', '')}" for r in bad) + "\n",
        encoding="utf-8",
    )
    raise SystemExit("[user-selected] failed or partial datasets: " + ", ".join(r["label"] for r in bad))
PY

echo "[user-selected] done"
