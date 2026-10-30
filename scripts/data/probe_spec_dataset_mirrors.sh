#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Spec 数据集镜像探针 — 核对 scripts/data/download_datasets.py 所列数据源的可达性
#
# 两台远端机器(x86/ARM)各跑同一个脚本。默认只做轻量探针:
#   1. 记录环境、证书、工具状态
#   2. 通过 hf-mirror/HF API 列出 spec 原数据集文件清单
#   3. 写出 Markdown + JSON 报告
#   4. 给出 ModelScope/OpenDataLab/直链的可执行命令
#
# 默认不会下载大数据集。加 --download-s0 才下载可控小样本:
#   FineWeb-Edu 1 个 parquet、Mercity LAION subset 首个 parquet、FinePDFs 首个 parquet。
#
# 输入:
#   - conda env:  先 conda activate xarch
#   - repo root:  在仓库根目录运行
#   - 网络:       HF_ENDPOINT 默认 https://hf-mirror.com；可改为其他 HF 兼容镜像
#
# 输出:
#   $VOLC_DE_BENCH_ROOT/outputs/dataset_probe/<HOST>/logs/environment.txt
#   $VOLC_DE_BENCH_ROOT/outputs/dataset_probe/<HOST>/SPEC_DATASET_MIRROR_PROBE.md
#   $VOLC_DE_BENCH_ROOT/outputs/dataset_probe/<HOST>/spec_dataset_mirror_probe.json
#   $VOLC_DE_BENCH_ROOT/outputs/dataset_probe/<HOST>/logs/*.log
#
# 用法:
#   conda activate xarch
#   export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT/../de_bench
#   export HF_ENDPOINT=https://hf-mirror.com
#   # 若访问可信镜像时 TLS 校验失败，明确开启:
#   # export HF_INSECURE=1
#   cd <repo>
#   bash scripts/data/probe_spec_dataset_mirrors.sh
#
# 可选:
#   bash scripts/data/probe_spec_dataset_mirrors.sh --download-s0
#   bash scripts/data/probe_spec_dataset_mirrors.sh --probe-external
#   bash scripts/data/probe_spec_dataset_mirrors.sh --install-tools
# ============================================================

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/data/probe_spec_dataset_mirrors.sh [options]

Options:
  --download-s0       Download controlled S0 files for HF-backed datasets.
  --probe-external    Try ModelScope/OpenDataLab/official tiny probes where possible.
  --install-tools     Install missing huggingface_hub/modelscope/openxlab with Aliyun pip.
  --out-dir DIR       Output directory. Default: $VOLC_DE_BENCH_ROOT/outputs/dataset_probe/$HOST
  --help              Show this help.

Environment:
  VOLC_DE_BENCH_ROOT  Benchmark root. Default: repo/.de_bench
  HF_ENDPOINT         Default: https://hf-mirror.com
  HF_INSECURE         If 1, disable TLS verification only inside probe/download process.
  HF_MAX_WORKERS      HF download parallelism for S0 files. Default: 4
  VOLC_BENCH_HOST     Host label. Default: uname -m
  PYTHON              Python executable. Default: python3
USAGE
}

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
export VOLC_DE_BENCH_ROOT="${VOLC_DE_BENCH_ROOT:-$REPO_ROOT/.de_bench}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-10000}"
ARCH="$(uname -m)"
HOST="${VOLC_BENCH_HOST:-$ARCH}"
OUT_DIR="${OUT_DIR:-$VOLC_DE_BENCH_ROOT/outputs/dataset_probe/$HOST}"
RAW_ROOT="${RAW_ROOT:-$VOLC_DE_BENCH_ROOT/raw/spec_probe}"
DOWNLOAD_S0=0
PROBE_EXTERNAL=0
INSTALL_TOOLS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --download-s0)
      DOWNLOAD_S0=1; shift ;;
    --probe-external)
      PROBE_EXTERNAL=1; shift ;;
    --install-tools)
      INSTALL_TOOLS=1; shift ;;
    --out-dir)
      OUT_DIR="$2"; shift 2 ;;
    --help|-h)
      usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

LOG_DIR="$OUT_DIR/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR" "$RAW_ROOT"

log() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

run_log() {
  local label="$1"; shift
  log "STEP $label"
  if "$@" 2>&1 | tee "$LOG_DIR/$label.log"; then
    log "OK $label"
  else
    log "FAIL $label (see $LOG_DIR/$label.log)"
    return 1
  fi
}

if [[ "$INSTALL_TOOLS" == "1" ]]; then
  # pip 索引：默认阿里云 PyPI 镜像；设置 PIP_ARGS 覆盖（PIP_ARGS= 为空时使用 pip 默认索引）。
  if [[ -v PIP_ARGS ]]; then read -r -a PIP_ARGS <<< "$PIP_ARGS"; else PIP_ARGS=(-i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com); fi
  run_log install_hf "$PYTHON" -m pip install "${PIP_ARGS[@]}" "huggingface_hub[cli]"
  run_log install_modelscope "$PYTHON" -m pip install "${PIP_ARGS[@]}" modelscope || true
  run_log install_openxlab "$PYTHON" -m pip install "${PIP_ARGS[@]}" openxlab || true
fi

{
  echo "timestamp_utc=$(date -u +%Y%m%dT%H%M%SZ)"
  echo "host=$HOST arch=$ARCH hostname=$(hostname 2>/dev/null || echo unknown)"
  echo "repo_root=$REPO_ROOT"
  echo "git_sha=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "de_bench=$VOLC_DE_BENCH_ROOT"
  echo "out_dir=$OUT_DIR"
  echo "raw_root=$RAW_ROOT"
  echo "hf_endpoint=$HF_ENDPOINT"
  echo "hf_insecure=${HF_INSECURE:-0}"
  echo "hf_hub_download_timeout=$HF_HUB_DOWNLOAD_TIMEOUT"
  echo "download_s0=$DOWNLOAD_S0 probe_external=$PROBE_EXTERNAL install_tools=$INSTALL_TOOLS"
  echo "uname=$(uname -a)"
  "$PYTHON" --version
  "$PYTHON" - <<'PY'
for m in ["huggingface_hub", "requests", "modelscope", "openxlab"]:
    try:
        mod = __import__(m)
        print(f"{m}={getattr(mod, '__version__', 'importable')}")
    except Exception as e:
        print(f"{m}=MISSING ({type(e).__name__}: {e})")
PY
  for cmd in huggingface-cli modelscope openxlab curl; do
    if command -v "$cmd" >/dev/null 2>&1; then
      echo "$cmd=$(command -v "$cmd")"
    else
      echo "$cmd=MISSING"
    fi
  done
} | tee "$LOG_DIR/environment.txt"

run_log hf_spec_probe "$PYTHON" - \
  --out-json "$OUT_DIR/spec_dataset_mirror_probe.json" \
  --out-md "$OUT_DIR/SPEC_DATASET_MIRROR_PROBE.md" \
  --raw-root "$RAW_ROOT" \
  --download-s0 "$DOWNLOAD_S0" <<'PY'
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import time
from pathlib import Path


DATASETS = [
    {
        "use_case": "TXT-1",
        "name": "FineWeb-Edu sample",
        "repo": "HuggingFaceFW/fineweb-edu",
        "kind": "hf",
        "expected": "parquet text",
        "patterns": ["sample/10BT/*.parquet", "**/*.parquet"],
        "s0_patterns": ["sample/10BT/000_00000.parquet"],
        "raw_subdir": "fineweb_edu",
    },
    {
        "use_case": "TXT-2",
        "name": "RedPajama-V2",
        "repo": "togethercomputer/RedPajama-Data-V2",
        "kind": "hf",
        "expected": "text shards, very large",
        "patterns": ["**/*.parquet", "**/*.json.gz", "**/*.jsonl"],
        "s0_patterns": [],
        "raw_subdir": "redpajama_v2",
    },
    {
        "use_case": "TXT-2",
        "name": "C4 sample",
        "repo": "allenai/c4",
        "kind": "hf",
        "expected": "json.gz text",
        "patterns": ["en/*.json.gz", "**/*.json.gz"],
        "s0_patterns": [],
        "raw_subdir": "c4",
    },
    {
        "use_case": "VID-1",
        "name": "InternVid HF metadata",
        "repo": "OpenGVLab/InternVid",
        "kind": "hf",
        "expected": "jsonlines metadata; entity clips likely external/OpenDataLab",
        "patterns": ["**/*.jsonl", "**/*.json", "**/*.parquet", "**/*.mp4", "**/*.zip", "**/*.tar*"],
        "s0_patterns": [],
        "raw_subdir": "internvid_meta",
    },
    {
        "use_case": "VID-2",
        "name": "MSR-VTT HF candidate",
        "repo": "AlexZigma/msr-vtt",
        "kind": "hf",
        "expected": "candidate; must verify mp4/zip vs metadata",
        "patterns": ["**/*.mp4", "**/*.zip", "**/*.tar*", "**/*.json", "**/*.csv", "**/*.parquet"],
        "s0_patterns": [],
        "raw_subdir": "msrvtt_hf",
    },
    {
        "use_case": "IMG-1",
        "name": "Mercity LAION subset",
        "repo": "Mercity/laion-subset",
        "kind": "hf",
        "expected": "parquet with image/caption columns",
        "patterns": ["**/*.parquet", "**/*.jsonl", "**/*.zip"],
        "s0_patterns": [],
        "raw_subdir": "laion_subset_merity",
        "download_first_match": "**/*.parquet",
    },
    {
        "use_case": "IMG-1b",
        "name": "LAION-1M Lance (inline JPEG)",
        "repo": "lance-format/laion-1m",
        "kind": "hf",
        "expected": "Lance with inline JPEG bytes (image col) + caption + clip_emb; full ~171GB",
        "patterns": ["**/*.lance", "**/*.lance/**", "**/*.parquet", "**/*.json", "**/*.txt"],
        "s0_patterns": [],
        "raw_subdir": "laion1m_lance",
    },
    {
        "use_case": "IMG-2",
        "name": "MS COCO HF candidate",
        "repo": "phiyodr/coco2017",
        "kind": "hf",
        "expected": "jpg/zip entity files",
        "patterns": ["**/*.jpg", "**/*.jpeg", "**/*.zip", "**/*.json"],
        "s0_patterns": [],
        "raw_subdir": "coco2017_hf",
    },
    {
        "use_case": "PDF-1",
        "name": "FinePDFs",
        "repo": "HuggingFaceFW/finepdfs",
        "kind": "hf",
        "expected": "parquet/text; not necessarily raw PDF bytes",
        "patterns": ["**/*.parquet", "**/*.jsonl", "**/*.pdf"],
        "s0_patterns": [],
        "raw_subdir": "finepdfs",
        "download_first_match": "**/*.parquet",
    },
]


def match_any(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, pat) for pat in patterns)


def classify(files: list[str]) -> dict[str, int]:
    exts = {
        "parquet": (".parquet",),
        "json": (".json", ".jsonl", ".json.gz"),
        "image": (".jpg", ".jpeg", ".png", ".webp"),
        "audio": (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"),
        "video": (".mp4", ".mkv", ".mov", ".avi", ".webm"),
        "archive": (".zip", ".tar", ".tar.gz", ".tgz", ".gz"),
        "pdf": (".pdf",),
    }
    out = {k: 0 for k in exts}
    for f in files:
        lf = f.lower()
        for key, suffixes in exts.items():
            if lf.endswith(suffixes):
                out[key] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--download-s0", type=int, choices=[0, 1], default=0)
    args = ap.parse_args()

    # 离线开关会让 list_repo_files/snapshot_download 直接抛 OfflineModeIsEnabled
    # （ARM 上之前为模型离线加载持久化过 HF_HUB_OFFLINE）。探针必须联网，强制清掉。
    for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(_v, None)
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    insecure = os.environ.get("HF_INSECURE") == "1"
    raw_root = Path(args.raw_root)

    if insecure:
        # 可信镜像(hf-mirror)三层禁用 SSL 校验：ssl 默认上下文 + 环境变量 + 下方 get_session 补丁，
        # 覆盖 requests 与 httpx(hf_hub 1.x) 两条下载路径。仅对可信镜像使用。
        import ssl as _ssl
        try:
            _ssl._create_default_https_context = _ssl._create_unverified_context
        except Exception:
            pass
        os.environ["CURL_CA_BUNDLE"] = ""
        os.environ["REQUESTS_CA_BUNDLE"] = ""
        os.environ["REQUESTS_CA_BUNDLE"] = ""
        import ssl

        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE
        ssl._create_default_https_context = ssl._create_unverified_context
        try:
            import requests
            from requests.packages.urllib3.exceptions import InsecureRequestWarning

            requests.packages.urllib3.disable_warnings(InsecureRequestWarning)
        except Exception:
            requests = None  # type: ignore[assignment]

    try:
        import huggingface_hub
        from huggingface_hub import HfApi, snapshot_download
    except Exception as e:
        raise SystemExit(
            "huggingface_hub is required. Re-run with --install-tools or install huggingface_hub[cli]. "
            f"Import error: {type(e).__name__}: {e}"
        )

    if insecure:
        try:
            if requests is not None and hasattr(huggingface_hub, "configure_http_backend"):
                def backend_factory():
                    session = requests.Session()
                    session.verify = False
                    return session

                huggingface_hub.configure_http_backend(backend_factory=backend_factory)
            else:
                import huggingface_hub.utils._http as hf_http

                if hasattr(hf_http, "get_session"):
                    original_session = hf_http.get_session

                    def patched_session():
                        session = original_session()
                        session.verify = False
                        return session

                    hf_http.get_session = patched_session
        except Exception:
            pass

    api = HfApi(endpoint=endpoint)
    results = []
    for item in DATASETS:
        started = time.time()
        rec = {
            **item,
            "endpoint": endpoint,
            "status": "unknown",
            "error": None,
            "file_count": 0,
            "matched_count": 0,
            "matched_examples": [],
            "extension_counts": {},
            "downloaded": [],
            "elapsed_s": None,
        }
        try:
            files = list(api.list_repo_files(item["repo"], repo_type="dataset"))
            matches = [f for f in files if match_any(f, item["patterns"])]
            rec["status"] = "ok"
            rec["file_count"] = len(files)
            rec["matched_count"] = len(matches)
            rec["matched_examples"] = matches[:25]
            rec["extension_counts"] = classify(matches or files)
            if args.download_s0:
                local = raw_root / item["raw_subdir"]
                local.mkdir(parents=True, exist_ok=True)
                # canary：先下一个小元数据文件，验证真实 blob 下载（而非仅 API listing）能否工作。
                # 与数据 S0 分开记录，避免大文件失败掩盖"小文件其实能下"。
                canary = next(
                    (f for f in files if f in ("README.md", ".gitattributes", "dataset_infos.json")),
                    None,
                )
                if canary:
                    try:
                        snapshot_download(
                            repo_id=item["repo"], repo_type="dataset",
                            allow_patterns=[canary], local_dir=str(local), max_workers=1,
                        )
                        rec["canary"] = {"file": canary, "status": "ok"}
                    except Exception as ce:
                        rec["canary"] = {"file": canary, "status": "failed",
                                         "error": f"{type(ce).__name__}: {ce}"}
                patterns = list(item.get("s0_patterns") or [])
                first_match_pat = item.get("download_first_match")
                if first_match_pat:
                    first = next((f for f in matches if fnmatch.fnmatch(f, first_match_pat)), None)
                    if first:
                        patterns.append(first)
                if patterns:
                    snapshot_download(
                        repo_id=item["repo"],
                        repo_type="dataset",
                        allow_patterns=patterns,
                        local_dir=str(local),
                        max_workers=int(os.environ.get("HF_MAX_WORKERS", "4")),
                    )
                rec["downloaded"] = [str(p) for p in sorted(local.rglob("*")) if p.is_file()]
        except Exception as e:
            rec["status"] = "failed"
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["elapsed_s"] = round(time.time() - started, 3)
        results.append(rec)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Spec Dataset Mirror Probe",
        "",
        f"- HF endpoint: `{endpoint}`",
        f"- HF insecure: `{insecure}`",
        f"- download_s0: `{bool(args.download_s0)}`",
        "",
        "| 用例 | 数据集 | repo | status | matched | 实体迹象 | examples / error |",
        "|---|---|---|---|---:|---|---|",
    ]
    for r in results:
        counts = r.get("extension_counts") or {}
        entity = ", ".join(f"{k}={v}" for k, v in counts.items() if v) or "-"
        examples = r.get("error") or "<br>".join(r.get("matched_examples", [])[:5]) or "-"
        canary = r.get("canary") or {}
        if canary:
            cstr = f"canary[{canary.get('file', '-')}]={canary.get('status', '-')}"
            if canary.get("error"):
                cstr += f" ({canary['error'][:120]})"
            examples = cstr + "<br>" + examples
        lines.append(
            f"| {r['use_case']} | {r['name']} | `{r['repo']}` | {r['status']} | "
            f"{r['matched_count']} | {entity} | {examples} |"
        )
    lines.extend(
        [
            "",
            "## External Mirror Commands",
            "",
            "These are intentionally not run unless `--probe-external` is used, because some sources require login or may start large downloads.",
            "",
            "```bash",
            "openxlab dataset get --dataset-repo OpenDataLab/LibriSpeech --target-path \"$VOLC_DE_BENCH_ROOT/raw/librispeech\"",
            "openxlab dataset get --dataset-repo OpenDataLab/WenetSpeech --target-path \"$VOLC_DE_BENCH_ROOT/raw/wenetspeech\"",
            "openxlab dataset get --dataset-repo vd-foundation/InternVid-10M-FLT --target-path \"$VOLC_DE_BENCH_ROOT/raw/internvid_opendatalab\"",
            "openxlab dataset get --dataset-repo OpenDataLab/MSR-VTT --target-path \"$VOLC_DE_BENCH_ROOT/raw/msrvtt\"",
            "openxlab dataset get --dataset-repo OpenDataLab/nuScenes --target-path \"$VOLC_DE_BENCH_ROOT/raw/nuscenes\"",
            "modelscope download --dataset k2-fsa/LibriSpeech --local_dir \"$VOLC_DE_BENCH_ROOT/raw/librispeech_modelscope\"",
            "modelscope download --dataset AI-ModelScope/msr-vtt --local_dir \"$VOLC_DE_BENCH_ROOT/raw/msrvtt_modelscope\"",
            "modelscope download --dataset shaoxuan/nuScenes_mini --local_dir \"$VOLC_DE_BENCH_ROOT/raw/nuscenes_mini_modelscope\"",
            "curl -fI https://www.openslr.org/resources/12/test-clean.tar.gz",
            "curl -fI https://www.openslr.org/resources/121/WenetSpeech.json",
            "```",
            "",
            "## Downloaded S0 Files",
            "",
        ]
    )
    any_download = False
    for r in results:
        downloaded = r.get("downloaded") or []
        if downloaded:
            any_download = True
            lines.append(f"### {r['name']}")
            for path in downloaded[:50]:
                lines.append(f"- `{path}`")
    if not any_download:
        lines.append("_No files downloaded in this run._")

    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_json)
    print(args.out_md)


if __name__ == "__main__":
    main()
PY

if [[ "$DOWNLOAD_S0" == "1" ]]; then
  run_log s0_checksums bash -c '
set -euo pipefail
root="$1"
find "$root" -type f | sort | xargs -r sha256sum
' _ "$RAW_ROOT"
fi

if [[ "$PROBE_EXTERNAL" == "1" ]]; then
  {
    echo "# External Probe"
    echo
    echo "## Tool status"
    command -v openxlab >/dev/null 2>&1 && echo "openxlab=present" || echo "openxlab=missing"
    command -v modelscope >/dev/null 2>&1 && echo "modelscope=present" || echo "modelscope=missing"
    echo
    echo "## Official URL HEAD"
    curl -fI --max-time 20 https://www.openslr.org/resources/12/test-clean.tar.gz || true
  } 2>&1 | tee "$LOG_DIR/external_probe.log"
else
  log "External mirrors not executed. Use --probe-external after login/tool setup."
fi

log "DONE. Report: $OUT_DIR/SPEC_DATASET_MIRROR_PROBE.md"
log "DONE. JSON:   $OUT_DIR/spec_dataset_mirror_probe.json"
