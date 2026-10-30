#!/usr/bin/env python3
"""真实数据采集 — 把 spec 数据集下到本地（支持 S0 子集 / 全量两档）。

模式：
  默认（S0 子集）：每数据集取「够跑 pipeline 的最小真实单元」（1 个 parquet 分片 / 一个 split）。
  `--full`        ：下完整数据集（full_glob / full_urls / 全部 prefer_ext 文件）。
  `--estimate-only`：只列文件 + 估总大小/耗时，**不下载**——下全量前先看清体量。

源类型：hf（hf-mirror /resolve/）、url（OpenSLR 等直链）、ms（ModelScope 文件API，免登录）。
全部复用 curl 断点续传 + 远端 size 校验（截断自动重下），单个数据集失败不影响其他。

⚠️ 在 ~0.6MB/s 下，部分数据集「全量」是 TB 级、物理上下不完——见各 spec 的 full_note 标注，
   或先 `--estimate-only` 看 ETA。**全量前务必先 estimate。**
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_snapshot_download import (  # noqa: E402
    _PREFIX, _RESUMABLE, _remote_size, download_one, list_repo_files,
)

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
_META = {"README.md", ".gitattributes", "dataset_infos.json", "dataset_info.json"}
_SPEED = float(os.environ.get("DL_EST_MBPS", "0.6"))  # 估算 ETA 用的吞吐(MB/s)，实测约 0.6

# kind: hf / url / ms。
#   S0 取法：files(显式) | pick(列举挑最小) | ms_pick | urls(直链备选,取首个成功)。
#   全量取法：full_glob(hf 全部匹配) | full_urls(url 全部分片) | ms 用 prefer_ext 全量。
#   full_note：全量体量与可行性标注（汇报/决策用）。
SPECS = [
    {"uc": "TXT-1", "name": "FineWeb-Edu", "kind": "hf", "repo": "HuggingFaceFW/fineweb-edu",
     "sub": "fineweb_edu", "files": ["sample/10BT/000_00000.parquet"],
     "full_glob": "sample/10BT/*.parquet",
     "full_note": "10BT sample 全量 ~28GB(~13h) 可行；整库(全CC)TB级不取"},
    {"uc": "TXT-2", "name": "C4", "kind": "hf", "repo": "allenai/c4",
     "sub": "c4", "files": ["en/c4-train.00000-of-01024.json.gz"],
     "full_glob": "en/*.json.gz",
     "full_note": "⚠️en 全量 ~305GB(~6天) 不现实——建议只取若干分片"},
    {"uc": "TXT-2", "name": "RedPajama-V2", "kind": "hf", "repo": "togethercomputer/RedPajama-Data-V2",
     "sub": "redpajama_v2", "pick": {"glob": "sample/**/*.parquet", "n": 3, "max_mb": 200},
     "full_glob": "sample/**/*.parquet",
     "full_note": "sample 子集全量 ~数GB 可行；整库 TB 级不取"},
    {"uc": "AUD-1", "name": "LibriSpeech", "kind": "url", "sub": "librispeech",
     "urls": ["https://www.openslr.org/resources/12/test-clean.tar.gz",
              "https://openslr.elda.org/resources/12/test-clean.tar.gz"],
     "full_urls": ["https://www.openslr.org/resources/12/dev-clean.tar.gz",
                   "https://www.openslr.org/resources/12/dev-other.tar.gz",
                   "https://www.openslr.org/resources/12/test-clean.tar.gz",
                   "https://www.openslr.org/resources/12/test-other.tar.gz",
                   "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
                   "https://www.openslr.org/resources/12/train-clean-360.tar.gz",
                   "https://www.openslr.org/resources/12/train-other-500.tar.gz"],
     "full_note": "全部 7 splits 全量 ~60GB(~28h) 可行但慢"},
    {"uc": "VID-2", "name": "MSR-VTT", "kind": "hf", "repo": "AlexZigma/msr-vtt",
     "sub": "msrvtt", "files": ["data/test_videos.zip"],
     "full_glob": "data/*.zip",
     "full_note": "全部视频 zip 全量 ~6GB(~3h) 可行"},
    {"uc": "IMG-1", "name": "Mercity-LAION-subset", "kind": "hf", "repo": "Mercity/laion-subset",
     "sub": "laion_subset", "files": ["data/train-00000-of-00009.parquet"],
     "full_glob": "data/*.parquet",
     "full_note": "9 分片全量 ~4.1GB(~2h) 可行"},
    {"uc": "PDF-1", "name": "FinePDFs", "kind": "hf", "repo": "HuggingFaceFW/finepdfs",
     "sub": "finepdfs", "pick": {"glob": "**/*.parquet", "n": 1, "max_mb": 200},
     "full_glob": "**/*.parquet",
     "full_note": "⚠️全语种全量 TB 级 不现实——建议单语种/若干分片"},
    {"uc": "IMG-2", "name": "MS-COCO-phiyodr", "kind": "hf", "repo": "phiyodr/coco2017",
     "sub": "coco2017", "pick": {"glob": "**/*.parquet", "n": 2, "max_mb": 300},
     "full_glob": "**/*.parquet",
     "full_note": "train+val parquet 全量 ~中等(estimate 确认)"},
    # 默认跳过（--only 显式指定才下，体量大或非 S0 优先）：
    {"uc": "AUD-1S2", "name": "WenetSpeech4TTS-ModelScope", "kind": "ms", "repo": "dukguo/WenetSpeech4TTS",
     "sub": "wenetspeech4tts", "ms_pick": {"prefer_ext": [".tar.gz"], "n": 1}, "skip_default": True,
     "full_note": "⚠️全部 tar.gz 全量 ~100GB+(数天)——建议按片下"},
    {"uc": "VID-1", "name": "InternVid-meta-ModelScope", "kind": "ms", "repo": "OpenGVLab/InternVid",
     "sub": "internvid_meta", "ms_pick": {"prefer_ext": [".jsonl"], "n": 1}, "skip_default": True,
     "full_note": "全部 jsonl 元数据全量 ~13GB(~6h)；注意只有元数据无 mp4"},
    {"uc": "IMG-1b", "name": "LAION-1M-Lance", "kind": "hf", "repo": "lance-format/laion-1m",
     "sub": "laion1m_lance", "pick": {"glob": "data/train.lance/data/*.lance", "n": 1, "max_mb": 30000},
     "full_glob": "data/train.lance/**/*.lance", "skip_default": True,
     "full_note": "⚠️全量 ~171GB(~3天+) 不现实——S0 图像用 Mercity"},
]


def sha256_file(p: Path, cap: int = 1 << 30) -> str:
    """文件 sha256（>cap 字节只哈希前 cap，避免巨文件耗时；够做同源校验）。"""
    h = hashlib.sha256()
    done = 0
    with open(p, "rb") as f:
        while done < cap:
            b = f.read(min(1 << 20, cap - done))
            if not b:
                break
            h.update(b)
            done += len(b)
    return h.hexdigest()


def _eta(nbytes: int) -> str:
    if not nbytes:
        return "-"
    sec = nbytes / (_SPEED * 1e6)
    if sec < 3600:
        return f"{sec/60:.0f}min"
    if sec < 86400:
        return f"{sec/3600:.1f}h"
    return f"{sec/86400:.1f}天"


def url_download(url: str, dst: Path, timeout: int, retries: int = 20) -> tuple[str, int]:
    """直链/ModelScope 完整下载，断点续传 + 远端 size 校验。"""
    expected = _remote_size(url)
    if dst.exists() and dst.stat().st_size > 0 and (expected is None or dst.stat().st_size == expected):
        return ("exists", dst.stat().st_size)
    if dst.exists() and expected and dst.stat().st_size != expected:
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    last = ""
    for _ in range(max(retries, 1)):
        cmd = ["curl", "-fkL", "--retry", "3", "--connect-timeout", "30",
               "--max-time", str(timeout), "-C", "-", "-o", str(part),
               "-w", "%{http_code}", url]
        r = subprocess.run(cmd, capture_output=True, text=True)
        sz = part.stat().st_size if part.exists() else 0
        if r.returncode == 0 and (expected is None or sz == expected):
            part.replace(dst)
            return ("ok", dst.stat().st_size)
        if r.returncode == 0 and expected and sz < expected:
            last = f"incomplete {sz}/{expected}"
            continue
        last = f"rc={r.returncode},size={sz}"
        if r.returncode not in _RESUMABLE:
            break
    return (f"fail({last})", part.stat().st_size if part.exists() else 0)


def _hf_resolve(repo: str, path: str) -> str:
    return f"{HF_ENDPOINT}/{_PREFIX['dataset']}{repo}/resolve/main/{path}"


def _hf_list_glob(repo: str, glob: str) -> list[str]:
    try:
        allf = list_repo_files(repo, "dataset", "main", HF_ENDPOINT)
    except Exception:
        return []
    return [f for f in allf if fnmatch(f, glob) and Path(f).name not in _META
            and not f.lower().endswith(".md")]


def resolve_pick(repo: str, glob: str, n: int, max_mb: int) -> list[str]:
    """列举 + HEAD 挑最小的 n 个 ≤max_mb 的真实文件（S0）。"""
    cand = _hf_list_glob(repo, glob)
    sized = []
    for f in cand[:60]:
        s = _remote_size(_hf_resolve(repo, f))
        if s and s <= max_mb * 1024 * 1024:
            sized.append((f, s))
    sized.sort(key=lambda x: x[1])
    return [f for f, _ in sized[:n]]


def _hf_files(spec: dict, full: bool) -> tuple[list[str], str]:
    repo = spec["repo"]
    if full and spec.get("full_glob"):
        fs = sorted(_hf_list_glob(repo, spec["full_glob"]))
        return fs, f"full {len(fs)}"
    if spec.get("files"):
        return list(spec["files"]), "explicit"
    if "pick" in spec:
        p = spec["pick"]
        fs = resolve_pick(repo, p["glob"], p["n"], p["max_mb"])
        return fs, f"picked {len(fs)}"
    return [], "none"


def do_hf(spec: dict, raw_root: Path, timeout: int, full: bool, workers: int = 4) -> dict:
    repo = spec["repo"]
    files, note = _hf_files(spec, full)
    rec = {"files": [], "note": note}
    if not files:
        rec["status"] = "no_file"
        return rec
    out_dir = raw_root / spec["sub"]

    def _one(path: str) -> dict:
        # 实测并行下载有效(ARM~5×/x86~2×,非总带宽封顶)→ 每数据集内部并行下文件
        _p, st, sz = download_one(repo, "dataset", "main", path, str(out_dir), HF_ENDPOINT, timeout)
        e = {"file": path, "status": st, "bytes": sz}
        if st in ("ok", "exists"):
            e["sha256_1g"] = sha256_file(out_dir / path)
        return e

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(files)))) as ex:
        rec["files"] = list(ex.map(_one, files))
    rec["status"] = "ok" if all(f["status"] in ("ok", "exists") for f in rec["files"]) else "partial"
    return rec


def _ms_list(owner: str, name: str, timeout: int) -> list[tuple[str, int]]:
    url = (f"https://modelscope.cn/api/v1/datasets/{owner}/{name}/repo/tree"
           f"?Revision=master&Root=&Recursive=True")
    r = subprocess.run(["curl", "-fkL", "--connect-timeout", "30", "--max-time",
                        str(timeout), "-s", url], capture_output=True, text=True)
    if r.returncode != 0:
        return []
    try:
        files = (json.loads(r.stdout or "{}").get("Data") or {}).get("Files") or []
    except Exception:
        return []
    return [(f.get("Path"), int(f.get("Size") or 0)) for f in files
            if f.get("Path") and f.get("Type") != "tree" and not str(f.get("Path")).endswith("/")]


def _ms_files(spec: dict, full: bool, timeout: int) -> list[tuple[str, int]]:
    owner, name = spec["repo"].split("/", 1)
    p = spec.get("ms_pick") or {}
    files = _ms_list(owner, name, timeout)
    cand = [(f, s) for f, s in files if Path(f).name not in _META and not f.lower().endswith(".md")]
    pref = p.get("prefer_ext")
    ent = [(f, s) for f, s in cand if pref and f.lower().endswith(tuple(pref))]
    pool = ent or cand
    pool.sort(key=lambda x: x[1] if x[1] > 0 else 1 << 62)
    return pool if full else pool[: p.get("n", 1)]


def do_ms(spec: dict, raw_root: Path, timeout: int, full: bool, workers: int = 4) -> dict:
    owner, name = spec["repo"].split("/", 1)
    picks = _ms_files(spec, full, timeout)
    rec = {"files": [], "note": f"ms {'full' if full else 'pick'} {len(picks)}"}
    if not picks:
        rec["status"] = "no_file"
        return rec
    out_dir = raw_root / spec["sub"]
    out_dir.mkdir(parents=True, exist_ok=True)

    def _one(item: tuple[str, int]) -> dict:
        path = item[0]
        url = (f"https://modelscope.cn/api/v1/datasets/{owner}/{name}/repo"
               f"?Revision=master&FilePath={path}")
        st, sz = url_download(url, out_dir / Path(path).name, timeout)
        e = {"file": path, "status": st, "bytes": sz}
        if st in ("ok", "exists"):
            e["sha256_1g"] = sha256_file(out_dir / Path(path).name)
        return e

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(picks)))) as ex:
        rec["files"] = list(ex.map(_one, picks))
    rec["status"] = "ok" if all(f["status"] in ("ok", "exists") for f in rec["files"]) else "partial"
    return rec


def do_url(spec: dict, raw_root: Path, timeout: int, full: bool) -> dict:
    out_dir = raw_root / spec["sub"]
    if full and spec.get("full_urls"):  # 全量：每个 URL 是不同分片，全下
        rec = {"files": [], "note": f"url full {len(spec['full_urls'])}"}
        ok = True
        for url in spec["full_urls"]:
            st, sz = url_download(url, out_dir / Path(url).name, timeout)
            entry = {"file": url, "status": st, "bytes": sz}
            if st in ("ok", "exists"):
                entry["sha256_1g"] = sha256_file(out_dir / Path(url).name)
            else:
                ok = False
            rec["files"].append(entry)
        rec["status"] = "ok" if ok else "partial"
        return rec
    rec = {"files": [], "note": "url"}  # S0：urls 是备选，取首个成功
    for url in spec["urls"]:
        st, sz = url_download(url, out_dir / Path(url).name, timeout)
        entry = {"file": url, "status": st, "bytes": sz}
        if st in ("ok", "exists"):
            entry["sha256_1g"] = sha256_file(out_dir / Path(url).name)
            rec["files"].append(entry)
            rec["status"] = "ok"
            return rec
        rec["files"].append(entry)
    rec["status"] = "fail"
    return rec


def estimate(spec: dict, full: bool, timeout: int) -> dict:
    """只列文件 + 估总大小，不下载。hf 抽样 HEAD 外推；ms listing 自带大小=精确；url HEAD 精确。"""
    kind = spec["kind"]
    if kind == "ms":
        picks = _ms_files(spec, full, timeout)
        return {"count": len(picks), "bytes": sum(s for _, s in picks), "exact": True}
    if kind == "url":
        urls = spec["full_urls"] if (full and spec.get("full_urls")) else spec["urls"][:1]
        tot = sum(_remote_size(u) or 0 for u in urls)
        return {"count": len(urls), "bytes": tot, "exact": True}
    files, _ = _hf_files(spec, full)
    if not files:
        return {"count": 0, "bytes": 0, "exact": True}
    sample = files[:8]
    sizes = [s for s in (_remote_size(_hf_resolve(spec["repo"], f)) for f in sample) if s]
    if not sizes:
        return {"count": len(files), "bytes": 0, "exact": False}
    avg = sum(sizes) / len(sizes)
    return {"count": len(files), "bytes": int(avg * len(files)), "exact": len(files) <= len(sample)}


def main() -> None:
    ap = argparse.ArgumentParser(description="真实数据采集（S0 子集 / --full 全量 / --estimate-only 估体量）")
    ap.add_argument("--raw-root", default=os.path.join(os.environ.get("VOLC_DE_BENCH_ROOT", "."), "raw"))
    ap.add_argument("--out-dir", default=os.path.join(
        os.environ.get("VOLC_DE_BENCH_ROOT", "."), "outputs", "download"))
    ap.add_argument("--timeout", type=int, default=14400, help="每文件 curl 超时秒（默认 4h）")
    ap.add_argument("--only", default="", help="逗号分隔 use_case 过滤")
    ap.add_argument("--full", action="store_true", help="下完整数据集（默认只下 S0 子集）")
    ap.add_argument("--estimate-only", action="store_true", help="只估总大小/耗时，不下载")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("DL_WORKERS", "4")),
                    help="每数据集内部并行下文件的线程数（实测并行有效，默认4）")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("DL_JOBS", "1")),
                    help="同时并行处理的数据集个数（默认1=串行；设2-3跨源并行）")
    args = ap.parse_args()

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    raw_root = Path(args.raw_root)
    arch = platform.machine()
    host = os.environ.get("VOLC_BENCH_HOST", arch)
    mode = "FULL" if args.full else "S0"

    def selected():
        for spec in SPECS:
            if only and spec["uc"] not in only:
                continue
            if not only and spec.get("skip_default"):
                print(f"[dl] skip {spec['uc']} {spec['name']}（默认跳过，--only {spec['uc']} 可强制）", flush=True)
                continue
            yield spec

    if args.estimate_only:
        print(f"[estimate] 模式={mode} 速度假设={_SPEED}MB/s\n", flush=True)
        rows, gtot = [], 0
        for spec in selected():
            e = estimate(spec, args.full, args.timeout)
            gtot += e["bytes"]
            note = spec.get("full_note", "") if args.full else "S0 子集"
            print(f"  {spec['uc']:9} {spec['name']:26} {e['count']:>4}文件 "
                  f"{e['bytes']/1e9:7.2f}GB  ETA {_eta(e['bytes']):>7} "
                  f"{'~' if not e['exact'] else ''}  {note}", flush=True)
            rows.append({"uc": spec["uc"], "name": spec["name"], **e, "full_note": note})
        print(f"\n[estimate] 合计 {gtot/1e9:.1f}GB  总 ETA ~{_eta(gtot)}（{mode} 模式）", flush=True)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"estimate_{host}_{mode}.json").write_text(
            json.dumps({"host": host, "mode": mode, "speed_mbps": _SPEED, "rows": rows,
                        "total_bytes": gtot}, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    def run_spec(spec: dict) -> dict:
        print(f"[dl/{mode}] start {spec['uc']} {spec['name']} ({spec['kind']}) ...", flush=True)
        t0 = time.time()
        try:
            if spec["kind"] == "hf":
                rec = do_hf(spec, raw_root, args.timeout, args.full, args.workers)
            elif spec["kind"] == "ms":
                rec = do_ms(spec, raw_root, args.timeout, args.full, args.workers)
            else:
                rec = do_url(spec, raw_root, args.timeout, args.full)
        except Exception as e:
            rec = {"status": "error", "error": f"{type(e).__name__}: {e}", "files": []}
        rec.update({"uc": spec["uc"], "name": spec["name"], "elapsed_s": round(time.time() - t0, 1)})
        tot = sum(f.get("bytes", 0) for f in rec.get("files", []))
        print(f"[dl/{mode}] DONE {spec['name']}: {rec['status']} "
              f"{len(rec.get('files', []))} 文件 {tot/1e6:.1f}MB {rec['elapsed_s']}s", flush=True)
        return rec

    specs = list(selected())
    if args.jobs > 1:  # 跨数据源并行
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            results = list(ex.map(run_spec, specs))
    else:
        results = [run_spec(s) for s in specs]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"download_{host}.json").write_text(
        json.dumps({"host": host, "arch": arch, "mode": mode, "endpoint": HF_ENDPOINT,
                    "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [f"# 数据采集报告 — {host} ({arch}) — {mode}", "",
          f"- HF 端点: `{HF_ENDPOINT}`  raw: `{raw_root}`",
          f"- 时间(UTC): {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", "",
          "| 用例 | 数据集 | 状态 | 文件数 | MB | 耗时s | sha256[:12] | 备注 |",
          "|---|---|---|---:|---:|---:|---|---|"]
    for r in results:
        tot = sum(f.get("bytes", 0) for f in r.get("files", []))
        sha = next((f["sha256_1g"][:12] for f in r.get("files", []) if f.get("sha256_1g")), "")
        note = r.get("note") or r.get("error") or ""
        md.append(f"| {r['uc']} | {r['name']} | {r['status']} | {len(r.get('files', []))} | "
                  f"{tot/1e6:.1f} | {r['elapsed_s']} | `{sha}` | {note[:60]} |")
    md += ["", f"> 模式={mode}。sha256 为前 1GB 哈希（两机比对同源）。`partial`=部分文件失败可重跑续传。",
           "> 需登录授权源(nuScenes/arXiv-bulk/原版WenetSpeech)不在本脚本。"]
    (out_dir / f"DOWNLOAD_{host}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[dl/{mode}] 报告 → {out_dir}/DOWNLOAD_{host}.md", flush=True)


if __name__ == "__main__":
    main()
