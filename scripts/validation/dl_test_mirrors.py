#!/usr/bin/env python3
"""每个 spec 数据源 × 每个镜像端点的真实下载测试（curl Range，机器无关可对比）。

与 `probe_spec_dataset_mirrors.sh` 的区别：
  - 那个探针用 `huggingface_hub.snapshot_download`/`HfApi`，即 hf_hub 1.19(httpx) 路径；
    在需要自定义 TLS 信任的网络下，"下载"结果不可信。
  - 本脚本只走 `hf_snapshot_download.py` 验证过的 **curl -fkL `/resolve/` blob 路径**，
    对每个数据集挑一个真实数据文件做 **前 N MB Range 下载**：既证明 blob 能下、又量
    吞吐，且不必拉整份 GB 级数据集。

每个数据集对 **多个候选镜像端点** 各测一次（DLTEST_HF_ENDPOINTS），记录哪个端点在
**本机** 能通。输出按 arch 打标，ARM / x86 各跑一遍即可 diff 出真实的 per-machine 可达性。

记录字段：endpoint / file / http_code / bytes_got / sha256(prefix) / elapsed_s / MBps。
sha256 是「下到的前缀字节」的哈希——两台机器同一源应一致，用于验证「下的是同一个东西」。

非 HF 系（openslr 直链等）走 url family，直接对完整 URL 做 Range 测试。
ModelScope / OpenDataLab / 需登录授权的源若不能直接做 blob Range，本脚本只做页面/入口探针，
状态标为 probe_only；不要把它解读成实体文件已可下载。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_snapshot_download import _PREFIX, list_repo_files, _remote_size  # noqa: E402

# HF 系候选端点，逗号分隔；默认只测 hf-mirror。
# 对比多个端点：DLTEST_HF_ENDPOINTS="https://hf-mirror.com,https://<其他 HF 兼容镜像>"
HF_ENDPOINTS = [
    e.strip().rstrip("/")
    for e in os.environ.get("DLTEST_HF_ENDPOINTS", "https://hf-mirror.com").split(",")
    if e.strip()
]

# listing 兜底时排除的非数据元文件
_META = {"README.md", ".gitattributes", "dataset_infos.json", "dataset_info.json"}

# 每个数据集：
#   family=hf   用 repo+probe_files/list_glob 在 /resolve/ 取真实文件；
#   family=url  直接测可下载文件 URL；
#   family=page 只测页面/入口可达性，不能证明实体文件已可下载。
# probe_files 是已知的真实数据文件路径（优先，省去 listing——部分镜像没有 tree API）；
# 没有已知路径的，list_glob 在有 API 的端点（hf-mirror）发现一个再对所有端点测。
DATASETS = [
    {"use_case": "TXT-1", "name": "FineWeb-Edu", "family": "hf",
     "repo": "HuggingFaceFW/fineweb-edu", "endpoints": HF_ENDPOINTS,
     "probe_files": ["sample/10BT/000_00000.parquet"], "list_glob": "**/*.parquet"},
    {"use_case": "TXT-2", "name": "C4", "family": "hf",
     "repo": "allenai/c4", "endpoints": HF_ENDPOINTS,
     "probe_files": ["en/c4-train.00000-of-01024.json.gz"], "list_glob": "en/*.json.gz"},
    {"use_case": "TXT-2", "name": "RedPajama-V2", "family": "hf",
     "repo": "togethercomputer/RedPajama-Data-V2", "endpoints": HF_ENDPOINTS,
     "probe_files": [], "list_glob": "**/*.parquet"},
    {"use_case": "VID-1", "name": "InternVid (HF metadata)", "family": "hf",
     "repo": "OpenGVLab/InternVid", "endpoints": HF_ENDPOINTS,
     "probe_files": [], "list_glob": "*",
     "note": "HF side is metadata/gated in current probe; real mp4 still depends on OpenDataLab or another entity source."},
    {"use_case": "VID-2", "name": "MSR-VTT (AlexZigma)", "family": "hf",
     "repo": "AlexZigma/msr-vtt", "endpoints": HF_ENDPOINTS,
     "probe_files": ["data/test_videos.zip"], "list_glob": "**/*.zip"},
    {"use_case": "IMG-1", "name": "Mercity LAION subset", "family": "hf",
     "repo": "Mercity/laion-subset", "endpoints": HF_ENDPOINTS,
     "probe_files": [], "list_glob": "**/*.parquet"},
    {"use_case": "IMG-1b", "name": "LAION-1M Lance", "family": "hf",
     "repo": "lance-format/laion-1m", "endpoints": HF_ENDPOINTS,
     "probe_files": ["data/train.lance/data/0000011100111001110110110bafaa437e8e158f207cad76ec.lance"],
     "list_glob": "data/train.lance/data/*.lance",
     "note": "Probe uses a real Lance data fragment, not _indices metadata."},
    {"use_case": "IMG-2", "name": "MS COCO (phiyodr)", "family": "hf",
     "repo": "phiyodr/coco2017", "endpoints": HF_ENDPOINTS,
     "probe_files": [], "list_glob": "*"},
    {"use_case": "PDF-1", "name": "FinePDFs", "family": "hf",
     "repo": "HuggingFaceFW/finepdfs", "endpoints": HF_ENDPOINTS,
     "probe_files": [], "list_glob": "**/*.parquet"},
    {"use_case": "AUD-1", "name": "LibriSpeech test-clean (OpenSLR 直链)", "family": "url",
     "urls": ["https://www.openslr.org/resources/12/test-clean.tar.gz",
              "https://openslr.elda.org/resources/12/test-clean.tar.gz"]},
    {"use_case": "AUD-1S2", "aliases": ["AUD-1-S2", "WenetSpeech"],
     "name": "WenetSpeech official HF mirror", "family": "hf",
     "repo": "wenet-e2e/wenetspeech", "endpoints": HF_ENDPOINTS,
     "probe_files": ["data/cuts_DEV_fixed.00000000.tar.gz"], "list_glob": "data/*.tar.gz",
     "note": "HF mirror has WenetSpeech shard files; still follow dataset license/non-commercial terms."},
    {"use_case": "AUD-1S2", "aliases": ["AUD-1-S2", "WenetSpeech"],
     "name": "WenetSpeech4TTS ModelScope/HF derivative", "family": "hf",
     "repo": "Wenetspeech4TTS/WenetSpeech4TTS", "endpoints": HF_ENDPOINTS,
     "probe_files": ["Basic/WenetSpeech4TTS_Basic_0.tar.gz"], "list_glob": "**/*.tar.gz",
     "note": "Derivative dataset, not strict replacement for original WenetSpeech ASR corpus."},
    {"use_case": "AUD-1S2", "aliases": ["AUD-1-S2", "WenetSpeech"],
     "name": "WenetSpeech4TTS ModelScope (dukguo)", "family": "modelscope",
     "repo": "dukguo/WenetSpeech4TTS",
     "prefer_ext": [".tar.gz", ".tar", ".wav", ".flac", ".zip", ".parquet"],
     "note": "ModelScope 文件API直下;验证免登录能否拿音频实体。WenetSpeech4TTS 是TTS衍生集,非原版ASR语料。"},
    {"use_case": "AUD-1S2", "aliases": ["AUD-1-S2", "WenetSpeech"],
     "name": "WenetSpeech OpenDataLab page", "family": "page",
     "urls": ["https://opendatalab.com/OpenDataLab/WenetSpeech/download"],
     "note": "Page/login probe only; entity download may require OpenDataLab login or agreement."},
    {"use_case": "PDF-2", "aliases": ["arXiv", "ARXIV"],
     "name": "arXiv sample PDF direct", "family": "url",
     "urls": ["https://arxiv.org/pdf/1706.03762"],
     "note": "Single public PDF can seed S0 PDF pipeline; not equivalent to arXiv bulk."},
    {"use_case": "PDF-2", "aliases": ["arXiv", "ARXIV"],
     "name": "arXiv metadata snapshot (HF mirror)", "family": "hf",
     "repo": "librarian-bots/arxiv-metadata-snapshot", "endpoints": HF_ENDPOINTS,
     "probe_files": ["data/train-00000-of-00010.parquet"], "list_glob": "data/*.parquet",
     "note": "Metadata parquet only; useful for ID selection, not raw PDF bulk."},
    {"use_case": "PDF-2", "aliases": ["arXiv", "ARXIV"],
     "name": "arXiv HF mirror (mwitiderrick)", "family": "hf",
     "repo": "mwitiderrick/arXiv", "endpoints": HF_ENDPOINTS,
     "probe_files": [], "list_glob": "**/*",
     "note": "HF arXiv 镜像;验证是含全文/PDF 还是仅元数据。"},
    {"use_case": "PDF-2", "aliases": ["arXiv", "ARXIV"],
     "name": "arXiv bulk official info page", "family": "page",
     "urls": ["https://info.arxiv.org/help/bulk_data.html",
              "https://info.arxiv.org/help/bulk_data_s3.html"],
     "note": "Page probe only; full bulk PDF/source still needs AWS/Kaggle path decision."},
    {"use_case": "AD-1", "aliases": ["nuScenes", "NUSCENES"],
     "name": "nuScenes_mini ModelScope (shaoxuan)", "family": "modelscope",
     "repo": "shaoxuan/nuScenes_mini",
     "prefer_ext": [".tgz", ".tar.gz", ".tar", ".zip", ".jpg", ".bin", ".pcd"],
     "note": "本机实测=指针空壳(只有128B json指向不存在的 nuScenes-mini-val.zip + README)→无实体,须 OpenDataLab/官方登录。"},
    {"use_case": "AD-1", "aliases": ["nuScenes", "NUSCENES"],
     "name": "nuScenes OpenDataLab page", "family": "page",
     "urls": ["https://opendatalab.com/OpenDataLab/nuScenes"],
     "note": "Page/login probe only; use openxlab CLI after login for entity download."},
    {"use_case": "AD-1", "aliases": ["nuScenes", "NUSCENES"],
     "name": "nuScenes official page", "family": "page",
     "urls": ["https://www.nuscenes.org/nuscenes"],
     "note": "Official registration/download page probe only."},
]


def _fnmatch_list(repo: str, rev: str, endpoint: str, glob: str) -> list[str]:
    from fnmatch import fnmatch
    try:
        files = list_repo_files(repo, "dataset", rev, endpoint)
    except Exception:
        return []
    return [f for f in files if fnmatch(f, glob)]


def range_download(url: str, nbytes: int, out: Path, timeout: int) -> dict:
    """对 url 做前 nbytes 字节的 Range 下载，返回度量。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [
        "curl", "-fkL", "--connect-timeout", "30", "--max-time", str(timeout),
        "-r", f"0-{nbytes - 1}", "-o", str(out),
        "-w", "%{http_code} %{size_download} %{speed_download} %{time_total}",
        url,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.time() - t0, 2)
    code = size = speed = ttot = "0"
    parts = (r.stdout or "").split()
    if len(parts) >= 4:
        code, size, speed, ttot = parts[-4:]
    sha = None
    got = out.stat().st_size if out.exists() else 0
    if got:
        h = hashlib.sha256()
        with open(out, "rb") as f:
            h.update(f.read())
        sha = h.hexdigest()
    return {
        "rc": r.returncode, "http_code": code, "bytes_got": got,
        "speed_bps": float(speed) if speed.replace(".", "").isdigit() else None,
        "MBps": round(float(speed) / 1e6, 3) if speed.replace(".", "").isdigit() else None,
        "curl_time_s": float(ttot) if ttot.replace(".", "").isdigit() else None,
        "elapsed_s": elapsed, "sha256_prefix": sha,
        "stderr": (r.stderr or "")[:200] if r.returncode else None,
    }


def test_hf(item: dict, nbytes: int, timeout: int) -> list[dict]:
    repo, rev = item["repo"], "main"
    # 选一个真实文件：优先 probe_files；否则在第一个能 listing 的端点用 glob 发现
    chosen = list(item.get("probe_files") or [])
    list_note = "explicit"
    if not chosen:
        for ep in item["endpoints"]:
            # 始终排除元文件(.gitattributes/README/...)，先按 glob，没中再列全部
            found = [f for f in _fnmatch_list(repo, rev, ep, item["list_glob"])
                     if Path(f).name not in _META and not f.lower().endswith(".md")]
            src = "glob"
            if not found:
                found = [f for f in _fnmatch_list(repo, rev, ep, "*")
                         if Path(f).name not in _META and not f.lower().endswith(".md")]
                src = "fallback"
            if found:
                # HEAD 前 40 个挑最小真实文件，避开 LFS 指针/巨文件，证明 blob 路径可达
                sized = sorted(
                    ((f, _remote_size(f"{ep}/{_PREFIX['dataset']}{repo}/resolve/{rev}/{f}") or 1 << 62)
                     for f in found[:40]), key=lambda x: x[1])
                chosen = [sized[0][0]]
                list_note = f"{src}@{ep}"
                break
    out_rows = []
    if not chosen:
        for ep in item["endpoints"]:
            out_rows.append({"endpoint": ep, "file": None, "status": "no_file",
                             "note": item.get("note") or "listing 失败且无已知 probe_file"})
        return out_rows
    path = chosen[0]
    for ep in item["endpoints"]:
        url = f"{ep}/{_PREFIX['dataset']}{repo}/resolve/{rev}/{path}"
        head = _remote_size(url)
        n = min(nbytes, head) if head else nbytes
        tmp = Path(os.environ.get("DLTEST_TMP", "/tmp/dltest")) / repo.replace("/", "_") / Path(path).name
        m = range_download(url, n, tmp, timeout)
        try:
            tmp.unlink()
        except OSError:
            pass
        status = "ok" if (m["rc"] == 0 and m["bytes_got"] > 0) else "fail"
        out_rows.append({"endpoint": ep, "file": path, "remote_size": head,
                         "list_note": list_note, "status": status,
                         "note": item.get("note"), **m})
    return out_rows


def test_url(item: dict, nbytes: int, timeout: int) -> list[dict]:
    out_rows = []
    for url in item["urls"]:
        head = _remote_size(url)
        n = min(nbytes, head) if head else nbytes
        tmp = Path(os.environ.get("DLTEST_TMP", "/tmp/dltest")) / "url" / Path(url).name
        m = range_download(url, n, tmp, timeout)
        try:
            tmp.unlink()
        except OSError:
            pass
        status = "ok" if (m["rc"] == 0 and m["bytes_got"] > 0) else "fail"
        out_rows.append({"endpoint": url, "file": Path(url).name, "remote_size": head,
                         "status": status, "note": item.get("note"), **m})
    return out_rows


def test_page(item: dict, nbytes: int, timeout: int) -> list[dict]:
    """页面/登录入口探针。只能证明入口可达，不能证明实体文件已下载。"""
    out_rows = []
    for url in item["urls"]:
        n = min(nbytes, 256 * 1024)
        tmp_name = Path(url.split("?", 1)[0]).name or "index.html"
        tmp = Path(os.environ.get("DLTEST_TMP", "/tmp/dltest")) / "page" / tmp_name
        m = range_download(url, n, tmp, timeout)
        try:
            tmp.unlink()
        except OSError:
            pass
        status = "probe_only" if (m["rc"] == 0 and m["bytes_got"] > 0) else "fail"
        out_rows.append({"endpoint": url, "file": tmp_name, "remote_size": None,
                         "status": status, "note": item.get("note"), **m})
    return out_rows


def _ms_list(owner: str, name: str, timeout: int) -> list[tuple[str, int]]:
    """ModelScope 文件 API 列表（直接返回 Path+Size，无需 HEAD）。免登录公共集可达。"""
    # 正确端点是 /repo/tree（/repo/files 返回 405）；本机实测返回 Data.Files[]{Type,Size,Path}
    url = (f"https://modelscope.cn/api/v1/datasets/{owner}/{name}/repo/tree"
           f"?Revision=master&Root=&Recursive=True")
    r = subprocess.run(["curl", "-fkL", "--connect-timeout", "30", "--max-time",
                        str(timeout), "-s", url], capture_output=True, text=True)
    if r.returncode != 0:
        return []
    try:
        data = json.loads(r.stdout or "{}")
    except Exception:
        return []
    files = (data.get("Data") or {}).get("Files") or []
    out = []
    for f in files:
        p = f.get("Path")
        if p and f.get("Type") != "tree" and not str(p).endswith("/"):
            out.append((p, int(f.get("Size") or 0)))
    return out


def test_modelscope(item: dict, nbytes: int, timeout: int) -> list[dict]:
    """ModelScope 文件 API：curl 直下真实文件，验证免登录能否拿到实体。"""
    owner, name = item["repo"].split("/", 1)
    ep = f"modelscope:{item['repo']}"
    files = _ms_list(owner, name, timeout)
    cand = [(p, s) for p, s in files
            if Path(p).name not in _META and not p.lower().endswith(".md")]
    if not cand:
        return [{"endpoint": ep, "file": None, "status": "no_file",
                 "note": item.get("note") or "ModelScope listing 空/失败（可能需登录或 ID 不对）"}]
    pref = item.get("prefer_ext")
    ent = [(p, s) for p, s in cand if pref and p.lower().endswith(tuple(pref))]
    pool = ent or cand  # 优先实体扩展名（音/视/包），否则全体
    pool.sort(key=lambda x: x[1] if x[1] > 0 else 1 << 62)
    path, size = pool[0]
    url = (f"https://modelscope.cn/api/v1/datasets/{owner}/{name}/repo"
           f"?Revision=master&FilePath={path}")
    n = min(nbytes, size) if size else nbytes
    tmp = Path(os.environ.get("DLTEST_TMP", "/tmp/dltest")) / "ms" / Path(path).name
    m = range_download(url, n, tmp, timeout)
    try:
        tmp.unlink()
    except OSError:
        pass
    if m["rc"] == 0 and m["bytes_got"] > 0:
        status = "ok"
    elif m["bytes_got"] > 0:
        status = "partial"  # 收到实体字节但 range 未跑完（超时/不支持Range）——仍证明可达
    else:
        status = "fail"
    return [{"endpoint": ep, "file": path, "remote_size": size, "list_note": "ms_api",
             "entity_picked": bool(ent), "status": status, "note": item.get("note"), **m}]


def main() -> None:
    ap = argparse.ArgumentParser(description="每源每镜像每机器的 curl Range 下载测试")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mb", type=int, default=16, help="每文件 Range 下载的 MB 数（默认 16）")
    ap.add_argument("--timeout", type=int, default=120, help="每文件 curl 超时秒")
    ap.add_argument("--only", default="", help="逗号分隔 use_case 过滤，如 TXT-1,AUD-1,AUD-1S2,PDF-2,AD-1")
    args = ap.parse_args()

    nbytes = args.mb * 1024 * 1024
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    arch = platform.machine()
    host = os.environ.get("VOLC_BENCH_HOST", arch)

    results = []
    for item in DATASETS:
        keys = {item["use_case"], *(item.get("aliases") or [])}
        if only and not (keys & only):
            continue
        print(f"[dltest] {item['use_case']} {item['name']} ...", flush=True)
        if item["family"] == "hf":
            rows = test_hf(item, nbytes, args.timeout)
        elif item["family"] == "modelscope":
            rows = test_modelscope(item, nbytes, args.timeout)
        elif item["family"] == "page":
            rows = test_page(item, nbytes, args.timeout)
        else:
            rows = test_url(item, nbytes, args.timeout)
        for r in rows:
            ok = r.get("status") == "ok"
            mbps = r.get("MBps")
            print(f"  [{r.get('status')}] {r['endpoint']} "
                  f"{('%.2fMB/s' % mbps) if ok and mbps else ''} "
                  f"{r.get('note') or r.get('stderr') or ''}".rstrip(), flush=True)
        results.append({"use_case": item["use_case"], "name": item["name"],
                        "family": item["family"], "rows": rows})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"host": host, "arch": arch, "hostname": socket.gethostname(),
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mb_per_file": args.mb, "hf_endpoints": HF_ENDPOINTS, "results": results}
    (out_dir / f"dl_test_{host}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [f"# 数据源下载测试 — {host} ({arch})", "",
          f"- 时间(UTC): {meta['ts_utc']}  主机: {meta['hostname']}",
          f"- 每文件 Range: {args.mb}MB  HF 端点: {', '.join(HF_ENDPOINTS)}",
          "- sha256 为下到的前缀字节哈希（两机同源应一致）", "",
          "| 用例 | 数据集 | 端点 | 文件 | 状态 | 远端大小 | 下到字节 | MB/s | sha256[:16] | 备注 |",
          "|---|---|---|---|---|---:|---:|---:|---|---|"]
    for res in results:
        for r in res["rows"]:
            ep = r["endpoint"].replace("https://", "").replace("http://", "")
            sha = (r.get("sha256_prefix") or "")[:16]
            note = r.get("note") or r.get("stderr") or r.get("list_note") or ""
            md.append(f"| {res['use_case']} | {res['name']} | `{ep}` | "
                      f"`{(r.get('file') or '-')}` | {r.get('status')} | "
                      f"{r.get('remote_size') or '-'} | {r.get('bytes_got') or '-'} | "
                      f"{r.get('MBps') or '-'} | `{sha}` | {note[:80]} |")
    md += ["", "## 判读", "",
           "- `ok` = 该端点在本机能下真实 blob（curl /resolve/ 返回数据）。",
           "- `probe_only` = 页面/登录入口可达；不能证明实体文件已可下载。",
           "- 同一数据集多端点对比 → 选本机能通且最快的端点；两机对比 sha256 → 验证同源。",
           "- `no_file` = listing 失败且无已知 probe_file（端点无 tree API），需补 probe_file。",
           "- ModelScope/OpenDataLab/需授权源若只是 `probe_only`，还需对应 CLI/登录做实体下载。"]
    (out_dir / f"DL_TEST_{host}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[dltest] 完成 → {out_dir}/DL_TEST_{host}.md", flush=True)
    print(f"[dltest]          {out_dir}/dl_test_{host}.json", flush=True)


if __name__ == "__main__":
    main()
