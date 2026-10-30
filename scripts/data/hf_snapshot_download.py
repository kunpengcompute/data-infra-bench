#!/usr/bin/env python3
"""HF / HF-Mirror 数据集·模型下载器（基于 `curl -fkL`，绕开 huggingface_hub）。

背景：`huggingface_hub 1.19`（改用 httpx）在需要自定义 TLS 信任的网络下，常见的
禁用 SSL 配方对 httpx 无效。`curl -fkL` 可下 hf-mirror 的 dataset/model 文件
（含 LFS，走 `/resolve/` 端点）。本脚本据此用 curl 实现，CLI 与原版兼容，
所有调用方（build_real_text_dataset / probe / run_real_data_text_bench）无需改动。

注意：curl 始终用 `-k`（不校验证书），只对可信镜像（如 hf-mirror）使用。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path
from urllib.parse import urlparse, urlunparse

# repo_type -> URL 路径前缀（model 无前缀）
# 文件下载 URL 的前缀（模型仓库无前缀）与 tree API 的前缀（模型仓库为 models/）不同。
_PREFIX = {"dataset": "datasets/", "model": "", "space": "spaces/"}
_API_PREFIX = {"dataset": "datasets/", "model": "models/", "space": "spaces/"}


def _curl(extra: list[str], timeout: int) -> subprocess.CompletedProcess:
    cmd = ["curl", "-fkL", "--retry", "3", "--connect-timeout", "30", "--max-time", str(timeout), *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def _is_glob(s: str) -> bool:
    return any(c in s for c in "*?[")


def list_repo_files(repo: str, repo_type: str, rev: str, endpoint: str) -> list[str]:
    """curl 打 tree API 列出全部文件路径（处理 Link 头分页，保持在镜像 host）。"""
    base = f"{endpoint}/api/{_API_PREFIX[repo_type]}{repo}/tree/{rev}?recursive=true&expand=false"
    paths: list[str] = []
    url: str | None = base
    guard = 0
    while url and guard < 10000:
        guard += 1
        hdr = tempfile.mktemp()
        r = _curl(["-s", "-D", hdr, url], timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"tree API failed (rc={r.returncode}): {(r.stderr or '')[:200]}")
        for e in json.loads(r.stdout or "[]"):
            if e.get("type") == "file":
                paths.append(e["path"])
        nxt = None
        try:
            for line in Path(hdr).read_text(errors="ignore").splitlines():
                if line.lower().startswith("link:") and 'rel="next"' in line:
                    m = re.search(r"<([^>]+)>;\s*rel=\"next\"", line)
                    if m:
                        nxt = m.group(1)
        finally:
            try:
                os.unlink(hdr)
            except OSError:
                pass
        if not nxt:
            break
        ep, nu = urlparse(endpoint), urlparse(nxt)  # next 可能指向 huggingface.co，强制回镜像 host
        url = urlunparse((ep.scheme, ep.netloc, nu.path, "", nu.query, ""))
    return paths


# 可续传重试的 curl 错误码：18 partial / 28 timeout / 35,52,56 连接类（网络中间设备可能截断大文件）
_RESUMABLE = {18, 28, 35, 52, 56}


def _remote_size(url: str) -> int | None:
    """HEAD 取远端文件大小（跟随重定向取最后一跳的 Content-Length）。"""
    r = _curl(["-sIL", url], timeout=120)
    if r.returncode != 0:
        return None
    sizes = re.findall(r"(?im)^\s*content-length:\s*(\d+)", r.stdout or "")
    return int(sizes[-1]) if sizes else None


def download_one(repo: str, repo_type: str, rev: str, path: str, out_dir: str,
                 endpoint: str, timeout: int, retries: int = 20) -> tuple[str, str, int]:
    dst = Path(out_dir) / path
    url = f"{endpoint}/{_PREFIX[repo_type]}{repo}/resolve/{rev}/{path}"
    expected = _remote_size(url)  # 远端真实大小；用于判完整，杜绝"截断文件被当完成"
    if dst.exists() and dst.stat().st_size > 0:
        if expected is None or dst.stat().st_size == expected:
            return (path, "exists", dst.stat().st_size)
        dst.unlink()  # 本地是截断/不完整文件（大小不符）→ 删掉重下
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")  # 下到 .part，完整(大小匹配)才改名
    last = ""
    for _ in range(max(retries, 1)):
        # -C - 断点续传：大文件可能被分段截断（rc=18/56 或 200 但不完整），多轮续传直到大小匹配
        r = _curl(["-s", "-C", "-", "-o", str(part), "-w", "%{http_code}", url], timeout=timeout)
        code = (r.stdout or "").strip()[-3:]
        sz = part.stat().st_size if part.exists() else 0
        if r.returncode == 0 and (expected is None or sz == expected):
            part.replace(dst)
            return (path, "ok", dst.stat().st_size)
        if r.returncode == 0 and expected and sz < expected:
            last = f"incomplete {sz}/{expected}"  # 被截断:继续续传
            continue
        last = f"rc={r.returncode},http={code},size={sz}"
        if r.returncode not in _RESUMABLE:
            break
    return (path, f"fail({last})", part.stat().st_size if part.exists() else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download HF dataset/model files via curl (mirror-safe).")
    ap.add_argument("repo_id")
    ap.add_argument("--repo-type", default="dataset", choices=["dataset", "model", "space"])
    ap.add_argument("--local-dir", required=True)
    ap.add_argument("--include", action="append", default=[], help="精确路径或 glob，可重复")
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    ap.add_argument("--revision", default=os.environ.get("HF_REVISION", "main"))
    ap.add_argument("--max-workers", type=int, default=int(os.environ.get("HF_MAX_WORKERS", "4")))
    ap.add_argument("--max-time", type=int, default=int(os.environ.get("HF_CURL_MAX_TIME", "3600")))
    ap.add_argument("--list", action="store_true", help="只列文件（用 --include glob 过滤）")
    # 兼容旧 CLI：curl 始终 -k，--insecure 为 no-op
    ap.add_argument("--insecure", action="store_true", default=True)
    args = ap.parse_args()

    endpoint = args.endpoint.rstrip("/")
    inc = args.include or []
    globs = [p for p in inc if _is_glob(p)]
    exacts = [p for p in inc if not _is_glob(p)]

    files: list[str] = list(exacts)
    if args.list or globs or not inc:
        all_files = list_repo_files(args.repo_id, args.repo_type, args.revision, endpoint)
        if args.list:
            sel = [f for f in all_files if not globs or any(fnmatch(f, g) for g in globs)]
            print("\n".join(sel))
            print(f"[hf-curl] listed {len(sel)}/{len(all_files)} files", flush=True)
            return
        if globs:
            files += [f for f in all_files if any(fnmatch(f, g) for g in globs)]
        elif not inc:
            files = all_files

    files = sorted(set(files))
    if not files:
        raise SystemExit("[hf-curl] no files matched --include")

    Path(args.local_dir).mkdir(parents=True, exist_ok=True)
    print(f"[hf-curl] {args.repo_id} ({args.repo_type}) -> {args.local_dir}: "
          f"{len(files)} files via {endpoint}", flush=True)
    retries = int(os.environ.get("HF_CURL_RETRIES", "20"))
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        results = list(ex.map(
            lambda p: download_one(args.repo_id, args.repo_type, args.revision,
                                   p, args.local_dir, endpoint, args.max_time, retries),
            files,
        ))
    ok = [r for r in results if r[1] in ("ok", "exists")]
    bad = [r for r in results if r[1] not in ("ok", "exists")]
    for p, st, _ in bad:
        print(f"[hf-curl] FAIL {p}: {st}", flush=True)
    total = sum(r[2] for r in ok)
    print(f"[hf-curl] done: {len(ok)}/{len(results)} ok, {total} bytes -> {Path(args.local_dir).resolve()}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
