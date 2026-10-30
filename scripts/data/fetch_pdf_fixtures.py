#!/usr/bin/env python3
"""PDF fixture 获取 + 自动判类 + 登记（网络受限友好，国内源优先）。

把「弄到的真实 PDF」变成「已校验、已登记的 fixture」，不造假样本、不合成扫描件。
两种输入模式：

  ① --from-dir DIR   （**最稳，网络受限首选**）：你用任何手段（本地存储/手动/别的机器）
     把真实 PDF 丢进一个目录，本脚本判类(文本层/扫描/表格) + 算 sha256/bytes + 按 license-map
     登记进 manifest。不下载。
  ② --sources CONF   （best-effort 兜底）：从 configs/pdf_fixture_sources.json 的**国内可用**
     候选 URL 下载，再走同一判类/登记流程。TLS 校验失败时可用 --insecure 放行（loud warn）。

判类基于 pdfplumber 真读文件（**不信文件名**）：
  text_layer  = 整档可抽文本 char_count > 阈值；
  scanned_ocr = char_count ≈ 0（无文本层，真扫描/图片版）；
  tables      = extract_tables 抽到 ≥1 张表。
一份文件可同时满足多类；按「缺哪类」贪心分配，优先补更难的 scanned_ocr/tables。

license 必须由人给（--license-map 或 sources 配置），脚本不臆测；缺 license 的条目照登但
预检会 loud fail（把缺口显性化，不蒙混）。判类不匹配的文件**拒绝登记 + 告警**。

用法::

  # 模式①：登记你已弄到的真实 PDF（推荐）
  python scripts/data/fetch_pdf_fixtures.py --from-dir /path/to/got_pdfs \\
      --license-map /path/to/licenses.json \\
      --dest $VOLC_DE_BENCH_ROOT/fixtures/media/pdf \\
      --manifest configs/pdf_fixture_manifest.jsonl

  # 模式②：国内源下载兜底
  python scripts/data/fetch_pdf_fixtures.py --sources configs/pdf_fixture_sources.json \\
      --dest $VOLC_DE_BENCH_ROOT/fixtures/media/pdf --insecure

licenses.json 形如 {"real_scanned.pdf": "public-domain", "gov_report.pdf": "gov-public"}。
"""
from __future__ import annotations

import argparse
import json
import shutil
import ssl
import sys
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

REQUIRED_CLASSES = ("text_layer", "scanned_ocr", "tables")
_TEXT_MIN = 200   # 文本层判定：整档 char_count 阈值
_SCAN_MAX = 20    # 扫描件判定：几乎无文本层


def classify_pdf(path: str, *, max_pages: int = 5) -> dict:
    """真读 PDF 判能满足哪些类（不信文件名）。缺 pdfplumber → loud raise。"""
    try:
        import pdfplumber
    except ImportError as ex:  # pragma: no cover
        raise RuntimeError("需要 pdfplumber 判类：pip -i 阿里源 install pdfplumber") from ex
    char_count = 0
    n_tables = 0
    n_pages = 0
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages[:max_pages]:
                n_pages += 1
                char_count += len(page.extract_text() or "")
                n_tables += len(page.extract_tables() or [])
    except Exception as ex:
        return {"ok": False, "error": f"{type(ex).__name__}: {ex}",
                "char_count": 0, "n_tables": 0, "n_pages": 0, "caps": {}}
    caps = {
        "text_layer": char_count > _TEXT_MIN,
        "scanned_ocr": n_pages > 0 and char_count < _SCAN_MAX,
        "tables": n_tables >= 1,
    }
    return {"ok": n_pages > 0, "char_count": char_count, "n_tables": n_tables,
            "n_pages": n_pages, "caps": caps}


def _sha256_bytes(path: str) -> tuple[str, int]:
    import hashlib
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def _download(url: str, dst: Path, *, insecure: bool) -> bool:
    """国内源优先由调用方排序；此处只管抓。TLS 校验失败 → --insecure 放行（loud warn）。"""
    ctx = None
    if insecure:
        print(f"[fetch] ⚠️ --insecure：跳过 TLS 校验：{url}", file=sys.stderr)
        ctx = ssl._create_unverified_context()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "volc-pdf-fixture/1.0"})
        with urllib.request.urlopen(req, timeout=60, context=ctx) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f)
        return dst.exists() and dst.stat().st_size > 0
    except Exception as ex:
        print(f"[fetch] ✗ 下载失败 {url}: {type(ex).__name__}: {ex}", file=sys.stderr)
        if dst.exists():
            dst.unlink()
        return False


def _load_manifest_entries(manifest: Path) -> tuple[list[str], set[str]]:
    """读现有 manifest（保留注释行）+ 已登记 sha256 集（去重）。"""
    lines: list[str] = []
    seen: set[str] = set()
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            lines.append(line)
            s = line.strip()
            if s and not s.startswith("#"):
                try:
                    e = json.loads(s)
                    if e.get("sha256"):
                        seen.add(e["sha256"])
                except json.JSONDecodeError:
                    pass
    return lines, seen


def _assign_class(caps: dict, needed: list[str]) -> str | None:
    """贪心：优先补更难的 scanned_ocr/tables，其次 text_layer。"""
    for c in ("scanned_ocr", "tables", "text_layer"):
        if c in needed and caps.get(c):
            return c
    return None


def _register(candidates: list[dict], dest: Path, manifest: Path, *, data_root: Path | None) -> int:
    """candidates: [{path, license, source}]。判类 → 贪心补类 → 拷到 dest → 登记。返回 exit code。"""
    dest.mkdir(parents=True, exist_ok=True)
    lines, seen = _load_manifest_entries(manifest)
    covered = {c: False for c in REQUIRED_CLASSES}
    # 已在 manifest 里的类别也算覆盖
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#"):
            try:
                fc = json.loads(s).get("fixture_class")
                if fc in covered:
                    covered[fc] = True
            except json.JSONDecodeError:
                pass

    new_entries: list[dict] = []
    for cand in candidates:
        src = cand["path"]
        info = classify_pdf(src)
        if not info["ok"]:
            print(f"[fetch] ✗ 无法解析(非 PDF/损坏): {src} {info.get('error','')}")
            continue
        needed = [c for c in REQUIRED_CLASSES if not covered[c]]
        cls = _assign_class(info["caps"], needed)
        if cls is None:
            sat = [c for c, v in info["caps"].items() if v]
            print(f"[fetch] – 跳过 {Path(src).name}: 能满足 {sat or '无'}，但这些类已覆盖/不需要")
            continue
        sha, nbytes = _sha256_bytes(src)
        if sha in seen:
            print(f"[fetch] – 跳过 {Path(src).name}: sha256 已登记(去重)")
            continue
        dst = dest / Path(src).name
        if Path(src).resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        # manifest 里 file_path 相对数据根（样本在数据根）
        rel = str(dst.relative_to(data_root)) if (data_root and str(dst).startswith(str(data_root))) else str(dst)
        entry = {"sample_id": f"pdf_{cls}_{sha[:8]}", "file_path": rel,
                 "license": str(cand.get("license") or ""), "fixture_class": cls,
                 "sha256": sha, "note": str(cand.get("source") or "from-dir")}
        new_entries.append(entry)
        seen.add(sha)
        covered[cls] = True
        lic_warn = "" if entry["license"] else "  ⚠️ 缺 license（预检会 fail，请补）"
        print(f"[fetch] ✓ 登记 [{cls}] {Path(src).name} "
              f"char={info['char_count']} tables={info['n_tables']} sha={sha[:12]}{lic_warn}")

    if new_entries:
        with open(manifest, "a", encoding="utf-8") as f:
            for e in new_entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"[fetch] 追加 {len(new_entries)} 条到 {manifest}")

    missing = [c for c in REQUIRED_CLASSES if not covered[c]]
    print(f"[fetch] 类别覆盖: {covered}")
    if missing:
        print(f"[fetch] ❌ 仍缺类别: {missing} —— 需要对应特征的真实 PDF"
              f"（scanned_ocr=无文本层扫描件；tables=含真实表格）。不合成、不冒充。")
        return 3
    print("[fetch] ✅ 三类均已获真实样本并登记。下一步：verify_pdf_fixtures.py 预检。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="fetch/register real PDF fixtures (国内源优先, 判类校验)")
    ap.add_argument("--from-dir", default=None, help="本地目录：登记其中真实 PDF（网络受限首选，不下载）")
    ap.add_argument("--license-map", default=None, help="{basename: license} JSON（--from-dir 必给 license）")
    ap.add_argument("--sources", default=None, help="国内候选源配置 JSON（best-effort 下载）")
    ap.add_argument("--dest", default=None, help="样本落盘目录（默认 $VOLC_DE_BENCH_ROOT/fixtures/media/pdf）")
    ap.add_argument("--manifest", default=str(_REPO_ROOT / "configs" / "pdf_fixture_manifest.jsonl"))
    ap.add_argument("--insecure", action="store_true", help="跳过 TLS 校验（仅下载模式）")
    args = ap.parse_args()

    import os
    data_root = Path(os.environ.get("VOLC_DE_BENCH_ROOT") or (_REPO_ROOT / "fixtures"))
    dest = Path(args.dest) if args.dest else (data_root / "fixtures" / "media" / "pdf")
    manifest = Path(args.manifest)

    candidates: list[dict] = []
    if args.from_dir:
        lic_map = json.loads(Path(args.license_map).read_text(encoding="utf-8")) if args.license_map else {}
        for p in sorted(Path(args.from_dir).glob("*.pdf")):
            candidates.append({"path": str(p), "license": lic_map.get(p.name, ""), "source": "from-dir"})
        if not candidates:
            print(f"[fetch] ❌ {args.from_dir} 下无 *.pdf")
            return 3
    elif args.sources:
        conf = json.loads(Path(args.sources).read_text(encoding="utf-8"))
        tmp = dest / "_download"
        tmp.mkdir(parents=True, exist_ok=True)
        # 每类候选按配置顺序（国内源应排前）逐个试，成一个即够
        for cls, items in conf.get("classes", {}).items():
            for it in items:
                url = it.get("url")
                if not url:
                    continue
                fname = it.get("filename") or Path(url.split("?", 1)[0]).name or f"{cls}.pdf"
                dst = tmp / fname
                print(f"[fetch] ↓ [{cls}] {url}")
                if _download(url, dst, insecure=args.insecure):
                    candidates.append({"path": str(dst), "license": it.get("license", ""),
                                       "source": url})
                    break  # 该类拿到一个就够
    else:
        ap.error("需给 --from-dir 或 --sources")

    return _register(candidates, dest, manifest, data_root=data_root)


if __name__ == "__main__":
    raise SystemExit(main())
