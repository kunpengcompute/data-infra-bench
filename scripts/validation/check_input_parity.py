#!/usr/bin/env python3
"""
相2 输入对等校验:确认双引擎输入真正同源,排除 fixture 漂移。

文本路径:Daft 读 Lance / DJ 读 JSONL mirror。
媒体迁移路径:Daft 读 canonical media Lance / DJ 读同一 Lance 导出的 JSONL mirror。
媒体旧路径:file_manifest 仅作为 smoke/debug fallback。

判定:
- lance 类(文本):lance.count_rows() == jsonl 行数,且按存储序对 field 值取 sha256 一致 → PASS。
- canonical_media 类(媒体):Lance 行集合、mirror 行集合、sidecar 三锚一致 → PASS。
- file_manifest 类(媒体 fallback):manifest 行数>0,抽样 file_path 存在 → PASS。

用法:
    export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT
    python scripts/validation/check_input_parity.py            # 默认核四个双引擎任务
    python scripts/validation/check_input_parity.py --tasks pipeline_text_fineweb_full_min video_clip_etl
需在有 lance 的 env(xarch)跑;读不到 Lance 时该项报 SKIP 而非误判。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_SIM_ROOT = Path(__file__).resolve().parents[2]
if str(_SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SIM_ROOT))

from runner import canonical_contract as cc  # noqa: E402
from runner.input_loader import resolve_task_input  # noqa: E402
from paths import resolve_data_path, resolve_sim_path  # noqa: E402

DEFAULT_TASKS = [
    "pipeline_text_fineweb_full_min",
    "video_clip_etl",
    "audio_asr_prep",
    "image_laion_clean",
]

MEDIA_CANONICAL = {
    "image_laion_clean": {"kind": "image", "source_dataset": "laion_subset"},
    "audio_asr_prep": {"kind": "audio", "source_dataset": "librispeech"},
    "video_clip_etl": {"kind": "video", "source_dataset": "msrvtt"},
}


def _sha256_texts(texts) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(repr(t).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _check_lance(task_id: str, ri: dict) -> dict:
    lance_path = ri.get("lance_path")
    jsonl_path = ri.get("jsonl_path")
    field = ri.get("field", "text")
    res = {"task": task_id, "kind": "lance", "field": field,
           "lance_path": str(lance_path), "jsonl_path": str(jsonl_path)}
    if not jsonl_path or not Path(jsonl_path).is_file():
        return {**res, "status": "FAIL", "why": "jsonl_mirror 缺失"}
    # jsonl 侧
    jtexts = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                jtexts.append(json.loads(line).get(field))
    res["jsonl_rows"] = len(jtexts)
    # lance 侧
    try:
        import lance
        tbl = lance.dataset(str(lance_path)).to_table(columns=[field])
        ltexts = tbl.column(field).to_pylist()
    except Exception as e:
        return {**res, "status": "SKIP", "why": f"读 lance 失败(需 xarch env): {e}", "jsonl_rows": len(jtexts)}
    res["lance_rows"] = len(ltexts)
    if len(ltexts) != len(jtexts):
        return {**res, "status": "FAIL", "why": f"行数不等 lance={len(ltexts)} jsonl={len(jtexts)}"}
    jh, lh = _sha256_texts(jtexts), _sha256_texts(ltexts)
    res["jsonl_sha256"], res["lance_sha256"] = jh[:16], lh[:16]
    if jh != lh:
        # 同序不等时再判定是否仅顺序差异(集合相等)
        same_set = sorted(map(repr, jtexts)) == sorted(map(repr, ltexts))
        return {**res, "status": "FAIL",
                "why": "内容 sha256 不一致" + ("(但集合相等=仅顺序差异)" if same_set else "(集合也不等=真漂移)")}
    return {**res, "status": "PASS", "why": "行数+按序内容 sha256 完全一致"}


def _check_manifest(task_id: str, ri: dict) -> dict:
    field = ri.get("field", "file_path")
    paths = ri.get("data") or []
    res = {"task": task_id, "kind": "file_manifest", "field": field,
           "manifest": ri.get("dataset_uri"), "rows": len(paths)}
    if not paths:
        return {**res, "status": "FAIL", "why": "manifest 为空"}
    # 抽样存在性(头/中/尾各取若干),避免全量 stat
    idxs = sorted({0, len(paths) // 2, len(paths) - 1,
                   *range(min(5, len(paths)))})
    missing = [paths[i] for i in idxs if not Path(paths[i]).exists()]
    if missing:
        return {**res, "status": "FAIL", "why": f"抽样 file_path 不存在: {missing[:3]}"}
    return {**res, "status": "PASS",
            "why": f"两引擎读同一 manifest;抽样 {len(idxs)} 个 file_path 均存在"}


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _check_canonical_media(task_id: str, spec: dict) -> dict:
    kind = spec["kind"]
    source = spec["source_dataset"]
    base = resolve_data_path(f"fixtures/canonical/{source}_{kind}")
    lance_path = Path(str(base) + ".lance")
    mirror_path = Path(str(base) + ".mirror.jsonl")
    meta_path = Path(str(base) + ".mirror.meta.json")
    res = {
        "task": task_id,
        "kind": "canonical_media",
        "modality": kind,
        "lance_path": str(lance_path),
        "mirror_path": str(mirror_path),
        "meta_path": str(meta_path),
    }

    missing = [str(p) for p in (lance_path, mirror_path, meta_path) if not p.exists()]
    if missing:
        return {**res, "status": "MISSING", "why": f"canonical media 产物缺失: {missing}"}

    try:
        import lance

        lance_rows = lance.dataset(str(lance_path)).to_table().to_pylist()
    except Exception as e:
        return {**res, "status": "SKIP", "why": f"读 canonical Lance 失败(需 xarch env): {e}"}

    mirror_rows = _load_jsonl(mirror_path)
    with open(meta_path, encoding="utf-8") as f:
        sidecar = json.load(f)
    errors = cc.check_lance_mirror_parity(lance_rows, mirror_rows, sidecar)
    fp = cc.content_fingerprint(lance_rows) if lance_rows else None
    rollup = cc.checksum_rollup(lance_rows) if lance_rows else None

    out = {
        **res,
        "rows": len(lance_rows),
        "mirror_rows": len(mirror_rows),
        "input_fingerprint": fp,
        "checksum_rollup": rollup,
    }
    if errors:
        return {**out, "status": "FAIL", "why": "; ".join(errors)}
    if not lance_rows:
        return {**out, "status": "FAIL", "why": "canonical Lance 为空"}
    return {**out, "status": "PASS", "why": "canonical Lance + JSONL mirror + sidecar 三锚一致"}


def main() -> None:
    ap = argparse.ArgumentParser(description="相2 输入对等校验(文本 Lance↔JSONL;媒体 canonical Lance↔mirror)")
    ap.add_argument("--tasks", nargs="*", default=DEFAULT_TASKS)
    ap.add_argument("--require-canonical-media", action="store_true",
                    help="媒体任务必须存在 canonical Lance/mirror/meta；缺失则 FAIL。默认缺失时回退 file_manifest smoke。")
    args = ap.parse_args()

    rows = []
    for tid in args.tasks:
        task = json.load(open(resolve_sim_path(f"tasks/{tid}.json"), encoding="utf-8"))
        ri = resolve_task_input(task)
        kind = ri.get("kind")
        if tid in MEDIA_CANONICAL:
            media = _check_canonical_media(tid, MEDIA_CANONICAL[tid])
            if media["status"] != "MISSING":
                rows.append(media)
            elif args.require_canonical_media:
                rows.append({**media, "status": "FAIL"})
            elif kind == "file_manifest":
                fallback = _check_manifest(tid, ri)
                rows.append({**fallback, "why": fallback["why"] + " (canonical media 缺失,回退旧口径)"})
            else:
                rows.append(media)
        elif kind == "lance":
            rows.append(_check_lance(tid, ri))
        elif kind == "file_manifest":
            rows.append(_check_manifest(tid, ri))
        else:
            rows.append({"task": tid, "kind": kind, "status": "SKIP", "why": "非双引擎对等口径"})

    print("\n===== 输入对等校验 =====")
    worst = "PASS"
    for r in rows:
        line = f"[{r['status']:4}] {r['task']:38} kind={r['kind']:13} {r.get('why','')}"
        extra = []
        if "lance_rows" in r:
            extra.append(f"lance={r['lance_rows']}/jsonl={r['jsonl_rows']}")
        if "rows" in r and r["kind"] == "file_manifest":
            extra.append(f"rows={r['rows']}")
        if r["kind"] == "canonical_media":
            extra.append(f"rows={r.get('rows')}/mirror={r.get('mirror_rows')}")
            if r.get("input_fingerprint"):
                extra.append(f"fp={r['input_fingerprint'][:12]}")
            if r.get("checksum_rollup"):
                extra.append(f"rollup={r['checksum_rollup'][:12]}")
        if extra:
            line += "  (" + ", ".join(extra) + ")"
        print(line)
        if r["status"] == "FAIL":
            worst = "FAIL"
        elif r["status"] != "PASS" and worst != "FAIL":
            worst = "SKIP"
    print(f"\n总判定: {worst}")
    sys.exit(1 if worst == "FAIL" else 0)


if __name__ == "__main__":
    main()
