#!/usr/bin/env python3
"""Download, build and check the fixed inputs of the seven active pipelines.

The contract is configs/pipelines/primary7_datasets.json; the logic lives in runner/primary7_datasets.py.

  python scripts/data/primary7_datasets.py plan                       # sources, raw layout, outputs
  python scripts/data/primary7_datasets.py download pdf --only pdfa-eng-train-0000.tar
  python scripts/data/primary7_datasets.py build pdf --workers 16     # extract + write the fixed output
  python scripts/data/primary7_datasets.py check pdf                  # output vs build record

Data root: $VOLC_DE_BENCH_ROOT. AD and vector search prepare their own inputs and are rejected here.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runner import primary7_datasets as p7  # noqa: E402

NAMES = ("text", "image", "audio", "video", "pdf")


def cmd_plan(args) -> int:
    contract = p7.load_contract()
    root = p7.data_root()
    for name, spec in contract["datasets"].items():
        if args.name and name != args.name:
            continue
        if spec.get("unchanged"):
            print(f"[{name}] {spec['case_id']} {spec['dataset']}: {spec['unchanged']}")
            continue
        src = spec["source"]
        where = src.get("repo") or src.get("base_url")
        layout = spec.get("archive_glob") or spec.get("shard_glob")
        outputs = {k: v for k, v in spec["output"].items()}
        print(f"[{name}] {spec['case_id']} {spec['dataset']}\n  source: {where} {src.get('include') or src.get('files')}"
              f"\n  raw:    {root / spec['raw_dir']}/{layout}\n  output: {json.dumps(outputs, ensure_ascii=False)}"
              f"\n  task:   {spec['task']}")
    return 0


def cmd_download(args) -> int:
    spec = p7.spec_for(args.name)
    root = p7.data_root()
    raw = root / spec["raw_dir"]
    raw.mkdir(parents=True, exist_ok=True)
    src = spec["source"]
    if args.scale and not args.only:
        args.only = p7.scale_selection(spec)["download"]
    if src["type"] == "hf":
        includes = args.only or src["include"]
        command = [sys.executable, str(ROOT / "scripts/data/hf_snapshot_download.py"), src["repo"],
                   "--repo-type", "dataset", "--local-dir", str(raw)]
        for pattern in includes:
            command += ["--include", pattern]
        if args.list:
            command.append("--list")
        return subprocess.run(command, check=False).returncode
    files = p7.expand_url_files(src["files"])
    if args.only:
        import fnmatch
        files = [f for f in files if any(fnmatch.fnmatch(f, pat) for pat in args.only)]
    if args.list:
        print("\n".join(src["base_url"] + f for f in files))
        return 0
    for name in files:
        rc = subprocess.run(["curl", "-fL", "-C", "-", "--retry", "5", "-o", str(raw / name), src["base_url"] + name],
                            check=False).returncode
        if rc:
            print(f"download failed: {name} rc={rc}", file=sys.stderr)
            return rc
    return 0


def cmd_build(args) -> int:
    sel = p7.scale_selection(p7.spec_for(args.name))["build"] if args.scale else {}
    only = args.only or sel.get("only")
    limit = args.limit or sel.get("limit", 0)
    if args.name == "text":
        record = p7.build_text(limit_rows=limit, only=only)
    else:
        record = p7.build_files(args.name, limit=limit, per_split_limit=args.per_split_limit or sel.get("per_split_limit", 0),
                                only=only, workers=args.workers)
    print(json.dumps({k: v for k, v in record.items() if k not in ("archives", "shards")}, ensure_ascii=False, indent=1))
    return 0


def cmd_check(args) -> int:
    result = p7.check(args.name)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="print sources, raw layout and fixed outputs")
    plan.add_argument("name", nargs="?", default=None)
    plan.set_defaults(func=cmd_plan)
    dl = sub.add_parser("download", help="download upstream files into raw_dir (TLS verified)")
    dl.add_argument("name", choices=NAMES)
    dl.add_argument("--only", action="append", help="exact file name or HF glob; repeatable; default = contract include list")
    dl.add_argument("--list", action="store_true", help="list matching upstream files only")
    dl.add_argument("--scale", action="store_true", help="download the contract's scale_estimate selection")
    dl.set_defaults(func=cmd_download)
    build = sub.add_parser("build", help="extract archives and write the fixed output with a build record")
    build.add_argument("name", choices=NAMES)
    build.add_argument("--limit", type=int, default=0, help="keep the first N samples (by sample_id) or text rows; 0 = all")
    build.add_argument("--workers", type=int, default=8, help="parallel sha256 workers")
    build.add_argument("--only", action="append", help="archive / shard name or glob relative to raw_dir; repeatable")
    build.add_argument("--per-split-limit", type=int, default=0, help="first N samples per split (audio: per locale/subset)")
    build.add_argument("--scale", action="store_true", help="apply the contract's scale_estimate selection")
    build.set_defaults(func=cmd_build)
    chk = sub.add_parser("check", help="compare the written output with its build record")
    chk.add_argument("name", choices=NAMES)
    chk.set_defaults(func=cmd_check)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
