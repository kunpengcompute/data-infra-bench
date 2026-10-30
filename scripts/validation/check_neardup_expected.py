#!/usr/bin/env python3
"""按冻结源文档 ID 核对一次去重产物与 fixture 期望（任一引擎）。

    # Daft：主产物 Lance
    python scripts/validation/check_neardup_expected.py --expected <fixture>.expected.json --lance <out>.lance
    # DJ：cluster_profile include_output_export=true 时的导出 JSONL（结果 JSON 的 api_timings.data_juicer.export_path）
    python scripts/validation/check_neardup_expected.py --expected <fixture>.expected.json --jsonl <export>.jsonl

退出码 0 = 与期望完全一致；1 = 不一致（打印差异样例）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from runner.id_expectations import compare_kept_ids, load_expected, verify_expected_hash  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--expected", required=True)
    ap.add_argument("--manifest", default=None,
                    help="fixture manifest with expected_sha256 (default: <fixture>.manifest.json next to --expected)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--lance")
    src.add_argument("--jsonl")
    args = ap.parse_args()

    manifest = args.manifest or str(args.expected).replace(".expected.json", ".manifest.json")
    hash_error = verify_expected_hash(args.expected, manifest)
    if hash_error:
        raise SystemExit(f"[FAIL] {hash_error}")
    expected = load_expected(args.expected)
    id_field = expected["id_field"]
    if args.lance:
        import lance
        ids = lance.dataset(args.lance).to_table(columns=[id_field]).column(id_field).to_pylist()
    else:
        ids = []
        with open(args.jsonl, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                row = json.loads(line)
                if id_field not in row:
                    raise SystemExit(f"{args.jsonl}:{n} lacks {id_field!r}; the engine dropped the ID column")
                ids.append(row[id_field])
    report = compare_kept_ids(expected, ids)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
