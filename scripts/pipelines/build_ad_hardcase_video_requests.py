#!/usr/bin/env python3
"""联合产线 pipeline_ad_hardcase_video 的 S2（计时外）：S1 hc_events → 按 sample_token 去重 → R1 请求清单冻结。

输出目录下写 ad_hcv_requests.jsonl（S3 各路线 / 各 runner / 各机器用 --request-file 复用）与
ad_hcv_request_freeze.json（S1 与视频入湖的同源指纹、token 覆盖、与独立重算的对拍门禁）。门禁不过退出码 1。

  python scripts/pipelines/build_ad_hardcase_video_requests.py --hardcase-result $OUT/s1_result.json \\
      --ingest-result $OUT/ingest_s10_result.json --tables-dir $VOLC_DE_BENCH_ROOT/fixtures/nusc_tables/v1.0-mini \\
      --out-dir $OUT/s2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hardcase-result", required=True, help="S1 run_ad_hardcase.py 的 --result-json（J 关闭）")
    ap.add_argument("--ingest-result", required=True, help="视频入湖 run_ad_video_ingest.py 的 --result-json")
    ap.add_argument("--tables-dir", required=True, help="S1 用的 nuScenes 元数据 Lance 目录（独立重算历史 sample）")
    ap.add_argument("--stream-root", help="streams 表 stream_key 的根目录；默认取入湖记录")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    import daft
    daft.set_runner_native()
    from runner.ad_hardcase_video import FREEZE_FILE, freeze_hardcase_video_requests, load_json
    freeze = freeze_hardcase_video_requests(load_json(args.hardcase_result), load_json(args.ingest_result),
                                            args.tables_dir, args.out_dir, stream_root=args.stream_root)
    brief = {k: freeze[k] for k in ("request_rollup_sha256", "n_batches", "n_targets", "token_coverage")}
    brief["s1"] = {k: freeze["s1"][k] for k in ("tier", "n_events", "n_tokens", "tokens_sha256", "image_scope")}
    brief["gates"] = freeze["gates"]["gates"]
    brief["freeze"] = str(Path(args.out_dir) / FREEZE_FILE)
    if not freeze["gates"]["all_ok"]:
        brief["details"] = freeze["gates"]["details"]
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if freeze["gates"]["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
