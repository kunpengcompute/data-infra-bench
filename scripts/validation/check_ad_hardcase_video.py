#!/usr/bin/env python3
"""联合产线 pipeline_ad_hardcase_video 的跨路线逐目标对拍（计时外），并写出联合 run_result。

输入一份 S2 冻结记录与多次 S3 运行（每次运行的 dataloader --result-json，可含多条路线）：
0. S1（A–I，J=off）：按原 pipeline_ad_hardcase_nuscenes 合同去掉 J 项重跑 golden，devkit oracle 报告须通过且核的是
   同一次 S1（hc_events 路径、输入指纹、事件身份指纹），事件 token / 身份指纹须与 S2 冻结时相同，S2 同源门禁须通过；
1. 冻结 JSONL 的 rollup 复核；每次运行的请求 rollup、冻结输入指纹、线程档、计时口径必须相同；
2. B1/B2/SEQ 必须跑在开源 Lance（默认 8.0.1），E 必须是正式基线引擎（generation=current）；
3. 用冻结清单建一次独立 oracle（从 stream.bin 顺序完整解码），对每次运行从落盘表重算 dataloader 门禁；
4. 每个 (运行, 路线, batch_id, slot) 的状态与 RGB sha 与 oracle 逐个比较，路线之间再两两比较；
5. 要求的 runner × 路线全部到齐（默认 native/ray × b1/b2/e/seq），缺一条即不过。

E 路线的结果表由 media fork 环境写出，本脚本须在能读两种表的环境（media fork 环境）里运行。任一项不过退出码 1。

  python scripts/validation/check_ad_hardcase_video.py --freeze $OUT/s2/ad_hcv_request_freeze.json \\
      --run b_native=$OUT/b_native_result.json --run b_ray=$OUT/b_ray_result.json \\
      --run e_native=$OUT/e_native_result.json --run e_ray=$OUT/e_ray_result.json \\
      --hardcase-result $OUT/s1_result.json --s1-oracle-report $OUT/s1_oracle.json \\
      --out-dir $OUT/compare --result-json $OUT/hcv_result.json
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
    ap.add_argument("--freeze", required=True, help="S2 的 ad_hcv_request_freeze.json")
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=RESULT_JSON",
                    help="一次 S3 运行的 dataloader --result-json；可重复")
    ap.add_argument("--require-paths", default="b1,b2,e,seq")
    ap.add_argument("--require-runners", default="native,ray")
    ap.add_argument("--b-lance-version", default=None, help="B 路线要求的开源 Lance 版本（默认 7.0.0）")
    ap.add_argument("--hardcase-result", required=True,
                    help="S1 run_ad_hardcase.py 的 --result-json（J 关闭）：A–I 按原合同去 J 项重跑 golden，事件指纹须与冻结时相同")
    ap.add_argument("--s1-oracle-report", required=True,
                    help="S1 的 check_ad_hardcase_oracle.py --report-json（devkit 独立重算，须核的是同一次 S1）")
    ap.add_argument("--out-dir", required=True, help="写 ad_hcv_target_matrix.lance")
    ap.add_argument("--result-json", help="联合 run_result（check_golden_acceptance --core-set deep_extension）")
    args = ap.parse_args()

    from runner.ad_hardcase_video import B_ROUTE_LANCE_VERSION, PIPELINE_ID, cross_route_check, load_json
    runs = []
    for item in args.run:
        label, sep, path = item.partition("=")
        if not sep or not label or not path:
            raise SystemExit(f"--run 须为 LABEL=RESULT_JSON：{item!r}")
        runs.append((label, load_json(path)))
    freeze_path = Path(args.freeze)
    result = cross_route_check(
        load_json(freeze_path), freeze_path.parent, runs,
        require_paths=[x for x in args.require_paths.split(",") if x],
        require_runners=[x for x in args.require_runners.split(",") if x],
        b_lance_version=args.b_lance_version or B_ROUTE_LANCE_VERSION,
        hardcase_result=load_json(args.hardcase_result), s1_oracle_report=load_json(args.s1_oracle_report),
        out_dir=args.out_dir)
    result["request_freeze"]["freeze_json"] = str(freeze_path)
    result["s1"].update({"result_json": args.hardcase_result, "oracle_report_json": args.s1_oracle_report})
    for f, (label, _) in zip(result["runs"], runs):
        f["result_json"] = dict(x.split("=", 1) for x in args.run)[label]
    text = json.dumps({PIPELINE_ID: result}, ensure_ascii=False, indent=2, default=str)
    if args.result_json:
        Path(args.result_json).write_text(text, encoding="utf-8")
    brief = {"formal": result["formal"], "gates": result["gates"]["gates"], "cross_route": result["cross_route"],
             "scope": result["scope"]}
    if not result["gates"]["all_ok"]:
        brief["details"] = result["gates"]["details"]
    print(json.dumps(brief, ensure_ascii=False, indent=2, default=str))
    return 0 if result["gates"]["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
