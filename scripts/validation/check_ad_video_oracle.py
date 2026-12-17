#!/usr/bin/env python3
"""AD 视频 dataloader 的独立参照复核（runner/ad_video_oracle.py）。

对一次 dataloader 运行的输出目录：
1. 重新从磁盘上的 stream.bin 核对 sha、用 PyAV demuxer 顺序完整解码被请求的流；
2. 逐目标核对每条路径结果的身份、顺序、重复项、尺寸、状态码和 RGB sha；
3. 用纯 Python 从请求清单 + frames 表重算唯一 GOP 与合并读取区间，与落盘的读取计划比对；
4. 核对 H 的执行位置：Daft runner 与配置一致，Ray 下解码 UDF 的 pid 都不是 driver pid；
5. 给了 --compare-result-json 时，再与另一次运行（如 native vs Ray，或 ARM vs x86 拷过去的同一份输入）逐目标
   比对：请求清单 rollup 与冻结输入的可移植指纹（版本号 + 内容 sha，不含机器路径）必须相同，
   每个 (path, batch_id, slot) 的状态与 RGB sha 必须相同。

PSNR 只在运行内（停表后、像素还在内存）记录；这里只做逐字节门禁。任一项不过退出码 1。

  python scripts/validation/check_ad_video_oracle.py --result-json $OUT/dl_s0_r1_native_result.json \\
      --compare-result-json $OUT/dl_s0_r1_ray_result.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _run_result(path: str) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return value.get("pipeline_ad_video_gop_dataloader") or value.get("run_result") or value


def _results_by_key(run_result: dict) -> dict[tuple[str, str, int], tuple[str, str | None, str | None]]:
    import lance
    rows = lance.dataset(run_result["lance_outputs"]["ad_video_target_results"]).to_table(
        columns=["path", "batch_id", "slot", "status", "failure_code", "rgb_sha256"]).to_pylist()
    return {(r["path"], r["batch_id"], int(r["slot"])): (r["status"], r["failure_code"], r["rgb_sha256"]) for r in rows}


def check(run_result: dict) -> dict:
    from runner.ad_video_gop_dataloader import dataloader_gates
    out = Path(run_result["lance_outputs"]["ad_video_requests"]).parent
    frozen = run_result["frozen_input"]
    facts = {"paths": run_result["scope"]["paths"], "path_metrics": run_result.get("path_metrics") or {},
             "rounds_consistent": run_result.get("rounds_consistent"), "timing_boundary": run_result.get("timing_boundary"),
             "exec_config": run_result.get("exec_config") or {}}
    return dataloader_gates(out, frozen["frames_uri"], frozen["streams_uri"], frozen, facts,
                            stream_root=frozen.get("stream_root"))


def compare(a: dict, b: dict) -> dict:
    from runner.ad_video_gop_dataloader import FREEZE_KEYS
    ra, rb = _results_by_key(a), _results_by_key(b)
    diff = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
    return {"request_rollup_equal": a["request_rollup_sha256"] == b["request_rollup_sha256"],
            "frozen_input_equal": all(a["frozen_input"].get(k) == b["frozen_input"].get(k) for k in FREEZE_KEYS),
            "input_fingerprint_equal": a["fingerprints"]["input_fingerprint"] == b["fingerprints"]["input_fingerprint"],
            "targets_compared": len(set(ra) | set(rb)), "targets_identical": len(set(ra) | set(rb)) - len(diff),
            "differences": [list(k) for k in diff[:20]],
            "runners": [a.get("exec_config", {}).get("daft_runner"), b.get("exec_config", {}).get("daft_runner")]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result-json", required=True, help="dataloader 的 --result-json")
    ap.add_argument("--compare-result-json", help="另一次运行（同一请求清单）的 --result-json，逐目标对拍")
    ap.add_argument("--out-json")
    args = ap.parse_args()
    a = _run_result(args.result_json)
    report = {"primary": check(a)}
    ok = report["primary"]["all_ok"]
    if args.compare_result_json:
        b = _run_result(args.compare_result_json)
        report["secondary"] = check(b)
        report["cross_run"] = compare(a, b)
        cr = report["cross_run"]
        ok = ok and report["secondary"]["all_ok"] and cr["request_rollup_equal"] and cr["frozen_input_equal"] \
            and cr["input_fingerprint_equal"] and not cr["differences"] and cr["targets_compared"] > 0
    report["ok"] = ok
    text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    if args.out_json:
        Path(args.out_json).write_text(text, encoding="utf-8")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
