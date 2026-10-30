#!/usr/bin/env python3
"""首轮 fair_e2e / perf 正式对比 —— audio/video 两层表（设计裁定 2026-07-03 主线）。

用已闭环的两层链路产第一批可评审性能证据（不再补实现对称性）：
- 每模态跑 warmup + rounds 轮，**子进程隔离每轮**（新 Daft/Ray 状态 = 公平），取分段耗时中位数；
- 每轮都校验 correctness（count_compare_status / gate_ok / physical）——任一轮不过 → 整体 fail；
- 附 perf_lock（fair_e2e：env/线程/governor/lifecycle 证据）+ env fingerprint + bench summary digest。

输出保持 设计要求：ARM/x86 双架构（各机各跑一次本脚本）、source_object_fingerprint /
spec_fingerprint / input parity gate、parent_id derived_count compare、physical products check、
object_stage_s / fanout_stage_s / derived_stage_s / total_e2e_s、perf_lock / env fingerprint /
bench summary digest。

用法（每台 benchmark 主机各运行一次）::

    # audio（Daft+Ray 并行 fanout vs DJ 顺序）
    python scripts/bench/bench_two_layer.py --modality audio \\
        --task tasks/audio_asr_prep_canonical.json \\
        --objects-lance $DE/fixtures/canonical/librispeech_audio.lance \\
        --spec '{"strategy":"fixed_interval_ms","interval_ms":1000}' \\
        --use-ray --rounds 3 --warmup 1 --out out/bench_audio_$(uname -m).json

    # video（keyframe fanout，固化 tolerance profile）
    python scripts/bench/bench_two_layer.py --modality video \\
        --task tasks/video_vectorize_cpu.json \\
        --objects-lance $DE/fixtures/canonical/msrvtt_video.lance \\
        --spec '{"strategy":"keyframe"}' \\
        --rounds 3 --warmup 1 --out out/bench_video_$(uname -m).json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _median(xs: list[float]) -> float:
    import statistics
    return round(statistics.median(xs), 6) if xs else 0.0


def aggregate_rounds(records: list[dict]) -> dict:
    """聚合测量轮记录（纯函数，可单测）：分段耗时中位数 + correctness 一致性。

    correctness_stable：所有轮 count_compare_status 与 gate_ok 一致且合格（audio 还看 final_ok/physical）。
    total 用**每轮求和再取中位数**（daft_total=object+daft_fanout，dj_total=object+dj_fanout）。
    """
    if not records:
        raise ValueError("no measure-round records to aggregate")
    obj = [float(r["object_stage_s"]) for r in records]
    daft_fan = [float(r["daft_fanout_stage_s"]) for r in records]
    dj_fan = [float(r["dj_fanout_stage_s"]) for r in records]
    daft_total = [float(r["object_stage_s"]) + float(r["daft_fanout_stage_s"]) for r in records]

    statuses = {r.get("count_compare_status") for r in records}
    gates = {bool(r.get("gate_ok")) for r in records}
    finals = {bool(r.get("final_ok", True)) for r in records}
    modality = records[0].get("modality")
    # video: exact/tolerance 合格；audio: exact 合格（plannable 强制 exact）
    ok_statuses = {"exact", "tolerance"} if modality == "video" else {"exact"}
    correctness_stable = (
        len(statuses) == 1 and statuses.issubset(ok_statuses)
        and gates == {True} and finals == {True}
    )
    daft_seg = records[0].get("daft_segments") or records[0].get("daft_frames")
    dj_seg = records[0].get("dj_segments") or records[0].get("dj_frames")
    daft_med = _median(daft_fan)
    dj_med = _median(dj_fan)
    return {
        "rounds": len(records),
        "object_stage_s_median": _median(obj),
        "daft_fanout_stage_s_median": daft_med,
        "dj_fanout_stage_s_median": dj_med,
        "derived_stage_s_median": 0.0,  # 本轮两条链派生层为空
        # D8（设计裁定）：object stage 是 Daft 跑一次喂两侧的**共享 prep**，不得计入 DJ E2E。
        # 只报真 Daft 全链 total + 跨引擎**fanout 段**对比；DJ 真 E2E 需 DJ 自己的对象层（未测）。
        "daft_total_e2e_s_median": _median(daft_total),
        "dj_scope": "fanout_only",
        "dj_e2e_note": "object_stage 是 Daft 共享 prep；DJ 侧只测 fanout 段，DJ 真 E2E 需 DJ 对象层（未测）",
        "fanout_speedup_daft_over_dj": round(dj_med / daft_med, 3) if daft_med > 0 else None,
        "count_compare_status": records[-1].get("count_compare_status"),
        "correctness_stable": correctness_stable,
        "daft_segments": daft_seg, "dj_segments": dj_seg,
        "daft_parallel": records[-1].get("daft_parallel"),
        "per_round_daft_fanout_s": [round(x, 4) for x in daft_fan],
        "per_round_dj_fanout_s": [round(x, 4) for x in dj_fan],
    }


def _round_cmd(args, json_out: str, seg_out: str, seg_dir: str, dj_out: str) -> list[str]:
    py = sys.executable
    if args.modality == "audio":
        cmd = [py, "scripts/pipelines/run_two_layer_audio.py",
               "--task", args.task, "--objects-lance", args.objects_lance,
               "--spec", args.spec, "--segments-out", seg_out, "--seg-dir", seg_dir,
               "--dj-out", dj_out, "--json-out", json_out]
        if args.use_ray:
            cmd.append("--use-ray")
        if args.fanout_partitions:
            cmd += ["--fanout-partitions", str(args.fanout_partitions)]
        if args.ray_num_cpus:  # strict 机器模式：硬限 Ray 核预算
            cmd += ["--ray-num-cpus", str(args.ray_num_cpus)]
    else:
        cmd = [py, "scripts/pipelines/compare_fanout_engines.py",
               "--task", args.task, "--objects-lance", args.objects_lance,
               "--spec", args.spec, "--segments-out", seg_out, "--dj-out", dj_out,
               "--json-out", json_out]
        if args.use_ray:  # video 真并行抽帧（P-4 修假扫描：之前视频分支不传→改 F 无效）
            cmd.append("--use-ray")
        if args.fanout_partitions:
            cmd += ["--fanout-partitions", str(args.fanout_partitions)]
        if args.ray_num_cpus:
            cmd += ["--ray-num-cpus", str(args.ray_num_cpus)]
    return cmd


def _bench_digest(payload: dict) -> str:
    """bench summary digest：对同源锚 + spec + 引擎变体 + 中位耗时 + 计数的规范 json 取 sha256。"""
    keys = ("modality", "spec_fingerprint", "source_object_fingerprint", "engine_variant",
            "machine_mode", "machine_resource", "arch", "aggregate")
    canon = {k: payload.get(k) for k in keys}
    return hashlib.sha256(json.dumps(canon, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="首轮 fair_e2e/perf 正式对比 —— audio/video 两层表")
    ap.add_argument("--modality", required=True, choices=["audio", "video"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--objects-lance", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--rounds", type=int, default=3, help="测量轮数（中位数）")
    ap.add_argument("--warmup", type=int, default=1, help="预热轮数（丢弃）")
    ap.add_argument("--use-ray", action="store_true", help="audio：Daft+Ray 并行 fanout（engine-best）")
    ap.add_argument("--fanout-partitions", type=int, default=None)
    ap.add_argument("--ray-num-cpus", type=int, default=None, help="（strict 自动派生；也可手动）Ray 核预算")
    ap.add_argument("--machine-mode", choices=["strict", "best", "initial"], default="best",
                    help="机器对比模式：strict=硬限资源等预算跨机对比；best=各机满配最佳；initial=出厂默认态。"
                         "引擎恒 engine-best（各跑最快形态），本维度只管机器级资源包络")
    ap.add_argument("--perf-lock-profile", default=None,
                    help="不传=按 machine-mode 派生（strict→arch_fair / best→engine_best / initial→initial）")
    ap.add_argument("--cpu-budget", type=int, default=None,
                    help="strict 模式的核预算（跨机相等）；派生 ray_num_cpus/fanout_partitions/dj_np")
    ap.add_argument("--out", required=True, help="bench 记录 JSON 输出")
    args = ap.parse_args()

    # ---- machine-mode → perf_lock profile + 资源包络（引擎恒 engine-best）----
    _MODE_PROFILE = {"strict": "arch_fair", "best": "engine_best", "initial": "initial"}
    perf_lock_profile = args.perf_lock_profile or _MODE_PROFILE[args.machine_mode]
    if args.machine_mode == "strict":
        if not args.cpu_budget:
            ap.error("--machine-mode strict 需 --cpu-budget N（跨机等预算硬限）")
        if args.ray_num_cpus is None:
            args.ray_num_cpus = args.cpu_budget       # 硬限 Ray 核
        if args.fanout_partitions is None:
            args.fanout_partitions = args.cpu_budget  # 切片分区 ≤ 预算

    spec = json.loads(args.spec)
    engine_variant = "daft_ray" if args.use_ray else "daft_native"  # video 也认 use_ray(P-4 修假扫描)

    measure_records: list[dict] = []
    all_records: list[dict] = []
    work = tempfile.mkdtemp(prefix="bench2l_")
    t_start = time.perf_counter()
    total = args.warmup + args.rounds
    for i in range(total):
        is_warmup = i < args.warmup
        jo = os.path.join(work, f"round_{i}.json")
        seg_out = os.path.join(work, f"seg_{i}.lance")
        seg_dir = os.path.join(work, f"segdir_{i}")
        dj_out = os.path.join(work, f"dj_{i}.jsonl")
        cmd = _round_cmd(args, jo, seg_out, seg_dir, dj_out)
        r = subprocess.run(cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True)
        tag = "warmup" if is_warmup else f"measure[{i - args.warmup}]"
        if r.returncode != 0 or not os.path.exists(jo):
            print(f"[bench] round {i} ({tag}) FAILED rc={r.returncode}\n{r.stderr[-2000:]}")
            return 3
        rec = json.loads(Path(jo).read_text())
        all_records.append(rec)
        print(f"[bench] round {i} ({tag}): daft_fanout={rec['daft_fanout_stage_s']}s "
              f"dj_fanout={rec['dj_fanout_stage_s']}s status={rec['count_compare_status']} "
              f"gate_ok={rec['gate_ok']}")
        if not is_warmup:
            measure_records.append(rec)

    agg = aggregate_rounds(measure_records)
    wall_s = round(time.perf_counter() - t_start, 3)

    # ---- perf_lock（按 machine-mode 派生的 profile 记证据）----
    from runner.perf_lock import evaluate_perf_lock
    task_doc = json.loads(Path(_REPO_ROOT / args.task).read_text())
    # 两层表用显式分段计时（非 lazy end-materialize）；strict 才声明核预算（仅记录，不强制 ray==dj）。
    cluster_profile: dict = {}
    if args.cpu_budget:
        cluster_profile["ray_num_cpus"] = args.cpu_budget
        cluster_profile["dj_np"] = args.cpu_budget
    synth_result = {"status": "ok", "metrics": {"output_rows": agg.get("daft_segments") or 0}}
    perf_lock = evaluate_perf_lock(
        perf_lock_profile, cluster_profile=cluster_profile, task=task_doc,
        task_path=args.task, engine_id=engine_variant, mode="timing", result=synth_result)

    payload = {
        "bench": "two_layer_fair_e2e_v1",
        "modality": args.modality,
        "engine_variant": engine_variant,
        "engine_policy": "engine_best",  # 引擎恒各跑最快形态
        "machine_mode": args.machine_mode,  # strict | best | initial（机器级资源包络）
        "machine_resource": {"cpu_budget": args.cpu_budget, "ray_num_cpus": args.ray_num_cpus,
                             "fanout_partitions": args.fanout_partitions},
        "perf_lock_profile": perf_lock_profile,
        "arch": platform.machine(),
        "hostname": platform.node(),
        "spec": spec,
        "spec_fingerprint": all_records[-1]["spec_fingerprint"],
        "source_object_fingerprint": all_records[-1]["source_object_fingerprint"],
        "objects_in": all_records[-1]["objects_in"],
        "surviving": all_records[-1]["surviving"],
        "rounds": args.rounds, "warmup": args.warmup, "wall_s": wall_s,
        "aggregate": agg,
        "gate": all_records[-1]["gate"],
        "gate_ok": all_records[-1]["gate_ok"],
        "parallel_info": all_records[-1].get("parallel_info"),  # runner/requested/actual 分区（每点记，P-4 修假扫描）
        "physical_products": all_records[-1].get("physical_products"),
        "duration_parity": all_records[-1].get("duration_parity"),
        "perf_lock": perf_lock,
        "env_fingerprint": perf_lock.get("lock_context"),
        "input_fingerprint": perf_lock.get("input_fingerprint"),
    }
    payload["bench_summary_digest"] = _bench_digest(payload)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    ag = agg
    print("=" * 60)
    print(f"[bench] modality={args.modality} engine={engine_variant}(engine_best) "
          f"machine_mode={args.machine_mode} arch={payload['arch']}")
    print(f"[bench] machine_resource={json.dumps(payload['machine_resource'])} "
          f"perf_lock_profile={perf_lock_profile}")
    print(f"[bench] object_stage_s={ag['object_stage_s_median']} "
          f"daft_fanout_s={ag['daft_fanout_stage_s_median']} dj_fanout_s={ag['dj_fanout_stage_s_median']}")
    print(f"[bench] daft_total_e2e_s={ag['daft_total_e2e_s_median']} "
          f"(dj_scope={ag['dj_scope']}: object_stage=Daft 共享 prep，DJ 只比 fanout 段) "
          f"fanout_speedup(daft/dj)={ag['fanout_speedup_daft_over_dj']}x")
    print(f"[bench] count_compare_status={ag['count_compare_status']} "
          f"correctness_stable={ag['correctness_stable']} daft_segments={ag['daft_segments']}")
    _pi = payload.get("parallel_info") or {}
    print(f"[bench] parallel: runner={_pi.get('runner')} "
          f"fanout_partitions requested={_pi.get('fanout_partitions_requested')} "
          f"actual={_pi.get('fanout_partitions_actual')} parallel={_pi.get('parallel')}")
    print(f"[bench] perf_lock={perf_lock['status']} violations={len(perf_lock['violations'])} "
          f"warnings={len(perf_lock['warnings'])}")
    print(f"[bench] bench_summary_digest={payload['bench_summary_digest']}")
    print(f"[bench] -> {args.out}")
    return 0 if ag["correctness_stable"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
