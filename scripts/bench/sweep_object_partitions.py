#!/usr/bin/env python3
"""对象层分区并行 N-sweep（B3 标定，设计裁定 2026-07-25）——找 object_stage 的平台/回落点。

对单一模态扫 object_partitions ∈ 网格（默认 1/8/16/32/64/96），每个 N 跑 warmup+rounds 轮、
**子进程隔离每轮**（新 Daft/Ray 状态 = 公平），取 object_stage_s 中位数；只测对象层这一段。

为什么 skip-DJ / curve 模式：object_stage 是 Daft 跑一次喂两侧的**共享 prep**（设计 D8），
DJ 不跑它，故标定对象层分区与 DJ 对比无关——只需 Daft 侧 object_stage_s 随 N 的曲线。

只观测、不改默认：本脚本不写策略配置、不硬编任何 N 为默认。产出曲线交由人判读平台/回落点，
再由后续步骤接入 classify→resolve→shadow→apply（显式参数始终优先）。

用法（每台 benchmark 主机各运行一次；--ray-num-cpus 各机相等才可比）::

    # audio
    python scripts/bench/sweep_object_partitions.py --modality audio \\
        --task tasks/audio_asr_prep_canonical.json \\
        --objects-lance $DE/fixtures/canonical/librispeech_audio.lance \\
        --spec '{"strategy":"fixed_interval_ms","interval_ms":1000}' \\
        --ray-num-cpus 16 --rounds 3 --warmup 1 \\
        --out $DE/bench-results/objsweep_0727/audio_$(uname -m).json

    # video keyframe
    python scripts/bench/sweep_object_partitions.py --modality video \\
        --task tasks/video_vectorize_cpu.json \\
        --objects-lance $DE/fixtures/canonical/msrvtt_video.lance \\
        --spec '{"strategy":"keyframe"}' --ray-num-cpus 16 --rounds 3 --warmup 1 \\
        --out $DE/bench-results/objsweep_0727/video_$(uname -m).json

    # video scene split（物理切片）
    python scripts/bench/sweep_object_partitions.py --modality video_segments \\
        --task tasks/video_scene_split_etl.json \\
        --objects-lance $DE/fixtures/canonical/msrvtt_video.lance \\
        --ray-num-cpus 16 --rounds 3 --warmup 1 \\
        --out $DE/bench-results/objsweep_0727/video_segments_$(uname -m).json

跨机合并判读：把两台机的 --out JSON 一起看每个 N 的 object_stage_s_median 曲线。
"""
from __future__ import annotations

import argparse
import json
import glob
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _median(xs: list[float]) -> float:
    return round(statistics.median(xs), 6) if xs else 0.0


def _round_cmd(args, n: int, jo: str, seg_out: str, seg_dir: str) -> list[str]:
    """按模态拼单轮命令（curve/skip-dj，只跑 Daft 侧，不比 DJ）。N=1/None→串行基线。"""
    py = sys.executable
    common_ray = []
    common_ray.append("--use-ray")  # 对象层分区只在 RayRunner 下真并行
    if args.ray_num_cpus:
        common_ray += ["--ray-num-cpus", str(args.ray_num_cpus)]
    op = ["--object-partitions", str(n)] if n is not None else []

    if args.modality == "audio":
        return [py, "scripts/pipelines/run_two_layer_audio.py",
                "--task", args.task, "--objects-lance", args.objects_lance,
                "--spec", args.spec, "--segments-out", seg_out, "--seg-dir", seg_dir,
                "--skip-dj", "--json-out", jo, *common_ray, *op]
    if args.modality == "video":
        return [py, "scripts/pipelines/run_two_layer_video.py",
                "--task", args.task, "--objects-lance", args.objects_lance,
                "--spec", args.spec, "--segments-out", seg_out,
                "--json-out", jo, *common_ray, *op]
    if args.modality == "video_segments":
        cmd = [py, "scripts/pipelines/run_two_layer_video_segments.py",
               "--task", args.task, "--objects-lance", args.objects_lance,
               "--segments-out", seg_out, "--json-out", jo, *common_ray, *op]
        if args.spec:  # scene split 用 --seg-spec；不给时 runner 从 pipeline 推断
            cmd += ["--seg-spec", args.spec]
        return cmd
    raise ValueError(f"unknown modality: {args.modality}")


def _extract(rec: dict) -> dict:
    """从单轮 json 记录取标定关心的字段（三条 runner 字段名归一）。"""
    op = rec.get("object_parallel") or {}
    surviving = rec.get("object_rows_surviving")
    if surviving is None:
        surviving = rec.get("surviving")
    objects_in = rec.get("object_rows_in")
    if objects_in is None:
        objects_in = rec.get("objects_in")
    return {
        "object_stage_s": float(rec["object_stage_s"]),
        "object_partitions_requested": op.get("object_partitions_requested"),
        "object_partitions_actual": op.get("object_partitions_actual"),
        "objects_in": objects_in,
        "surviving": surviving,
    }


def _purge_round_temp(*artifacts: str) -> None:
    """每轮跑完回收临时产物,防泄漏撑爆盘(video_ops.py 的 mkdtemp 物理切片从不自清,历次
    sweep 攒几十上百 GB 真 .mp4 → 根分区 No space)。删本轮 seg_out/.lance/seg_dir + 清 TMPDIR
    下本工具产生的 vsplit_*/vframes_* 物理切片残留。只动**本进程 TMPDIR**(私有大盘目录),不碰
    系统 /tmp 里别人的东西。永不抛——清理失败不能坏跑数。"""
    for a in artifacts:
        try:
            if a and os.path.isdir(a):
                shutil.rmtree(a, ignore_errors=True)
            elif a and os.path.exists(a):
                os.remove(a)
        except Exception:
            pass
    try:
        tmp = tempfile.gettempdir()
        for pat in ("vsplit_*", "vframes_*"):
            for d in glob.glob(os.path.join(tmp, pat)):
                shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass


def sweep_point(args, n: int, work: str) -> dict:
    """跑一个 N：warmup+rounds 轮，返回该点聚合（object_stage_s 中位数 + actual 分区 + 存活）。"""
    obj_s: list[float] = []
    last: dict = {}
    total = args.warmup + args.rounds
    for i in range(total):
        is_warmup = i < args.warmup
        jo = os.path.join(work, f"n{n}_round{i}.json")
        seg_out = os.path.join(work, f"n{n}_seg{i}.lance")
        seg_dir = os.path.join(work, f"n{n}_segdir{i}")
        cmd = _round_cmd(args, n, jo, seg_out, seg_dir)
        r = subprocess.run(cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True)
        tag = "warmup" if is_warmup else f"measure[{i - args.warmup}]"
        if r.returncode != 0 or not os.path.exists(jo):
            print(f"[objsweep] N={n} round {i} ({tag}) FAILED rc={r.returncode}\n{r.stderr[-2000:]}")
            _purge_round_temp(seg_out, seg_dir)  # 失败也清,别把半截产物留下继续占盘
            raise SystemExit(3)
        ex = _extract(json.loads(Path(jo).read_text()))
        last = ex
        print(f"[objsweep] N={n} round {i} ({tag}): object_stage_s={ex['object_stage_s']:.4f} "
              f"actual_parts={ex['object_partitions_actual']} surviving={ex['surviving']}")
        if not is_warmup:
            obj_s.append(ex["object_stage_s"])
        _purge_round_temp(seg_out, seg_dir)  # 每轮跑完立即回收,峰值不累积
    return {
        "n_requested": n,
        "object_partitions_actual": last.get("object_partitions_actual"),
        "object_stage_s_median": _median(obj_s),
        "per_round_object_stage_s": [round(x, 4) for x in obj_s],
        "objects_in": last.get("objects_in"),
        "surviving": last.get("surviving"),
    }


def analyze(points: list[dict], knee_tol: float) -> dict:
    """从曲线判读：最优 N（object_stage_s 最小）、平台点（相对上一档改善 < knee_tol）、
    存活是否随 N 守恒（正确性 sanity）。纯判读，不改任何默认。"""
    valid = [p for p in points if p["object_stage_s_median"] > 0]
    best = min(valid, key=lambda p: p["object_stage_s_median"]) if valid else None
    knee = None
    prev = None
    for p in valid:
        if prev is not None and prev["object_stage_s_median"] > 0:
            improve = (prev["object_stage_s_median"] - p["object_stage_s_median"]) / prev["object_stage_s_median"]
            if improve < knee_tol and knee is None:
                knee = prev["n_requested"]  # 上一档起收益已 < 容差 → 平台自此开始
        prev = p
    survivings = {p["surviving"] for p in points if p["surviving"] is not None}
    return {
        "best_n": best["n_requested"] if best else None,
        "best_object_stage_s_median": best["object_stage_s_median"] if best else None,
        "plateau_starts_at_n": knee,
        "knee_tol": knee_tol,
        "surviving_conserved": len(survivings) <= 1,
        "surviving_values": sorted(x for x in survivings),
        "note": "object_stage 是 Daft 共享 prep（DJ 不跑）；本曲线仅标定对象层分区，不硬编默认",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="object_partitions N-sweep（对象层分区标定）")
    ap.add_argument("--modality", required=True, choices=["audio", "video", "video_segments"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--objects-lance", required=True)
    ap.add_argument("--spec", default=None,
                    help="audio/video keyframe 用 --spec；video_segments 作为 --seg-spec（不给则 runner 推断）")
    ap.add_argument("--ray-num-cpus", type=int, default=None,
                    help="硬限 Ray 核预算（两机相等才可比；不给=Ray 自取整机，跨机不可比）")
    ap.add_argument("--grid", default="1 8 16 32 64 96",
                    help="object_partitions 网格（空格分隔）；1=串行基线")
    ap.add_argument("--rounds", type=int, default=3, help="每点测量轮数（中位数）")
    ap.add_argument("--warmup", type=int, default=1, help="每点预热轮数（丢弃）")
    ap.add_argument("--knee-tol", type=float, default=0.05,
                    help="平台判定：相对上一档改善 < 此比例即视为进入平台（默认 5%）")
    ap.add_argument("--out", required=True, help="sweep 结果 JSON（跨机合并判读）")
    args = ap.parse_args()

    grid = [int(x) for x in args.grid.split()]
    work = tempfile.mkdtemp(prefix="objsweep_")
    t0 = time.perf_counter()
    points = [sweep_point(args, n, work) for n in grid]
    wall_s = round(time.perf_counter() - t0, 3)
    summary = analyze(points, args.knee_tol)

    payload = {
        "bench": "object_partitions_sweep_v1",
        "modality": args.modality,
        "task": args.task,
        "objects_lance": args.objects_lance,
        "arch": platform.machine(),
        "hostname": platform.node(),
        "ray_num_cpus": args.ray_num_cpus,
        "grid": grid,
        "rounds": args.rounds,
        "warmup": args.warmup,
        "wall_s": wall_s,
        "points": points,
        "summary": summary,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    print("=" * 64)
    print(f"[objsweep] modality={args.modality} arch={payload['arch']} "
          f"ray_num_cpus={args.ray_num_cpus} objects_in={points[0]['objects_in']}")
    print(f"[objsweep] {'N':>4} {'actual':>7} {'object_stage_s':>15} {'vs N=1':>8}")
    base = next((p["object_stage_s_median"] for p in points if p["n_requested"] == 1), None)
    for p in points:
        spd = f"{base / p['object_stage_s_median']:.2f}x" if base and p["object_stage_s_median"] > 0 else "-"
        print(f"[objsweep] {p['n_requested']:>4} {str(p['object_partitions_actual']):>7} "
              f"{p['object_stage_s_median']:>15.4f} {spd:>8}")
    print(f"[objsweep] best_n={summary['best_n']} "
          f"plateau_starts_at_n={summary['plateau_starts_at_n']} "
          f"surviving_conserved={summary['surviving_conserved']} {summary['surviving_values']}")
    print(f"[objsweep] -> {args.out}")
    return 0 if summary["surviving_conserved"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
