"""随机 clip × 10 Hz 时间格采样候选（形状 rt10，默认关闭，独立于 t10 / r1 / r2g）。

用户给出的工作解释（次日由维护者核对配置）：同一 clip 六路相机，当前时刻 t 与 t − 0.1 s、t − 0.2 s 三个时刻，共 18 个目标。

时间格定义（每个 clip 独立）：
- 原点 O = 六路相机首帧时间的最大值（六路都已开始采集的时刻）；终点 E = 六路相机末帧时间的最小值。
- 当前时刻候选格点 t_k = O + 0.2 s + k × 0.1 s，k = 0..K，t_K ≤ E；保证历史 t − 0.2 s 不早于 O。
- 缺任一路相机帧的 clip 没有格点（整 clip 记为 missing_camera）。
抽样：固定种子；每次先在仍有剩余格点的 clip 中等概率选 clip，再在该 clip 未用格点中等概率选 k（不放回）。
选帧：每路相机在自己的流里取离目标时间（t、t − 0.1、t − 0.2）最近的真实帧，|偏差| ≤ TOL_NS；三个时刻须是三帧互不相同且
帧号递减，否则整批拒绝（no_frame_within_tolerance / duplicate_frame），记录原因与证据。不插值、不补帧、不改时间戳 / 帧率 / GOP。
直到接受数达到 count 或格点用尽；不足时如实报告 shortfall，不重复抽样同一格点。尝试次数有界（≤ 全部格点数）。
"""
from __future__ import annotations

import bisect
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

SHAPE = "rt10"
OFFSETS_S = (0.0, 0.1, 0.2)
GRID_STEP_NS = 100_000_000
TOL_NS = 50_000_000
DEFAULT_SEED = 20261112
CANDIDATE_ID = "pipeline_ad_video_sampling_candidate"


def clip_grids(frames: list[Mapping[str, Any]], cameras: list[str]) -> dict[str, Any]:
    """每个 clip 的六路相机时间范围与 10 Hz 格点；缺相机的 clip 记录原因、不出格点。"""
    by: dict[str, dict[str, list[tuple[int, int, str]]]] = defaultdict(lambda: defaultdict(list))
    for r in frames:
        by[str(r["clip_id"])][str(r["camera_id"])].append((int(r["timestamp_ns"]), int(r["frame_seq_id"]),
                                                            str(r["stream_id"])))
    out: dict[str, Any] = {}
    for clip, cams in sorted(by.items()):
        missing = [c for c in cameras if c not in cams]
        if missing:
            out[clip] = {"grid": [], "missing_cameras": missing}
            continue
        for c in cams.values():
            c.sort()
        origin = max(cams[c][0][0] for c in cameras)
        end = min(cams[c][-1][0] for c in cameras)
        first = origin + round(OFFSETS_S[-1] * 1e9)
        n = (end - first) // GRID_STEP_NS + 1 if end >= first else 0
        out[clip] = {"origin_ns": origin, "end_ns": end, "first_current_ns": first, "n_grid": int(n),
                     "grid": [first + k * GRID_STEP_NS for k in range(int(n))],
                     "streams": {c: cams[c] for c in cameras}}
    return out


def _nearest(stream: list[tuple[int, int, str]], want: int) -> tuple[int, int, str]:
    ts = [x[0] for x in stream]
    i = bisect.bisect_left(ts, want)
    cand = [stream[j] for j in (i - 1, i) if 0 <= j < len(stream)]
    return min(cand, key=lambda x: (abs(x[0] - want), -x[1]))


def _evaluate(info: Mapping[str, Any], t: int, cameras: list[str]) -> tuple[list[list[dict]] | None, dict | None]:
    grid = []
    for h, off in enumerate(OFFSETS_S):
        row = []
        for cam in cameras:
            want = t - round(off * 1e9)
            ts, seq, sid = _nearest(info["streams"][cam], want)
            if abs(ts - want) > TOL_NS:
                return None, {"reason": "no_frame_within_tolerance", "history_index": h, "camera_id": cam,
                              "want_ns": want, "nearest_ns": ts, "deviation_ms": (ts - want) / 1e6}
            row.append({"camera_id": cam, "stream_id": sid, "frame_seq_id": seq, "want_ns": want, "actual_ns": ts})
        grid.append(row)
    for c, cam in enumerate(cameras):
        seqs = [grid[h][c]["frame_seq_id"] for h in range(len(OFFSETS_S))]
        if not all(a > b for a, b in zip(seqs, seqs[1:])):
            return None, {"reason": "duplicate_frame", "camera_id": cam, "frame_seq_ids": seqs}
    return grid, None


def random_grid_requests(frames: list[Mapping[str, Any]], cameras: list[str], *, count: int,
                         seed: int = DEFAULT_SEED) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """返回 (冻结请求行, 计划报告)。请求行只含标准 REQUEST_COLUMNS；目标 / 实际时间与拒绝原因在报告里。"""
    if count < 1:
        raise ValueError("count 必须 ≥ 1")
    grids = clip_grids(frames, cameras)
    remaining = {c: list(range(g["n_grid"])) for c, g in grids.items() if g.get("n_grid")}
    rng = random.Random(seed)
    rows, targets, rejected = [], [], []
    draws = 0
    keyframe_ts = {(str(r["stream_id"]), int(r["frame_seq_id"])) for r in frames if r.get("sample_token")}
    while len({r["batch_id"] for r in rows}) < count and remaining:
        clip = rng.choice(sorted(remaining))
        ks = remaining[clip]
        k = ks.pop(rng.randrange(len(ks)))
        if not ks:
            del remaining[clip]
        draws += 1
        info = grids[clip]
        t = info["grid"][k]
        grid, why = _evaluate(info, t, cameras)
        if why is not None:
            rejected.append({"clip_id": clip, "grid_k": k, "current_ns": t, **why})
            continue
        bid = f"{SHAPE}-{len({r['batch_id'] for r in rows}):06d}"
        slot = 0
        for h, row in enumerate(grid):
            for x in row:
                rows.append({"batch_id": bid, "slot": slot, "shape": SHAPE,
                             "requested_sample_token": f"{clip}@grid{k}",
                             "history_index": h, "camera_id": x["camera_id"], "target_stream_id": x["stream_id"],
                             "target_frame_seq_id": x["frame_seq_id"]})
                targets.append({"batch_id": bid, "slot": slot, "clip_id": clip, "grid_k": k, "current_ns": t,
                                "history_index": h, **x, "deviation_ms": (x["actual_ns"] - x["want_ns"]) / 1e6,
                                "is_keyframe_sample": (x["stream_id"], x["frame_seq_id"]) in keyframe_ts})
                slot += 1
    reasons: dict[str, int] = defaultdict(int)
    for x in rejected:
        reasons[x["reason"]] += 1
    produced = len({r["batch_id"] for r in rows})
    devs = defaultdict(list)
    for x in targets:
        devs[x["history_index"]].append(x["deviation_ms"])
    report = {
        "shape": SHAPE, "seed": seed, "requested_count": count, "produced": produced,
        "shortfall": count - produced, "draws": draws, "rejected": len(rejected),
        "rejected_by_reason": dict(sorted(reasons.items())), "rejected_examples": rejected[:20],
        "grid": {"step_ms": GRID_STEP_NS / 1e6, "offsets_ms": [o * 1000 for o in OFFSETS_S], "tolerance_ms": TOL_NS / 1e6,
                 "origin": "六路相机首帧时间的最大值", "valid_current": "[origin + 0.2 s, 六路末帧时间的最小值]",
                 "clips": {c: {k: g.get(k) for k in ("origin_ns", "end_ns", "first_current_ns", "n_grid", "missing_cameras")}
                           for c, g in grids.items()},
                 "available_grid_points": sum(g.get("n_grid") or 0 for g in grids.values())},
        "current_on_keyframe_sample": sum(1 for x in targets if x["history_index"] == 0 and x["is_keyframe_sample"]),
        "current_targets": sum(1 for x in targets if x["history_index"] == 0),
        "deviation_ms": {str(h): {"min": min(v), "max": max(v), "mean": round(sum(v) / len(v), 3), "n": len(v)}
                         for h, v in sorted(devs.items())},
        "selection": "固定种子：等概率选仍有格点的 clip，再等概率选未用格点（不放回）；每路相机取离目标时间最近的真实帧",
    }
    return rows, {"report": report, "targets": targets}


def freeze_sampling(frames_uri: str | Path, out_dir: str | Path, *, count: int, seed: int = DEFAULT_SEED,
                    cameras: Iterable[str] | None = None) -> dict[str, Any]:
    """读冻结帧表 → 生成并冻结 rt10 请求（JSONL）+ 逐目标时间记录 + 计划报告；返回报告（含 request_rollup）。"""
    import lance

    from runner.ad_video_gop_dataloader import camera_order, normalise_requests, request_rollup, write_request_manifest
    frames = lance.dataset(str(frames_uri)).to_table(
        columns=["clip_id", "camera_id", "stream_id", "frame_seq_id", "timestamp_ns", "sample_token"]).to_pylist()
    cams = list(cameras) if cameras is not None else camera_order(str(r["camera_id"]) for r in frames)
    rows, plan = random_grid_requests(frames, cams, count=count, seed=seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = normalise_requests(rows)
    rollup = write_request_manifest(rows, out / "rt10_requests.jsonl")
    assert rollup == request_rollup(rows)
    (out / "rt10_time_targets.jsonl").write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in plan["targets"]),
                                                 encoding="utf-8")
    report = {**plan["report"], "cameras": cams, "request_rollup_sha256": rollup,
              "requests_file": str(out / "rt10_requests.jsonl"), "targets_file": str(out / "rt10_time_targets.jsonl"),
              "frames_sha256": hashlib.sha256(json.dumps(sorted((r["stream_id"], int(r["frame_seq_id"]), int(r["timestamp_ns"]))
                                                                for r in frames)).encode()).hexdigest()}
    (out / "rt10_plan.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
