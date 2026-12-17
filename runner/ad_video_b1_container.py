"""B1 容器适配候选（实验，默认关闭，路线名 b1c）：维护者冻结的 B1（Lance Blob + PyAV seek）用在原始 nuScenes 链上。

背景：维护者 B1（lance_lxy@502fe16d review/media-performance/scripts/common/official.py，SHA256 见 OFFICIAL_SHA256，
入口 read_frames_batch_b1）要求 media 列是可由 PyAV 解复用、带时间戳的容器。入湖重组出的 stream.bin 是裸
Annex-B H.265：无 pts、average_rate 被识别成 25、裸 hevc 解复用器不支持 seek（本地主机探针：PermissionError）。

本候选在“构建 B1 Lance 数据”这一步对同一码流只封装、不重编码（ffmpeg -c copy），容器时间刻度 = 名义帧率，
得到 CFR MP4 写入 Lance blob 列，再原样调用 read_frames_batch_b1。它不是用户正式 B1 原始码流路线：
- 容器 PTS 是名义帧率下的帧序号时间（frame_seq_id / fps），不是 nuScenes 真实采集时间；真实时间戳仍在帧表里，
  请求（如 t10）按真实时间戳取帧号，B1 只按帧号取帧。名义与真实时间的偏差逐流记录（time_mapping）。
- 只在 CFR 合同成立时运行：每路封装后帧数 = 帧表帧数、pts 恰为 0..n-1、time_base = 1/fps，否则整路拒绝。
- 不用 B2 / IndexedBatchReader 替代；返回帧的 pts 必须恰等于目标帧号对应的时间，否则记 b1_wrong_frame。
不进任何默认路线、默认合同或团队基线。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping

CANDIDATE_PATH = "b1c"
OFFICIAL_SHA256 = "f6ce550151868374534af2701f2f0664eea697dc48e55b17661b84debe36066f"
# 每种输出格式各认一份维护者 B1：rgb24 = 上面的冻结版；gray12le 版由维护者提供后在此登记 SHA256，
# 登记前 GRAY12LE 线不运行 B1（不拿 RGB 版或自写实现充当灰度 B1）。
OFFICIAL_SHA256_BY_FORMAT: dict[str, str | None] = {"rgb24": OFFICIAL_SHA256, "gray12le": "ea790811cd24adb0c516c94c5fd1a7fd331b4741cbccee1d0ef310a582abe63e"}
B1C_MEDIA_TABLE = "ad_video_b1c_media.lance"
FAIL_WRONG_FRAME = "b1_wrong_frame"


def official_sha256_for(pixel_format: str = "rgb24") -> str:
    want = OFFICIAL_SHA256_BY_FORMAT.get(pixel_format)
    if pixel_format == "rgb24":
        want = OFFICIAL_SHA256          # 测试可替换冻结值
    if not want:
        raise ValueError(f"{pixel_format} 版维护者 B1 尚未登记（等维护者提供 official.py 后登记 SHA256），不运行 B1")
    return want


def load_official(path: str | Path, pixel_format: str = "rgb24"):
    """按冻结 SHA256 加载维护者的 official.py；不符直接拒绝（不改源码、不换版本）。"""
    want = official_sha256_for(pixel_format)
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise ValueError(f"official.py SHA256 {got} 与 {pixel_format} 冻结值 {want} 不符，拒绝运行 B1 候选")
    spec = importlib.util.spec_from_file_location("ad_video_official_b1", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_cfr(mp4: Path, n_frames: int, fps: int) -> dict[str, Any]:
    """CFR 合同：帧数、pts 序列、time_base、average_rate；只看容器包，不解码。"""
    import av
    with av.open(str(mp4)) as c:
        st = c.streams.video[0]
        pts = [p.pts for p in c.demux(st) if p.size]
        tb, rate = st.time_base, st.average_rate
    ok = (len(pts) == n_frames and pts == list(range(n_frames)) and Fraction(tb) == Fraction(1, fps)
          and rate is not None and Fraction(rate) == fps)
    return {"ok": ok, "packets": len(pts), "n_frames": n_frames, "time_base": str(tb), "average_rate": str(rate),
            "pts_is_index": pts == list(range(len(pts)))}


def build_b1c_media(streams_uri: str | Path, stream_root: str | Path, out_dir: str | Path,
                    stream_ids: Iterable[str], fps: int, ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """容器准备（单独计时，不计入取帧窗口）：被请求的每条流 stream.bin → ffmpeg -c copy CFR MP4 → 校验 CFR → Lance blob 表。"""
    import lance
    import pyarrow as pa

    from runner.ad_video_common import sha256_file, stream_file
    out = Path(out_dir)
    mp4_dir = out / "b1c_mp4"
    if mp4_dir.exists():
        shutil.rmtree(mp4_dir)
    mp4_dir.mkdir(parents=True)
    streams = {r["stream_id"]: r for r in lance.dataset(str(streams_uri)).to_table(
        columns=["stream_id", "stream_key", "stream_bytes", "n_frames"]).to_pylist()}
    rows, checks = [], {}
    t0 = time.perf_counter()
    for sid in sorted(set(stream_ids)):
        st = streams[sid]
        src = stream_file(stream_root, st["stream_key"])
        mp4 = mp4_dir / (hashlib.sha256(sid.encode()).hexdigest()[:16] + ".mp4")
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "hevc", "-framerate", str(fps),
                        "-i", str(src), "-c", "copy", "-video_track_timescale", str(fps), "-movflags", "+faststart",
                        str(mp4)], check=True)
        cfr = _check_cfr(mp4, int(st["n_frames"]), fps)
        checks[sid] = {**cfr, "stream_bytes": int(st["stream_bytes"]), "mp4_bytes": mp4.stat().st_size,
                       "mp4_sha256": sha256_file(mp4)}
        if cfr["ok"]:
            rows.append({"stream_id": sid, "media": mp4.read_bytes(), "n_frames": int(st["n_frames"]),
                         "mp4_sha256": checks[sid]["mp4_sha256"]})
    build_s = time.perf_counter() - t0
    uri = out / B1C_MEDIA_TABLE
    if uri.exists():
        shutil.rmtree(uri)
    schema = pa.schema([pa.field("stream_id", pa.string()),
                        pa.field("media", pa.large_binary(), metadata={"lance-encoding:blob": "true"}),
                        pa.field("n_frames", pa.int64()), pa.field("mp4_sha256", pa.string())])
    lance.write_dataset(pa.Table.from_pylist(rows, schema=schema), str(uri), mode="create")
    rejected = sorted(s for s, c in checks.items() if not c["ok"])
    return {"stage": "b1c_build", "build_s": round(build_s, 3), "media_uri": str(uri), "fps": fps,
            "streams": len(checks), "cfr_rejected_streams": rejected, "cfr_contract_ok": not rejected,
            "stream_bytes_total": sum(c["stream_bytes"] for c in checks.values()),
            "mp4_bytes_total": sum(c["mp4_bytes"] for c in checks.values()),
            "rule": f"ffmpeg -f hevc -framerate {fps} -c copy -video_track_timescale {fps}（只封装、不重编码）",
            "per_stream": checks}


def time_mapping(frames_uri: str | Path, stream_ids: Iterable[str], fps: int) -> dict[str, Any]:
    """容器名义 PTS（frame_seq_id / fps）与帧表真实采集时间（相对流首帧）的偏差，逐流汇总（ms）。"""
    import lance
    want = set(stream_ids)
    by: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in lance.dataset(str(frames_uri)).to_table(columns=["stream_id", "frame_seq_id", "timestamp_ns"]).to_pylist():
        if r["stream_id"] in want:
            by[r["stream_id"]].append((int(r["frame_seq_id"]), int(r["timestamp_ns"])))
    out = {}
    for sid, rows in sorted(by.items()):
        rows.sort()
        t0 = rows[0][1]
        dev = [((ts - t0) / 1e6) - (seq * 1000 / fps) for seq, ts in rows]
        out[sid] = {"frames": len(rows), "max_abs_ms": round(max(abs(d) for d in dev), 3),
                    "mean_ms": round(sum(dev) / len(dev), 3), "end_ms": round(dev[-1], 3)}
    return {"nominal": f"pts = frame_seq_id，time_base = 1/{fps}", "real": "帧表 timestamp_ns − 流首帧",
            "max_abs_ms": max((v["max_abs_ms"] for v in out.values()), default=None), "per_stream": out}


def _item_from_b1(t: Mapping[str, Any], code: str | None, got: Any = None) -> dict[str, Any]:
    ok = code is None
    return {"batch_id": t["batch_id"], "slot": int(t["slot"]), "shape": t["shape"],
            "requested_sample_token": t["requested_sample_token"], "history_index": int(t["history_index"]),
            "camera_id": t["camera_id"], "stream_id": t.get("resolved_stream_id"),
            "frame_seq_id": t.get("resolved_frame_seq_id"), "gop_id": t.get("resolved_gop_id"),
            "width": int(got[1]) if ok else t.get("resolved_width"),
            "height": int(got[2]) if ok else t.get("resolved_height"),
            "status": "ok" if ok else "failed", "failure_code": code, "rgb": bytes(got[3]) if ok else None}


def _make_b1c(cfg, media_uri: str, official_path: str, fps: int):
    """B1 候选解码 UDF：一行 = (batch_id, stream_id)；原样调用 read_frames_batch_b1(ds, [(row_id, 帧号…)])。"""
    import daft
    from daft import DataType as T

    from runner.ad_video_gop_dataloader import _cls_kwargs, _item_dtype
    # 分段（微秒）：维护者 read_frames_batch_b1 整体（Lance Blob 读取 + seek + 解码 + 目标帧转换，函数内部不拆）/ 取出像素
    out_t = T.struct({"items": T.list(_item_dtype()), "read_calls": T.int64(), "worker_pid": T.int64(),
                      "seg_b1_call_us": T.int64(), "seg_pixel_unpack_us": T.int64(), "target_frames": T.int64()})

    @daft.cls(**_cls_kwargs(cfg))
    class B1ContainerDecoder:
        def __init__(self, uri: str, official: str, rate: int, pixel_format: str):
            import lance
            self.official = load_official(official, pixel_format)
            self.ds = lance.dataset(uri)
            tbl = self.ds.to_table(columns=["stream_id"], with_row_id=True)
            self.row_of = dict(zip(tbl.column("stream_id").to_pylist(), tbl.column("_rowid").to_pylist()))
            self.fps = rate
            self.pixel_format = pixel_format
            self.decode_threads = cfg.decode_threads

        @daft.method.batch(return_dtype=out_t, batch_size=cfg.udf_batch_size)
        def __call__(self, stream_id, targets):
            res, pid = [], os.getpid()
            for sid, tl in zip(stream_id.to_pylist(), targets.to_pylist()):
                ok_t = [t for t in tl if t["status"] == "ok"]
                got: dict[int, Any] = {}
                calls = 0
                t0 = t1 = time.perf_counter_ns()
                if ok_t and sid in self.row_of:
                    ids = [int(t["resolved_frame_seq_id"]) for t in ok_t]
                    t0 = time.perf_counter_ns()
                    kwargs = {"decode_threads": self.decode_threads} if self.pixel_format == "gray12le" else {}
                    frames = self.official.read_frames_batch_b1(self.ds, [(self.row_of[sid], ids)], **kwargs)[0]
                    t1 = time.perf_counter_ns()
                    calls = 1
                    got = {n: f for n, f in zip(ids, frames)}
                items = []
                for t in tl:
                    if t["status"] != "ok":
                        items.append(_item_from_b1(t, str(t["failure_code"])))
                        continue
                    n = int(t["resolved_frame_seq_id"])
                    f = got.get(n)
                    if sid not in self.row_of or f is None:
                        items.append(_item_from_b1(t, "decode_error"))
                    elif int(f[0]) != round(n * 1_000_000 / self.fps):   # 返回帧的 pts 必须恰是目标帧号
                        items.append(_item_from_b1(t, FAIL_WRONG_FRAME))
                    else:
                        items.append(_item_from_b1(t, None, f))
                res.append({"items": items, "read_calls": calls, "worker_pid": pid,
                            "seg_b1_call_us": (t1 - t0) // 1000, "seg_pixel_unpack_us": (time.perf_counter_ns() - t1) // 1000,
                            "target_frames": len(ok_t)})
            return res

    return B1ContainerDecoder(media_uri, str(official_path), fps, cfg.pixel_format)


def _b1c_query(frames_uri, requests, cfg, media_uri: str, official_path: str, fps: int):
    import daft.functions as F
    from daft import col

    from runner.ad_video_gop_dataloader import _resolved_df, _stage, _target_struct
    groups = _stage("ad_video_frame_lookup_join", _resolved_df)(frames_uri, requests).with_column(
        "group_stream", F.coalesce(col("resolved_stream_id"), col("target_stream_id"))) \
        .groupby("batch_id", "group_stream").agg(_target_struct().list_agg().alias("targets"))
    if cfg.runner == "ray" and cfg.partitions > 1:
        groups = groups.into_partitions(cfg.partitions)
    dec = _stage("ad_video_b1_container_decode", _make_b1c)(cfg, media_uri, official_path, fps)
    return groups.select("batch_id", "group_stream", dec(col("group_stream"), col("targets")).alias("out"))


def _signature(r: Mapping[str, Any]) -> list[Any]:
    """逐目标结果签名：状态、失败码、像素 sha 三者一起比，失败码或状态变化不会被只比像素 hash 漏掉。"""
    return [r.get("status"), r.get("failure_code"), r.get("rgb_sha256")]


def _by_key(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[str, int], list[Any]]:
    return {(str(r["batch_id"]), int(r["slot"])): _signature(r) for r in rows}


def round_consistency(rounds_rows: list[list[Mapping[str, Any]]]) -> dict[str, Any]:
    """各轮逐目标签名必须与第一轮相同；保留每轮的目标 / 成功 / 失败码计数与差异样例，不丢后续轮次的错误。"""
    per_round = []
    for i, rows in enumerate(rounds_rows):
        codes: dict[str, int] = defaultdict(int)
        for r in rows:
            if r.get("status") != "ok":
                codes[str(r.get("failure_code"))] += 1
        per_round.append({"round": i, "targets": len(rows), "ok": sum(r.get("status") == "ok" for r in rows),
                          "failed_by_code": dict(sorted(codes.items()))})
    base = _by_key(rounds_rows[0]) if rounds_rows else {}
    diffs = []
    for i, rows in enumerate(rounds_rows[1:], 1):
        cur = _by_key(rows)
        for k in sorted(set(base) | set(cur)):
            if base.get(k) != cur.get(k):
                diffs.append({"round": i, "batch_id": k[0], "slot": k[1], "first_round": base.get(k), "this_round": cur.get(k)})
    return {"consistent": bool(rounds_rows) and not diffs, "per_round": per_round,
            "n_differences": len(diffs), "difference_examples": diffs[:20],
            "signature": "status, failure_code, rgb_sha256"}


def compare_with_routes(rows: list[Mapping[str, Any]], others: Mapping[str, str | Path]) -> dict[str, Any]:
    """停表后：b1c 与显式给出的其他路线结果表逐目标对拍（同一请求、同一缩放合同）。

    每条路线须覆盖完全且全部一致才 ok：缺目标（only_b1c）、多目标（only_other）、签名不同（mismatched）、
    表不可读都记为失败并给出样例。比的是 status / failure_code / rgb_sha256 签名，不只像素 hash。
    """
    import lance
    mine = _by_key(rows)
    out: dict[str, Any] = {}
    for name, uri in others.items():
        try:
            theirs = _by_key(lance.dataset(str(uri)).to_table(
                columns=["batch_id", "slot", "status", "failure_code", "rgb_sha256"]).to_pylist())
        except Exception as exc:  # noqa: BLE001 — 指定了却读不到，就是对拍失败
            out[name] = {"ok": False, "uri": str(uri), "error": f"{type(exc).__name__}: {exc}"}
            continue
        common = sorted(set(mine) & set(theirs))
        bad = [k for k in common if mine[k] != theirs[k]]
        only_b1c, only_other = sorted(set(mine) - set(theirs)), sorted(set(theirs) - set(mine))
        out[name] = {"uri": str(uri), "common_targets": len(common), "identical": len(common) - len(bad),
                     "mismatched": len(bad), "only_b1c": len(only_b1c), "only_other": len(only_other),
                     "ok": bool(mine) and not bad and not only_b1c and not only_other,
                     "mismatch_examples": [{"batch_id": k[0], "slot": k[1], "b1c": mine[k], "other": theirs[k]}
                                           for k in bad[:10]],
                     "only_b1c_examples": [list(k) for k in only_b1c[:10]],
                     "only_other_examples": [list(k) for k in only_other[:10]]}
    return out


def failure_reasons(*, oracle_violations: list[str], oracle_problems: list[str], unknown_codes: list[str],
                    rounds: Mapping[str, Any], compare: Mapping[str, Any]) -> list[str]:
    """功能失败原因汇总；任一存在即 status=failed（与候选资格无关）。"""
    reasons = []
    if oracle_violations:
        reasons.append(f"oracle_mismatch: {len(oracle_violations)} 条")
    if oracle_problems:
        reasons.append(f"oracle_problems: {len(oracle_problems)} 条")
    if unknown_codes:
        reasons.append(f"unknown_failure_codes: {unknown_codes}")
    if not rounds.get("consistent"):
        reasons.append(f"rounds_inconsistent: {rounds.get('n_differences')} 个目标在后续轮次与第一轮不同")
    for name, c in compare.items():
        if not c.get("ok"):
            reasons.append(f"compare_{name}_failed: " + (c.get("error") or
                           f"mismatched={c.get('mismatched')} only_b1c={c.get('only_b1c')} only_other={c.get('only_other')}"))
    return reasons


def run_b1c_candidate(frames_uri: str | Path, streams_uri: str | Path, out_dir: str | Path, *,
                      ingest_result: Mapping[str, Any], requests: list[dict[str, Any]], official_path: str | Path,
                      exec_config, fps: int, rounds: int = 1, warmup: int = 0, stream_root: str | Path | None = None,
                      compare_results: Mapping[str, str | Path] | None = None, ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """B1 候选：容器准备（单独计时）→ 取帧窗口（计时，与其他路线同一窗口规则与张量合同）→ 停表后 oracle / 对拍。"""
    from runner.ad_video_common import default_stream_root, parse_tensor_size
    from runner.ad_video_gop_dataloader import (FAIL_CODES, _normalise_ingest_result, _result_rows,
                                                _run_worker_tensor_window, _windows, normalise_requests,
                                                request_rollup, verify_frozen_input)
    from runner.ad_video_oracle import IndependentOracle
    from dataclasses import replace
    expected = _normalise_ingest_result(ingest_result).get("frozen_output") or {}
    # 输出格式由入湖决定（与其他路线同一规则）
    cfg = replace(exec_config, pixel_format=expected.get("output_pixel_format", "rgb24"))
    cfg.validate()
    if cfg.worker_tensor_size is None:
        raise ValueError("B1 候选只按公共张量合同运行：须给 worker_tensor_size（与其他路线一致）")
    load_official(official_path, cfg.pixel_format)                 # 先在 driver 校验冻结 sha
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(stream_root) if stream_root is not None else default_stream_root(streams_uri)
    freeze = verify_frozen_input(frames_uri, streams_uri, expected, root)
    reqs = normalise_requests(requests)
    want_streams = sorted({r["target_stream_id"] for r in reqs})
    # 各阶段实现从注册表绑定并登记（工作流按任务声明的 b1c 路线核对）
    from runner.ad_video_gop_dataloader import _STAGE_IMPLS
    from runner.op_ledger import OperatorLedger
    ledger = OperatorLedger(None, runner="ad_video_b1_container")
    _STAGE_IMPLS.clear()
    build_fn = ledger.resolve("ad_video_b1_container_build", "ad_stage")
    for name in ("ad_video_frame_lookup_join", "ad_video_b1_container_decode", "ad_video_worker_tensor_assemble"):
        _STAGE_IMPLS[name] = ledger.resolve(name, "ad_stage")
    build = build_fn(streams_uri, root, out, want_streams, fps, ffmpeg=ffmpeg)
    mapping = time_mapping(frames_uri, want_streams, fps)
    if not build["cfr_contract_ok"]:
        report = {"status": "failed", "formal": False, "candidate": CANDIDATE_PATH, "build": build,
                  "time_mapping": mapping, "error": "CFR 合同不成立的流已拒绝，不运行 B1"}
        (out / "b1c_result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    from runner.ad_video_common import MachineLoad
    if rounds < 1 or warmup < 0:
        raise ValueError("rounds ≥ 1, warmup ≥ 0")
    # 预热轮：与计时轮同一查询与窗口，不计时、结果不保留（与引擎路线 dataloader 的 warmup 同义）
    for _ in range(warmup):
        for wreqs in _windows(reqs, cfg.batches_per_query):
            _run_worker_tensor_window(CANDIDATE_PATH, _b1c_query(frames_uri, wreqs, cfg, build["media_uri"],
                                                                 str(official_path), fps), True, wreqs, cfg)
    timing, first_rows = [], None
    rounds_rows: list[list[dict]] = []
    per_round: list[dict[str, Any]] = []
    for rnd in range(rounds):
        rows_all = []
        load, round_wall, stats_all = MachineLoad().start(), 0.0, defaultdict(int)
        for w_idx, wreqs in enumerate(_windows(reqs, cfg.batches_per_query)):
            t0 = time.perf_counter()
            df = _b1c_query(frames_uri, wreqs, cfg, build["media_uri"], str(official_path), fps)
            win = _run_worker_tensor_window(CANDIDATE_PATH, df, True, wreqs, cfg)
            wall = time.perf_counter() - t0
            round_wall += wall
            # ---- 停表 ----
            for k, v in win["stats"].items():
                if isinstance(v, int):
                    stats_all[k] += v
            timing.append({"round": rnd, "window": w_idx, "n_batches": len(win["tensors"]), "n_targets": len(wreqs),
                           "wall_s": round(wall, 6), **{k: round(v, 6) for k, v in win["phase_s"].items()},
                           "tensor_worker_pids": win["stats"].get("tensor_worker_pids"),
                           "udf_worker_pids": win["stats"].get("worker_pids")})
            rows, _ = _result_rows(CANDIDATE_PATH, wreqs, win)
            rows_all += rows
            if rnd == 0 and w_idx == 0:
                sample = next(iter(win["tensors"].values()))
                tensor = {"example_batch_shape": list(sample["tensor"].shape), "dtype": str(sample["tensor"].dtype),
                          "layout": sample["layout"], "assembled_in": "daft_udf", "runner": cfg.runner}
        per_round.append({"round": rnd, "windows_wall_s": round(round_wall, 6), "machine_load": load.stop(),
                          "segments_us": {k: v for k, v in stats_all.items() if k.startswith("seg_")},
                          "counts": {k: v for k, v in stats_all.items() if not k.startswith("seg_")}})
        rounds_rows.append(rows_all)
        if first_rows is None:
            first_rows = rows_all
    oracle = IndependentOracle(frames_uri, streams_uri, reqs, root, output_size=parse_tensor_size(cfg.worker_tensor_size),
                               pixel_format=cfg.pixel_format)
    oracle.decode()
    cmp = oracle.compare(CANDIDATE_PATH, first_rows)
    codes: dict[str, int] = defaultdict(int)
    for r in first_rows:
        if r["status"] != "ok":
            codes[str(r["failure_code"])] += 1
    unknown = sorted(c for c in codes if c not in set(FAIL_CODES) | {FAIL_WRONG_FRAME})
    write_results = ledger.resolve("write_lance", "ad_result_table")
    write_results([{k: v for k, v in r.items() if k != "psnr_db"} for r in first_rows], out / "ad_video_target_results.lance")
    from runner.ad_video_common import resize_identity, video_processing_metrics
    vp = video_processing_metrics(timing) or {}
    rounds_check = round_consistency(rounds_rows)
    compare = compare_with_routes(first_rows, compare_results or {})
    reasons = failure_reasons(oracle_violations=cmp["violations"], oracle_problems=oracle.problems,
                              unknown_codes=unknown, rounds=rounds_check, compare=compare)
    report = {
        # status 只表示功能正确（第一轮逐目标 = oracle、各轮一致、显式对拍全部一致）；正式资格单独给出，恒为未批准
        "status": "failed" if reasons else "ok", "failure_reasons": reasons,
        "formal": False, "experimental": True,
        "formal_blockers": ["b1_container_contract_unapproved"],
        "formal_note": "B1 容器适配（构建阶段只封装、名义帧率 PTS）未获用户 / 维护者确认为正式 B1 输入合同；"
                       "功能对拍通过不等于新正式 B1 验收",
        "candidate": CANDIDATE_PATH, "contract_note": __doc__.split("\n\n")[1].strip() if __doc__ else None,
        "requests": {"targets": len(reqs), "batches": len({r["batch_id"] for r in reqs}),
                     "request_rollup_sha256": request_rollup(reqs)},
        "results": {"ok": sum(r["status"] == "ok" for r in first_rows), "failed_by_code": dict(codes),
                    "unknown_failure_codes": unknown, "oracle_match": cmp["n_ok"],
                    "oracle_violations": cmp["violations"][:20], "oracle_problems": oracle.problems[:20],
                    "rounds_consistent": rounds_check["consistent"]},
        "rounds": rounds_check, "warmup_rounds": warmup,
        "compare_routes": compare,
        "build": build, "time_mapping": mapping, "tensor": {**tensor, "resize_identity": resize_identity()},
        "exec_config": {**cfg.__dict__}, "freeze": {k: v for k, v in freeze.items() if k.endswith("sha256")},
        "timing": {"batch_wall_s_p50": vp.get("batch_wall_s_p50"), "batch_wall_s_p90": vp.get("batch_wall_s_p90"),
                   "windows": timing, "per_round": per_round,
                   "boundary": "与其他路线 worker 模式相同（TIMING_BOUNDARY_WORKER）：一个窗口 = Daft 查询物化（F 解析 + B1 解码 + "
                               "worker 内公共缩放与组装，daft_query_incl_worker_postprocess_s）+ driver 取 Arrow 视图"
                               "（driver_arrow_view_s）；容器准备（封装 + CFR 校验 + 写表）单独计时，不计入窗口"},
        "official_sha256": official_sha256_for(cfg.pixel_format), "pixel_format": cfg.pixel_format, "fps": fps,
        "operator_execution": ledger.report()}
    (out / "b1c_result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report
