"""AD 视频 dataloader 的独立参照（oracle）。

刻意不复用 runner/ad_video_gop_dataloader.py 的任何读取、规划或解码函数：

- 码流：按 stream_root/stream_key 直接打开磁盘上的 stream.bin（不走 Lance BlobFile），先核对
  文件 sha256 / 字节数与表记录一致，再用 PyAV 的 hevc **demuxer**（``av.open(format="hevc")``，
  不是 dataloader 用的 CodecContext.parse）从第 0 帧顺序完整解码；帧数必须等于 n_frames。
- 目标身份：用 pyarrow 读 frames 表，按 (stream_id, frame_seq_id) 自己查 gop_id / 宽高 / 相机。
- 期望失败码：按设计 §5 规则从请求清单 + frames 表推出，不读被测结果。
- 读取区间：纯 Python 从请求清单 + frames 表重算唯一 GOP 与 (batch_id, stream_id) 内首尾相接合并，
  不调用被测的 Daft G 计划。
- 像素：逐目标比对 RGB24 sha256；不一致时重新解码取像素算 PSNR。PSNR 只作诊断，字节相同记 +inf，
  不放宽逐字节门禁。

既被 dataloader 在停表后调用，也被 golden 抽取器和 scripts/validation/check_ad_video_oracle.py 独立调用。
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from runner.ad_video_common import default_stream_root, sha256_file, stream_file

FAIL_CODES = ("missing_camera", "missing_history", "frame_not_indexed", "decode_error", "input_hash_mismatch")
IDENTITY_FIELDS = ("requested_sample_token", "history_index", "camera_id", "stream_id", "frame_seq_id", "gop_id",
                   "width", "height")


def psnr_db(a: Any, b: Any, peak: float = 255.0) -> float:
    """PSNR（RGB24 峰值 255，GRAY12LE 峰值 4095）；逐字节相同返回 +inf。"""
    import numpy as np
    if a.shape != b.shape:
        return float("nan")
    diff = a.astype(np.int32) - b.astype(np.int32)
    mse = float(np.mean(diff * diff))
    return math.inf if mse == 0.0 else 10.0 * math.log10(peak ** 2 / mse)


ORACLE_WORKERS_ENV = "VOLC_ADS_ORACLE_WORKERS"


def _cpu_count() -> int:
    import os
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:          # 非 Linux
        return os.cpu_count() or 1


def oracle_workers(n_streams: int) -> int:
    """oracle 解码的进程数：默认 min(流数, 本进程可用核数)；VOLC_ADS_ORACLE_WORKERS=1 退回逐条串行。"""
    import os
    raw = os.environ.get(ORACLE_WORKERS_ENV)
    cap = int(raw) if raw else _cpu_count()
    if cap < 1:
        raise ValueError(f"{ORACLE_WORKERS_ENV} must be a positive integer, got {raw!r}")
    return max(1, min(n_streams, cap))


def decode_stream_file(path: str | Path, pixel_format: str, output_size: tuple[int, int] | None, *,
                       keep: set[int] | None = None, sha_only: set[int] | None = None,
                       threads: int = 0) -> tuple[dict[int, str], dict[int, Any], int]:
    """从第 0 帧顺序完整解码一条 stream.bin；threads=0 为 libavcodec 自动多线程。输出与线程数无关。"""
    import av
    from runner.ad_video_common import frame_pixels, pixel_array, resize_pixels
    hashes: dict[int, str] = {}
    pixels: dict[int, Any] = {}
    n = 0
    with av.open(str(path), format="hevc") as container:
        # oracle 在停表后执行，多线程只为缩短复核时间；顺序解码输出与线程数无关
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = threads
        for frame in container.decode(stream):
            arr = pixel_array(frame_pixels(frame, pixel_format), frame.height, frame.width, pixel_format)
            if output_size is not None:
                # 公共缩放：只为被请求 / 被保留的帧缩放并算 sha（其余帧仍完整顺序解码，只是不缩放）
                want = sha_only if sha_only is not None else keep
                if want is not None and n not in want:
                    n += 1
                    continue
                arr = resize_pixels(arr, *output_size, pixel_format)
            hashes[n] = hashlib.sha256(arr.tobytes()).hexdigest()
            if keep is not None and n in keep:
                pixels[n] = arr
            n += 1
    return hashes, pixels, n


def _check_and_decode(task: tuple, threads: int) -> tuple[str, str, dict[int, str], int | None]:
    """一条流：核对文件存在、字节数与 sha256，通过后顺序完整解码，只回传被请求帧的 sha（进程池任务）。"""
    sid, path, want_bytes, want_sha, pixel_format, output_size, need = task
    p = Path(path)
    if not p.is_file():
        return path, "missing", {}, None
    if p.stat().st_size != want_bytes or sha256_file(p) != want_sha:
        return path, "mismatch", {}, None
    need_set = set(need)
    hashes, _, n = decode_stream_file(p, pixel_format, tuple(output_size) if output_size else None,
                                      sha_only=need_set, threads=threads)
    return path, "ok", {k: v for k, v in hashes.items() if k in need_set}, n


class IndependentOracle:
    """从请求清单 + 冻结的 frames/streams 表独立算出每个有序目标的期望结果。"""

    def __init__(self, frames_uri: str | Path, streams_uri: str | Path, requests: Iterable[Mapping[str, Any]],
                 stream_root: str | Path | None = None, output_size: tuple[int, int] | None = None,
                 pixel_format: str = "rgb24"):
        """output_size=(宽, 高) 时，期望像素先经与被测路线同一个公共缩放再算 sha（公共缩放合同）；
        pixel_format 与被测路线相同（入湖决定：rgb24 / gray12le）。"""
        import lance
        from runner.ad_video_common import pixel_spec
        pixel_spec(pixel_format)
        self.output_size, self.pixel_format = output_size, pixel_format
        self.requests = [dict(r) for r in requests]
        self.stream_root = Path(stream_root) if stream_root is not None else default_stream_root(streams_uri)
        cols = ["stream_id", "frame_seq_id", "camera_id", "gop_id", "gop_start_offset", "gop_end_offset",
                "width", "height"]
        frames = lance.dataset(str(frames_uri)).to_table(columns=cols).to_pylist()
        self.frames = {(r["stream_id"], int(r["frame_seq_id"])): r for r in frames}
        self.streams = {r["stream_id"]: r for r in lance.dataset(str(streams_uri)).to_table(
            columns=["stream_id", "stream_key", "stream_bytes", "stream_sha256", "n_frames", "status"]).to_pylist()}
        self.problems: list[str] = []
        self._check_requests()
        self.expected = [self._expect(r) for r in self.requests]
        self.by_key = {(e["batch_id"], int(e["slot"])): e for e in self.expected}
        self.frame_sha: dict[tuple[str, int], str] = {}
        self.stream_checks: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------ 请求与身份
    def _check_requests(self) -> None:
        seen: set[tuple[str, int]] = set()
        slots: dict[str, list[int]] = defaultdict(list)
        for r in self.requests:
            key = (str(r["batch_id"]), int(r["slot"]))
            if key in seen:
                self.problems.append(f"请求清单 (batch_id, slot) 重复：{key}")
            seen.add(key)
            slots[key[0]].append(key[1])
        for batch, s in slots.items():
            if sorted(s) != list(range(len(s))):
                self.problems.append(f"batch {batch} 的 slot 不是 0..{len(s) - 1} 连续编号：{sorted(s)}")
            if s != sorted(s):
                self.problems.append(f"batch {batch} 的请求不是按 slot 顺序排列")

    def _expect(self, r: Mapping[str, Any]) -> dict[str, Any]:
        key = (str(r["target_stream_id"]), int(r["target_frame_seq_id"]))
        frame = self.frames.get(key)
        base = {"batch_id": str(r["batch_id"]), "slot": int(r["slot"]), "shape": r.get("shape"),
                "requested_sample_token": r.get("requested_sample_token"), "history_index": int(r["history_index"]),
                "camera_id": r["camera_id"]}
        if frame is None:
            code = "missing_history" if int(r["history_index"]) > 0 else "missing_camera"
            return {**base, "stream_id": None, "frame_seq_id": None, "gop_id": None, "width": None, "height": None,
                    "status": "failed", "failure_code": code}
        if frame["camera_id"] != r["camera_id"]:
            self.problems.append(f"请求 {base['batch_id']}/{base['slot']} 的 camera_id={r['camera_id']} "
                                 f"与目标帧所在流的 {frame['camera_id']} 不符")
        return {**base, "stream_id": key[0], "frame_seq_id": key[1], "gop_id": int(frame["gop_id"]),
                "width": int(frame["width"]), "height": int(frame["height"]), "status": "ok", "failure_code": None}

    # ------------------------------------------------------------ 读取计划期望
    def expected_gops(self) -> list[tuple[str, str, int, int, int]]:
        """(batch_id, stream_id, gop_id, gop_start_offset, gop_end_offset)，按批内唯一。"""
        out = set()
        for e in self.expected:
            if e["status"] == "ok":
                f = self.frames[(e["stream_id"], e["frame_seq_id"])]
                out.add((e["batch_id"], e["stream_id"], int(f["gop_id"]), int(f["gop_start_offset"]),
                         int(f["gop_end_offset"])))
        return sorted(out)

    def expected_b2_decoded_frames(self) -> int:
        """B2 的最少解码帧数：每个 (batch, stream, gop) 从关键帧解到组内最后一个目标帧。"""
        first: dict[tuple[str, int], int] = {}   # GOP 首帧序号由帧表自己求，不用入湖派生的偏移列
        for (sid, seq), f in self.frames.items():
            k = (sid, int(f["gop_id"]))
            first[k] = min(first.get(k, seq), seq)
        last: dict[tuple[str, str, int], int] = {}
        for e in self.expected:
            if e["status"] == "ok":
                gid = int(self.frames[(e["stream_id"], e["frame_seq_id"])]["gop_id"])
                key = (e["batch_id"], e["stream_id"], gid)
                last[key] = max(last.get(key, 0), int(e["frame_seq_id"]) - first[(e["stream_id"], gid)])
        return sum(v + 1 for v in last.values())

    def expected_seq_decoded_frames(self) -> int:
        """SEQ（无帧索引）的解码帧数：每个 (batch, stream) 从第 0 帧解到组内最后一个目标帧。"""
        last: dict[tuple[str, str], int] = {}
        for e in self.expected:
            if e["status"] == "ok":
                key = (e["batch_id"], e["stream_id"])
                last[key] = max(last.get(key, 0), int(e["frame_seq_id"]))
        return sum(v + 1 for v in last.values())

    def expected_ranges(self) -> list[tuple[str, str, int, int, int]]:
        """(batch_id, stream_id, read_start, read_end, n_gops)：同批同流内首尾相接才合并，有间隔另起一段。"""
        by: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
        for batch, sid, _, start, end in self.expected_gops():
            by[(batch, sid)].append((start, end))
        out = []
        for (batch, sid), spans in sorted(by.items()):
            spans.sort()
            cur_s, cur_e, n = spans[0][0], spans[0][1], 1
            for s, e in spans[1:]:
                if s == cur_e:
                    cur_e, n = e, n + 1
                else:
                    out.append((batch, sid, cur_s, cur_e, n))
                    cur_s, cur_e, n = s, e, 1
            out.append((batch, sid, cur_s, cur_e, n))
        return sorted(out)

    # ------------------------------------------------------------ 顺序完整解码
    def _decode_stream(self, sid: str, keep: set[int] | None = None,
                       sha_only: set[int] | None = None) -> tuple[dict[int, str], dict[int, Any], int]:
        path = stream_file(self.stream_root, self.streams[sid]["stream_key"])
        return decode_stream_file(path, self.pixel_format, self.output_size, keep=keep, sha_only=sha_only)

    def decode(self) -> dict[str, dict[str, Any]]:
        """被请求的每条流：文件 sha 对账 + 从头顺序完整解码到 EOF，记下被请求帧的 RGB sha。

        各流相互独立，按流分给 spawn 进程池并行（oracle_workers）；每条流仍从第 0 帧顺序完整解码，
        结果与逐条串行完全相同，问题按流 id 顺序登记。
        """
        need: dict[str, set[int]] = defaultdict(set)
        for e in self.expected:
            if e["status"] == "ok":
                need[e["stream_id"]].add(e["frame_seq_id"])
        tasks = []
        for sid in sorted(need):
            st = self.streams.get(sid)
            if st is not None:
                tasks.append((sid, str(stream_file(self.stream_root, st["stream_key"])), int(st["stream_bytes"]),
                              st["stream_sha256"], self.pixel_format, self.output_size, sorted(need[sid])))
        workers = oracle_workers(len(tasks))
        threads = max(1, _cpu_count() // workers) if workers > 1 else 0
        if workers > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                done = dict(zip((t[0] for t in tasks), pool.map(_check_and_decode, tasks, [threads] * len(tasks))))
        else:
            done = {t[0]: _check_and_decode(t, threads) for t in tasks}
        for sid in sorted(need):
            st = self.streams.get(sid)
            if st is None:
                self.problems.append(f"流 {sid} 在 frames 表有帧但 streams 表没有")
                continue
            path, state, hashes, n = done[sid]
            check = {"path": path, "file_ok": False, "n_decoded": None, "n_frames": int(st["n_frames"])}
            if state == "missing":
                self.problems.append(f"流 {sid} 的 stream.bin 不存在：{path}")
            elif state == "mismatch":
                self.problems.append(f"流 {sid} 的 stream.bin 与 streams 表记录的字节数/sha256 不符")
            else:
                check["file_ok"] = True
                check["n_decoded"] = n
                if n != int(st["n_frames"]):
                    self.problems.append(f"流 {sid} 顺序解码得到 {n} 帧，streams 表记 {st['n_frames']} 帧")
                for seq in need[sid]:
                    if seq in hashes:
                        self.frame_sha[(sid, seq)] = hashes[seq]
                    else:
                        self.problems.append(f"流 {sid} 顺序解码缺第 {seq} 帧")
            self.stream_checks[sid] = check
        return self.stream_checks

    def oracle_rows(self) -> list[dict[str, Any]]:
        out = []
        for e in self.expected:
            sha = self.frame_sha.get((e["stream_id"], e["frame_seq_id"])) if e["status"] == "ok" else None
            out.append({"path": "oracle", **e, "rgb_sha256": sha})
        return out

    # ------------------------------------------------------------ 逐目标比对
    def compare(self, path: str, delivered: list[Mapping[str, Any]],
                pixels: Mapping[tuple[str, int], Any] | None = None,
                subset: Iterable[tuple[str, int]] | None = None) -> dict[str, Any]:
        """被测结果（按交付顺序）与期望逐目标比对；给出像素时对不一致目标算 PSNR。

        subset 给出时只核对这批 (batch_id, slot)（按请求顺序），用于停表后逐窗口核对。
        """
        violations: list[str] = []
        got_keys = [(str(r["batch_id"]), int(r["slot"])) for r in delivered]
        want_keys = ([(str(b), int(s)) for b, s in subset] if subset is not None
                     else [(e["batch_id"], int(e["slot"])) for e in self.expected])
        if got_keys != want_keys:
            missing = sorted(set(want_keys) - set(got_keys))
            extra = sorted(set(got_keys) - set(want_keys))
            dup = len(got_keys) - len(set(got_keys))
            violations.append(f"{path}: 结果顺序/条目与请求清单不一致（缺 {missing[:5]}，多 {extra[:5]}，重复 {dup}）")
        psnr: dict[tuple[str, int], float] = {}
        n_ok = 0
        for r in delivered:
            key = (str(r["batch_id"]), int(r["slot"]))
            e = self.by_key.get(key)
            if e is None:
                continue
            if r.get("status") != e["status"] or r.get("failure_code") != e["failure_code"]:
                violations.append(f"{path} {key}: status/failure_code={r.get('status')}/{r.get('failure_code')}，"
                                  f"期望 {e['status']}/{e['failure_code']}")
                continue
            for name in IDENTITY_FIELDS:
                if e[name] is not None and r.get(name) != e[name]:
                    violations.append(f"{path} {key}: {name}={r.get(name)!r}，期望 {e[name]!r}")
            if e["status"] != "ok":
                continue
            want = self.frame_sha.get((e["stream_id"], e["frame_seq_id"]))
            if want is None:
                violations.append(f"{path} {key}: oracle 没有该帧（顺序解码失败）")
                continue
            if r.get("rgb_sha256") == want:
                n_ok += 1
                psnr[key] = math.inf
                continue
            violations.append(f"{path} {key}: rgb_sha256 与顺序完整解码不一致")
            if pixels is not None and key in pixels:
                _, ref, _ = self._decode_stream(e["stream_id"], keep={e["frame_seq_id"]})
                from runner.ad_video_common import pixel_spec
                psnr[key] = psnr_db(pixels[key], ref[e["frame_seq_id"]],
                                    peak=float(pixel_spec(self.pixel_format)["value_range"][1]))
        return {"violations": violations, "n_ok": n_ok, "psnr_db": psnr}
