#!/usr/bin/env python3
"""nuScenes 真实相机帧 → H.265（5 帧封闭 GOP）→ ROS1 bag：AD 视频取帧 pipeline 的可复现输入（计时窗口外，只生成一次）。

公开数据里没有车端录制的 H.265 rosbag，所以用 nuScenes 真实相机图像重编码、打包，作为 nuscenes 档输入：
  1. 每个 scene、每路相机沿 sample_data 时间顺序取全部帧（关键帧 + sweeps，约 12 Hz）；
  2. libx265 编码，参数取 configs/ad_video_tiers.json 的 encoder（5 帧封闭 GOP、无 B 帧、Annex-B、关键帧重复参数集）；
     --video-profile gray12le 时取 video_profiles.gray12le.encoder：原图亮度转 12-bit 单色（full range）后编 Main 12 4:0:0，
     由 PyAV 自带的 libx265 编码（系统 ffmpeg 的 libx265 只有 8-bit）；清单记 video_profile，入湖与取帧据此选输出格式；
  3. 按帧切成 access unit，每个 scene 写一个 ROS1 bag：每路相机一个 topic，
     消息 foxglove_msgs/CompressedVideo（format=h265，一条消息一帧），timestamp = sample_data.timestamp；
  4. 产物与清单：<out>/<tier>/bags/<scene>.bag、<out>/<tier>/streams/<scene>/<CAM>.hevc（编码器原始输出，入湖门禁
     用它核对重组码流）、<out>/<tier>/bag_manifest.json；--freeze 把 bag rollup 写进 configs/ad_video_tiers.json。

缺任何源 JPEG 直接报错，不缩小范围。编码器在不同架构上不保证同字节，bag 只在一台机器上生成，复制到各 benchmark 主机后按 sha 校验。

用法：
  python scripts/data/build_nusc_h265_rosbag.py --tables-dir <fixtures/nusc_tables/v1.0-mini> \\
      --nusc-root <nuScenes 根> --tier s0 [--out fixtures/ad_video] [--workers 6] [--freeze]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from runner.ad_video_common import (MSGDEF_ROS1, MSGTYPE, VIDEO_FORMAT, bag_rollup, describe_au,  # noqa: E402
                                    load_video_tier, sha256_file, split_access_units, topic_for)

TIERS_CFG = _REPO / "configs" / "ad_video_tiers.json"


def scope_camera_frames(tables_dir: Path, scene_tokens: list[str], cameras: tuple[str, ...]) -> dict:
    """{(scene_token, channel): [sample_data 行（按 timestamp 升序）]}；同一路相机时间戳重复即失败。"""
    import lance
    t = lambda n, c: lance.dataset(str(tables_dir / f"{n}.lance")).to_table(columns=c).to_pylist()
    scene_of = {r["token"]: r["scene_token"] for r in t("sample", ["token", "scene_token"])}
    sensor = {r["token"]: r["channel"] for r in t("sensor", ["token", "channel"])}
    cs = {r["token"]: sensor[r["sensor_token"]] for r in t("calibrated_sensor", ["token", "sensor_token"])}
    want = set(scene_tokens)
    out: dict = {(s, c): [] for s in scene_tokens for c in cameras}
    for r in t("sample_data", ["token", "sample_token", "calibrated_sensor_token", "timestamp",
                               "filename", "is_key_frame"]):
        ch = cs[r["calibrated_sensor_token"]]
        sc = scene_of.get(r["sample_token"])
        if sc in want and ch in cameras:
            out[(sc, ch)].append(r)
    for key, rows in out.items():
        rows.sort(key=lambda r: r["timestamp"])
        ts = [r["timestamp"] for r in rows]
        if not rows:
            raise ValueError(f"{key} 没有任何相机帧")
        if len(set(ts)) != len(ts):
            raise ValueError(f"{key} 同一路相机出现重复时间戳")
    return out


def _encode_pyav(job: dict) -> dict:
    """一条流：JPEG 逐张解码 → libswscale 转 encoder.pix_fmt（full range）→ PyAV libx265 → Annex-B 裸流。

    x265 参数里的 pools=none:frame-threads=1 让编码单线程、同机可复现；并行只在流之间（每条流一个任务）。
    """
    from fractions import Fraction

    import av
    enc = job["encoder"]
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx = None
    with out.open("wb") as fh:
        for i, f in enumerate(job["files"]):
            with av.open(f) as container:
                src = next(container.decode(video=0))
            frame = src.reformat(format=enc["pix_fmt"], dst_color_range="JPEG")
            if ctx is None:
                ctx = av.CodecContext.create(enc["codec"], "w")
                ctx.width, ctx.height, ctx.pix_fmt = frame.width, frame.height, enc["pix_fmt"]
                ctx.time_base, ctx.framerate = Fraction(1, enc["framerate"]), Fraction(enc["framerate"], 1)
                ctx.options = {"preset": enc["preset"], "x265-params": enc["x265_params"] + ":range=full:log-level=error"}
            elif (frame.width, frame.height) != (ctx.width, ctx.height):
                raise ValueError(f"{out}: 第 {i} 帧尺寸 {frame.width}x{frame.height} 与首帧 {ctx.width}x{ctx.height} 不同")
            frame.pts = i
            for packet in ctx.encode(frame):
                fh.write(bytes(packet))
        if ctx is not None:
            for packet in ctx.encode(None):
                fh.write(bytes(packet))
    return {"out": str(out), "bytes": out.stat().st_size, "sha256": sha256_file(out)}


def _encode(job: dict) -> dict:
    """一条流：JPEG 顺序喂给 ffmpeg/libx265，产出 Annex-B 裸流。"""
    enc = job["encoder"]
    if enc.get("backend") == "pyav":
        return _encode_pyav(job)
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", str(enc["framerate"]), "-i", "-",
           "-c:v", enc["codec"], "-preset", enc["preset"],
           "-x265-params", enc["x265_params"] + ":log-level=error",
           "-pix_fmt", enc["pix_fmt"], "-f", "hevc", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for f in job["files"]:
            with open(f, "rb") as fh:
                p.stdin.write(fh.read())
    finally:
        p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg 编码失败：{out}")
    return {"out": str(out), "bytes": out.stat().st_size, "sha256": sha256_file(out)}


def _check_gops(aus: list[bytes], gop: int, where: str) -> list[dict]:
    """每 gop 帧一个 IDR（带全参数集），其余全是非 IRAP 的 TRAIL 帧；无 CRA、无前导图像（= 封闭 GOP、无 B 帧）。"""
    desc = [describe_au(a) for a in aus]
    for i, d in enumerate(desc):
        want_key = i % gop == 0
        if d["n_vcl"] == 0 or d["has_cra"] or d["has_leading"]:
            raise AssertionError(f"{where} 帧 {i} NAL 类型不合规：{d['nal_types']}")
        if want_key and not (d["is_idr"] and d["has_param_sets"]):
            raise AssertionError(f"{where} 帧 {i} 应为带 VPS/SPS/PPS 的 IDR：{d['nal_types']}")
        if not want_key and d["is_irap"]:
            raise AssertionError(f"{where} 帧 {i} 不应是 IRAP：{d['nal_types']}")
    return desc


def _typestore():
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg
    ts = get_typestore(Stores.ROS1_NOETIC)
    ts.register(get_types_from_msg(MSGDEF_ROS1, MSGTYPE))
    return ts


def write_bag(path: Path, streams: dict[str, tuple[list[dict], list[bytes]]]) -> dict[str, int]:
    """streams: channel → (sample_data 行, 对应 AU)。全局按 (timestamp, channel) 顺序写入。"""
    import numpy as np
    from rosbags.rosbag1 import Writer
    ts = _typestore()
    CV, Time = ts.types[MSGTYPE], ts.types["builtin_interfaces/msg/Time"]
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    msgs = sorted(((r["timestamp"], ch, au) for ch, (rows, aus) in streams.items() for r, au in zip(rows, aus)),
                  key=lambda x: (x[0], x[1]))
    counts: dict[str, int] = {}
    with Writer(path) as w:
        conns = {ch: w.add_connection(topic_for(ch), MSGTYPE, typestore=ts) for ch in sorted(streams)}
        for t_us, ch, au in msgs:
            msg = CV(timestamp=Time(sec=t_us // 1_000_000, nanosec=(t_us % 1_000_000) * 1000),
                     frame_id=ch, data=np.frombuffer(au, dtype=np.uint8), format=VIDEO_FORMAT)
            w.write(conns[ch], t_us * 1000, ts.serialize_ros1(msg, MSGTYPE))
            counts[topic_for(ch)] = counts.get(topic_for(ch), 0) + 1
    return counts


def _tool_versions(encoder: dict | None = None) -> dict[str, str]:
    if (encoder or {}).get("backend") == "pyav":
        import av
        import rosbags
        return {"pyav": av.__version__, "libavcodec": ".".join(map(str, av.library_versions.get("libavcodec", ()))),
                "libswscale": ".".join(map(str, av.library_versions.get("libswscale", ()))),
                "x265": "PyAV 自带 libx265", "rosbags": getattr(rosbags, "__version__", "unknown")}
    ff = subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    probe = subprocess.run(["ffmpeg", "-hide_banner", "-f", "lavfi", "-i", "nullsrc=s=64x64:d=0.1", "-c:v", "libx265",
                            "-f", "null", "-"], capture_output=True, text=True).stderr
    x265 = next((ln.split(":", 1)[1].strip() for ln in probe.splitlines() if "HEVC encoder version" in ln), "unknown")
    import rosbags
    return {"ffmpeg": ff, "x265": x265, "rosbags": getattr(rosbags, "__version__", "unknown")}


def encode_jobs(jobs, workers, *, use_ray=False, ray_num_cpus=None):
    if workers < 1:
        raise ValueError("encoding workers must be positive")
    if not use_ray:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            return list(ex.map(_encode, jobs))
    import ray
    from runner.ray_profile import effective_ray_cpus, ray_init_args, record_primary_runtime
    cpus = effective_ray_cpus(ray_num_cpus)
    if not cpus or workers > cpus:
        raise ValueError("encoding workers must fit the explicit Ray CPU budget")
    owned = not ray.is_initialized()
    if owned:
        ray.init(address="local", include_dashboard=False, **ray_init_args(cpus))
    try:
        record_primary_runtime("ads_build", require_daft=False)
        encode = ray.remote(num_cpus=1)(_encode)
        results = []
        for offset in range(0, len(jobs), workers):
            results.extend(ray.get([encode.remote(job) for job in jobs[offset:offset + workers]]))
        return results
    finally:
        if owned:
            ray.shutdown()


def build(tables_dir: Path, nusc_root: Path, tier_name: str, out_root: Path, workers: int,
          tiers_cfg: Path = TIERS_CFG, *, use_ray=False, ray_num_cpus=None, video_profile: str = "rgb24") -> dict:
    from runner.nusc_scope import resolve_scene_tokens
    tier = load_video_tier(tiers_cfg, tier_name, tables_dir.name, profile=video_profile)
    enc, cams = tier["encoder"], tier["cameras"]
    scene_tokens = resolve_scene_tokens(tables_dir, tier["names"])
    name_of = dict(zip(scene_tokens, tier["names"]))
    frames = scope_camera_frames(tables_dir, scene_tokens, cams)
    missing = [str(nusc_root / r["filename"]) for rows in frames.values() for r in rows
               if not (nusc_root / r["filename"]).is_file()]
    if missing:
        raise FileNotFoundError(f"缺 {len(missing)} 个源 JPEG（不缩小范围）：{missing[:5]}")
    out_dir = out_root / tier_name
    jobs = [{"key": key, "encoder": enc, "files": [str(nusc_root / r["filename"]) for r in rows],
             "out": str(out_dir / "streams" / name_of[key[0]] / f"{key[1]}.hevc")} for key, rows in frames.items()]
    t0 = time.perf_counter()
    encoded = dict(zip([j["key"] for j in jobs], encode_jobs(jobs, workers, use_ray=use_ray, ray_num_cpus=ray_num_cpus)))
    t_enc = time.perf_counter() - t0
    bags, streams_meta = [], []
    for sc in scene_tokens:
        per_cam = {}
        for ch in cams:
            rows, e = frames[(sc, ch)], encoded[(sc, ch)]
            raw = Path(e["out"]).read_bytes()
            aus = split_access_units(raw)
            if len(aus) != len(rows):
                raise AssertionError(f"{name_of[sc]}/{ch} 帧数不符：JPEG {len(rows)} vs access unit {len(aus)}")
            _check_gops(aus, enc["gop_size"], f"{name_of[sc]}/{ch}")
            per_cam[ch] = (rows, aus)
            streams_meta.append({
                "scene_name": name_of[sc], "scene_token": sc, "channel": ch,
                "raw_rel_path": str(Path(e["out"]).relative_to(out_root)), "bytes": e["bytes"], "sha256": e["sha256"],
                "n_frames": len(rows), "n_key_frames": sum(bool(r["is_key_frame"]) for r in rows),
                "first_timestamp_us": rows[0]["timestamp"], "last_timestamp_us": rows[-1]["timestamp"],
                "sample_data_tokens_sha256": hashlib.sha256("\n".join(r["token"] for r in rows).encode()).hexdigest()})
        bag_path = out_dir / "bags" / f"{name_of[sc]}.bag"
        counts = write_bag(bag_path, per_cam)
        bags.append({"name": bag_path.name, "scene_name": name_of[sc], "scene_token": sc,
                     "rel_path": str(bag_path.relative_to(out_root)), "bytes": bag_path.stat().st_size,
                     "sha256": sha256_file(bag_path), "topics": counts})
    tables_manifest = json.loads((tables_dir / "_manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "tier": tier_name, "source_version": tables_dir.name, "tables_fingerprint": tables_manifest.get("fingerprint"),
        "names_sha256": tier["names_sha256"], "encoder": enc, "tools": _tool_versions(enc),
        # rgb24 档不写此键，旧清单与新清单逐字节同形；缺省即 rgb24
        **({"video_profile": video_profile} if video_profile != "rgb24" else {}),
        "bag": {"msgtype": MSGTYPE, "msgdef": MSGDEF_ROS1, "clock_domain": "msg_stamp"},
        "bags": bags, "streams": streams_meta, "bag_rollup_sha256": bag_rollup(bags),
        "n_frames": sum(s["n_frames"] for s in streams_meta),
        "n_key_frames": sum(s["n_key_frames"] for s in streams_meta),
        "encode_seconds": round(t_enc, 1),
    }
    (out_dir / "bag_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def freeze(tier_name: str, rollup: str, tiers_cfg: Path = TIERS_CFG, video_profile: str = "rgb24") -> str:
    cfg = json.loads(tiers_cfg.read_text(encoding="utf-8"))
    slot = cfg["tiers"][tier_name] if video_profile == "rgb24" else cfg["tiers"][tier_name]["profiles"][video_profile]
    cur = slot.get("bag_rollup_sha256")
    if cur and cur != rollup:
        raise SystemExit(f"{tiers_cfg} 分档 {tier_name} 已冻结 rollup={cur[:16]}…，本次生成={rollup[:16]}… 不一致；"
                         f"不覆盖已冻结输入（换机重编码字节不同属预期，正式输入应拷贝已冻结的 bag）")
    if not cur:
        slot["bag_rollup_sha256"] = rollup
        tiers_cfg.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return "frozen"
    return "unchanged"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables-dir", required=True, help="build_nusc_tables_lance 产物目录（如 fixtures/nusc_tables/v1.0-mini）")
    ap.add_argument("--nusc-root", default=None, help="nuScenes 数据根（samples/ sweeps/ 所在）")
    ap.add_argument("--tier", required=True)
    ap.add_argument("--out", default="fixtures/ad_video", help="相对路径按 $VOLC_DE_BENCH_ROOT 解析")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--use-ray", action="store_true", help="schedule encoding jobs with Ray instead of the legacy process pool")
    ap.add_argument("--ray-num-cpus", type=int, default=None)
    ap.add_argument("--video-profile", default="rgb24", choices=("rgb24", "gray12le"),
                    help="视频处理设置档（configs/ad_video_tiers.json video_profiles）；gray12le = 12-bit 单色 H.265")
    ap.add_argument("--freeze", action="store_true", help="把 bag rollup 写入 configs/ad_video_tiers.json（已冻结则只核对）")
    ap.add_argument("--freeze-existing", action="store_true",
                    help="不重新生成：按已有 bag_manifest 逐文件复核 sha 后冻结 rollup（冻结的就是磁盘上这批 bag）")
    args = ap.parse_args()
    from runner.nusc_scope import _resolve_nusc_root
    from paths import resolve_data_path
    tables_dir = Path(resolve_data_path(args.tables_dir))
    nusc_root = Path(_resolve_nusc_root(args.nusc_root))
    out_root = Path(resolve_data_path(args.out))
    if args.freeze_existing:
        man = json.loads((out_root / args.tier / "bag_manifest.json").read_text(encoding="utf-8"))
        bad = [b["name"] for b in man["bags"] if sha256_file(out_root / b["rel_path"]) != b["sha256"]]
        if bad:
            raise SystemExit(f"bag 与 bag_manifest 不符，拒绝冻结：{bad}")
        rollup = bag_rollup(man["bags"])
        if rollup != man["bag_rollup_sha256"]:
            raise SystemExit("bag_manifest 的 rollup 与逐项重算不符，拒绝冻结")
        print(f"[build_nusc_h265_rosbag] tier={args.tier} verified {len(man['bags'])} bags "
              f"rollup={rollup[:16]} freeze={freeze(args.tier, rollup, video_profile=man.get('video_profile', 'rgb24'))}")
        return 0
    m = build(tables_dir, nusc_root, args.tier, out_root, args.workers,
              use_ray=args.use_ray, ray_num_cpus=args.ray_num_cpus, video_profile=args.video_profile)
    msg = f"[build_nusc_h265_rosbag] tier={args.tier} bags={len(m['bags'])} streams={len(m['streams'])} " \
          f"frames={m['n_frames']} key={m['n_key_frames']} rollup={m['bag_rollup_sha256'][:16]} " \
          f"encode={m['encode_seconds']}s -> {out_root / args.tier}"
    if args.freeze:
        msg += f" freeze={freeze(args.tier, m['bag_rollup_sha256'], video_profile=args.video_profile)}"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
